"""Score transactions from Kafka in real time.

Delivery guarantee (at-least-once input, effectively-once database effects):
  validate -> features (idempotent) -> score -> DB commit -> publish alert -> commit offset.
A crash at any point causes redelivery; the database ignores the duplicate, and an alert that was
stored but not yet published is published then. Readers of fraud-alerts should de-duplicate on
transaction_id.
"""
from __future__ import annotations

import json
import logging
import math
import signal

import joblib
import pandas as pd
import redis
from confluent_kafka import Consumer, Producer

from fraud.config import Settings, postgres_dsn
from fraud.db import Repository
from fraud.explain import Explainer
from fraud.features import FEATURE_COLUMNS, PCA_COLUMNS, RedisFeatureStore

log = logging.getLogger("consumer")


class InvalidMessage(ValueError):
    """A message that can never succeed; it goes to the dead-letter topic."""


def parse_message(raw: bytes) -> dict:
    try:
        message = json.loads(raw)
        numbers = [float(message["event_seconds"]), float(message["amount"]),
                   *(float(message["pca"][c]) for c in PCA_COLUMNS)]
        ids = (message["transaction_id"], message["card_id"])
    except (ValueError, KeyError, TypeError) as exc:
        raise InvalidMessage(f"bad message: {exc!r}") from exc
    if not all(isinstance(i, str) and i for i in ids):
        raise InvalidMessage("transaction_id and card_id must be non-empty strings")
    if not all(math.isfinite(x) for x in numbers) or not 0 <= numbers[1] < 1e12:
        raise InvalidMessage("numbers must be finite and amount within [0, 1e12)")
    return message


class FraudScorer:
    def __init__(self, bundle: dict, store, repo, producer, settings: Settings,
                 explainer=None) -> None:
        self.model, self.threshold = bundle["model"], bundle["threshold"]
        self.version = bundle["version"]
        self.store, self.repo, self.producer, self.settings = store, repo, producer, settings
        self.explainer = explainer

    def process(self, raw: bytes) -> str:
        """Handle one message. Returns 'processed', 'duplicate' or 'invalid'."""
        try:
            message = parse_message(raw)
        except InvalidMessage as exc:
            log.error("%s", exc)
            self._publish(self.settings.dlq_topic, None, raw)
            return "invalid"

        tx_id, amount = message["transaction_id"], float(message["amount"])
        engineered = self.store.get_features(
            tx_id, message["card_id"], float(message["event_seconds"]), amount)
        features = {**message["pca"], "Amount": amount, **engineered}
        row = pd.DataFrame([features], columns=FEATURE_COLUMNS)
        probability = float(self.model.predict_proba(row)[0, 1])
        reasons = None
        if probability >= self.threshold and self.explainer:
            reasons = self.explainer.top_reasons(row)

        is_new = self.repo.save(message, probability, self.threshold, engineered,
                                reasons, self.version)
        # Also runs for duplicates: recovers an alert stored just before a crash.
        alert = self.repo.unpublished_alert(tx_id)
        if alert:
            self._publish(self.settings.alert_topic, tx_id, json.dumps(alert))
            self.repo.mark_published(tx_id)
        return "processed" if is_new else "duplicate"

    def _publish(self, topic: str, key, value) -> None:
        errors: list = []
        self.producer.produce(topic, key=key, value=value,
                              on_delivery=lambda err, _m: errors.append(err) if err else None)
        if self.producer.flush(10) > 0 or errors:
            raise RuntimeError(f"Could not publish to {topic}: {errors or 'timeout'}")


def run(consumer, scorer: FraudScorer, should_continue, max_messages: int | None = None) -> int:
    """Poll loop. The offset is committed only after successful processing."""
    handled = 0
    while should_continue() and (max_messages is None or handled < max_messages):
        record = consumer.poll(1.0)
        if record is None:
            continue
        if record.error():
            log.warning("Kafka: %s", record.error())
            continue
        scorer.process(record.value())   # an exception here stops the process without committing
        consumer.commit(message=record, asynchronous=False)
        handled += 1
    return handled


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    settings = Settings()
    bundle = joblib.load(settings.model_path)  # only load model files you created yourself
    store = RedisFeatureStore(redis.Redis.from_url(settings.redis_url))
    store.seed(bundle["card_state"])
    consumer = Consumer({"bootstrap.servers": settings.kafka_bootstrap,
                         "group.id": settings.consumer_group,
                         "enable.auto.commit": False, "auto.offset.reset": "earliest"})
    consumer.subscribe([settings.tx_topic])
    scorer = FraudScorer(bundle, store, Repository(postgres_dsn()),
                         Producer({"bootstrap.servers": settings.kafka_bootstrap,
                                   "enable.idempotence": True}),
                         settings, Explainer(bundle["model"]))
    running = True

    def stop(*_):
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    log.info("Scoring with model %s, threshold %.6f", bundle["version"], bundle["threshold"])
    try:
        run(consumer, scorer, lambda: running)
    finally:
        consumer.close()


if __name__ == "__main__":
    main()
