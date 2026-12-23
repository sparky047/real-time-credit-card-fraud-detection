import json

import fakeredis
import numpy as np
import pytest

from fraud.consumer import FraudScorer, InvalidMessage, parse_message, run
from fraud.features import RedisFeatureStore


class Model:
    def __init__(self, probability):
        self.probability = probability

    def predict_proba(self, rows):
        return np.array([[1 - self.probability, self.probability]])


class Repo:
    """In-memory stand-in with the same idempotency and outbox behaviour."""

    def __init__(self):
        self.rows, self.alerts, self.published = {}, {}, set()

    def save(self, message, probability, threshold, features, reasons, version):
        tx = message["transaction_id"]
        if tx in self.rows:
            return False
        self.rows[tx] = probability
        if probability >= threshold:
            self.alerts[tx] = {"transaction_id": tx}
        return True

    def unpublished_alert(self, tx):
        return None if tx in self.published else self.alerts.get(tx)

    def mark_published(self, tx):
        self.published.add(tx)


class Producer:
    def __init__(self, fail=False):
        self.sent, self.fail = [], fail

    def produce(self, topic, key, value, on_delivery):
        if not self.fail:
            self.sent.append((topic, value))
        on_delivery("broker down" if self.fail else None, None)

    def flush(self, _):
        return 0


def scorer(settings, probability, repo=None, producer=None):
    bundle = {"model": Model(probability), "threshold": 0.5, "version": "test"}
    store = RedisFeatureStore(fakeredis.FakeRedis())
    return FraudScorer(bundle, store, repo or Repo(), producer or Producer(), settings)


def test_fraud_raises_exactly_one_alert_even_if_sent_twice(settings, message):
    s = scorer(settings, 0.9)
    assert s.process(message()) == "processed"
    assert s.process(message()) == "duplicate"
    assert [t for t, _ in s.producer.sent] == ["fraud-alerts"]


def test_legitimate_transaction_raises_no_alert(settings, message):
    s = scorer(settings, 0.1)
    assert s.process(message()) == "processed"
    assert s.producer.sent == []


def test_alert_is_recovered_after_publish_failure(settings, message):
    repo = Repo()
    with pytest.raises(RuntimeError):
        scorer(settings, 0.9, repo, Producer(fail=True)).process(message())
    retry = scorer(settings, 0.9, repo)
    assert retry.process(message()) == "duplicate"
    assert len(retry.producer.sent) == 1


@pytest.mark.parametrize("raw", [b"not json", b"{}", b"null"])
def test_invalid_messages_go_to_dead_letter_topic(settings, raw):
    s = scorer(settings, 0.9)
    assert s.process(raw) == "invalid"
    assert s.producer.sent[0][0] == "transactions-dlq"


def test_negative_amount_rejected(message):
    with pytest.raises(InvalidMessage):
        parse_message(message(amount=-1))


def test_offset_not_committed_when_processing_fails(settings, message):
    class Record:
        def error(self):
            return None

        def value(self):
            return message()

    class KafkaConsumer:
        commits = 0

        def poll(self, _):
            return Record()

        def commit(self, **_):
            self.commits += 1

    consumer = KafkaConsumer()
    with pytest.raises(RuntimeError):
        run(consumer, scorer(settings, 0.9, producer=Producer(fail=True)), lambda: True, 1)
    assert consumer.commits == 0
