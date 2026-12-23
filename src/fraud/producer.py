"""Replay the CSV into Kafka, row by row, at a fixed rate.

Only the last 20 % of the file (the test period) is replayed by default, so the live dashboard
never scores rows the model was trained on. The label travels as `ground_truth` purely so that
live precision can be audited with SQL; the consumer never feeds it to the model.
"""
from __future__ import annotations

import csv
import json
import logging
import time
from typing import Iterator

from confluent_kafka import Producer

from fraud.config import Settings
from fraud.features import PCA_COLUMNS, assign_card_id, transaction_id
from fraud.synthetic import make_synthetic

log = logging.getLogger("producer")


def build_message(row_index: int, row: dict, n_cards: int) -> dict:
    tx = transaction_id(row_index)
    label = row.get("Class")
    return {
        "transaction_id": tx,
        "card_id": assign_card_id(tx, n_cards),
        "event_seconds": float(row["Time"]),
        "amount": round(float(row["Amount"]), 2),
        "pca": {c: float(row[c]) for c in PCA_COLUMNS},
        "ground_truth": None if label in (None, "") else int(float(label)),
    }


def read_rows(settings: Settings, data_source: str) -> Iterator[tuple[int, dict]]:
    if data_source == "synthetic":
        rows = make_synthetic().to_dict("records")
        start = int(len(rows) * settings.replay_start_fraction)
        yield from enumerate(rows[start:], start)
        return
    with open(settings.csv_path, newline="") as handle:
        total = sum(1 for _ in handle) - 1
    start = int(total * settings.replay_start_fraction)
    with open(settings.csv_path, newline="") as handle:
        for index, row in enumerate(csv.DictReader(handle)):
            if index >= start:
                yield index, row


def stream(producer, rows, settings: Settings, sleep=time.sleep, clock=time.monotonic) -> int:
    """Send rows at `settings.tps`; return how many messages were sent (duplicates included)."""
    errors: list[str] = []

    def on_delivery(err, _msg):
        if err is not None:
            errors.append(str(err))

    interval, next_at, sent = 1.0 / settings.tps, clock(), 0
    for position, (index, row) in enumerate(rows, 1):
        message = build_message(index, row, settings.n_cards)
        copies = 2 if settings.duplicate_every and position % settings.duplicate_every == 0 else 1
        for _ in range(copies):          # deliberate duplicates exercise idempotency
            producer.produce(settings.tx_topic, key=message["card_id"],
                             value=json.dumps(message), on_delivery=on_delivery)
            sent += 1
        producer.poll(0)
        if errors:
            raise RuntimeError(f"Kafka delivery failed: {errors[0]}")
        next_at += interval              # schedule-based pacing does not accumulate drift
        sleep(max(0.0, next_at - clock()))
    remaining = producer.flush(30)

    if remaining:
        raise RuntimeError(
            f"Kafka flush timed out with {remaining} message(s) still queued"
        )

    if errors:
        raise RuntimeError(f"Kafka delivery failed: {errors[0]}")

    return sent


def main() -> None:
    import joblib

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    settings = Settings()
    source = joblib.load(settings.model_path)["data_source"]
    producer = Producer({"bootstrap.servers": settings.kafka_bootstrap,
                         "enable.idempotence": True})
    log.info("Streaming %s data at %.1f transactions/s", source, settings.tps)
    log.info("Replay finished: %d messages", stream(producer, read_rows(settings, source),
                                                    settings))


if __name__ == "__main__":
    main()
