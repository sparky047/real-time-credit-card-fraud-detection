import json

import pytest

from fraud.features import PCA_COLUMNS
from fraud.producer import build_message, stream


class FakeProducer:
    def __init__(self):
        self.sent = []

    def produce(self, topic, key, value, on_delivery):
        self.sent.append((topic, key, json.loads(value)))
        on_delivery(None, None)

    def poll(self, _):
        pass

    def flush(self, _):
        return 0


def row(label="0"):
    return {"Time": "10", "Amount": "3.456", "Class": label, **{c: "1.5" for c in PCA_COLUMNS}}


def test_message_is_deterministic_and_typed():
    first, second = build_message(7, row(), 100), build_message(7, row(), 100)
    assert first == second
    assert first["transaction_id"] == "tx-0000007"
    assert first["amount"] == 3.46
    assert len(first["pca"]) == 28


def test_card_assignment_ignores_label():
    assert build_message(7, row("0"), 100)["card_id"] == build_message(7, row("1"), 100)["card_id"]


def test_rate_keys_and_duplicates(settings):
    now = [0.0]
    producer = FakeProducer()
    config = type(settings)(tps=10, duplicate_every=5, n_cards=10)
    sent = stream(producer, [(i, row()) for i in range(10)], config,
                  sleep=lambda s: now.__setitem__(0, now[0] + s), clock=lambda: now[0])
    assert sent == 12                                  # rows 5 and 10 are sent twice
    assert abs(now[0] - 1.0) < 1e-9                    # 10 rows at 10/s take one second
    assert all(key == body["card_id"] for _, key, body in producer.sent)
    assert producer.sent[4][2] == producer.sent[5][2]



def test_stream_raises_when_flush_leaves_messages_queued(settings):
    class PendingProducer(FakeProducer):
        def flush(self, timeout):
            return 2

    producer = PendingProducer()

    with pytest.raises(RuntimeError, match="2 message"):
        stream(producer, [(0, row())], settings)


def test_stream_raises_on_delivery_failure(settings):
    class FailedProducer(FakeProducer):
        def produce(self, topic, key, value, on_delivery):
            on_delivery("broker unavailable", None)

    producer = FailedProducer()

    with pytest.raises(RuntimeError, match="broker unavailable"):
        stream(producer, [(0, row())], settings)
