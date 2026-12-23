"""Feature engineering shared by training AND live scoring (prevents training/serving skew).

IMPORTANT ASSUMPTION: the Kaggle dataset has no card identifier. We assign a SYNTHETIC card_id by
hashing the transaction_id. The assignment never looks at the label, so it cannot leak, but it also
means the per-card features demonstrate the engineering pattern and should not be expected to add
real predictive power. With real card data only `assign_card_id` needs to be removed.

Algorithm for one transaction (event time t, amount a):
  1. rolling count  = 1 + number of this card's transactions in the previous 3600 s
  2. amount z-score = (a - mean of PREVIOUS amounts) / std of previous amounts (0 if < 2 previous)
  3. seconds since last = t - previous t (-1 for the card's first transaction)
  4. update the card state (Welford's online mean/variance) AFTER computing the features
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any

PCA_COLUMNS = [f"V{i}" for i in range(1, 29)]
ENGINEERED_COLUMNS = ["hour_of_day", "txn_count_1h", "amount_zscore", "secs_since_last"]
FEATURE_COLUMNS = PCA_COLUMNS + ["Amount"] + ENGINEERED_COLUMNS
WINDOW_SECONDS = 3600.0
FEATURE_CACHE_TTL = 7 * 24 * 3600  # must exceed the longest possible redelivery delay


def transaction_id(row_index: int) -> str:
    """Deterministic id: replaying the same CSV row always yields the same id."""
    return f"tx-{row_index:07d}"


def assign_card_id(tx_id: str, n_cards: int) -> str:
    digest = hashlib.sha256(tx_id.encode()).digest()
    return f"card-{int.from_bytes(digest[:8], 'big') % n_cards:05d}"


def empty_state() -> dict[str, Any]:
    return {"count": 0, "mean": 0.0, "m2": 0.0, "last_ts": None, "recent": []}


def compute_features(state: dict, ts: float, amount: float) -> tuple[dict, dict]:
    """Pure function: (card state, event) -> (features, new state). The input is not modified."""
    recent = [t for t in state["recent"] if 0 <= ts - t <= WINDOW_SECONDS]
    count, mean, m2 = state["count"], state["mean"], state["m2"]

    zscore = 0.0
    if count >= 2:
        std = math.sqrt(m2 / (count - 1))
        if std > 1e-9:
            zscore = (amount - mean) / std

    since_last = -1.0 if state["last_ts"] is None else max(0.0, ts - state["last_ts"])
    features = {
        "hour_of_day": float(int(ts // 3600) % 24),
        "txn_count_1h": float(len(recent) + 1),
        "amount_zscore": float(zscore),
        "secs_since_last": float(since_last),
    }

    count += 1
    delta = amount - mean
    mean += delta / count
    m2 += delta * (amount - mean)
    new_state = {"count": count, "mean": mean, "m2": m2,
                 "last_ts": ts, "recent": recent + [ts]}
    return features, new_state


class InMemoryFeatureStore:
    """Used by training and unit tests."""

    def __init__(self) -> None:
        self.cards: dict[str, dict] = {}

    def get_features(self, tx_id: str, card_id: str, ts: float, amount: float) -> dict:
        features, self.cards[card_id] = compute_features(
            self.cards.get(card_id, empty_state()), ts, amount)
        return features


class RedisFeatureStore:
    """Online feature store.

    Idempotent: features are cached per transaction_id and written in the same MULTI block as the
    card state, so a redelivered message cannot be counted twice. Assumes one writer per card,
    which holds because Kafka messages are keyed by card_id.
    """

    def __init__(self, client) -> None:
        self.r = client

    def get_features(self, tx_id: str, card_id: str, ts: float, amount: float) -> dict:
        cache_key = f"feat:{tx_id}"
        cached = self.r.get(cache_key)
        if cached:
            return json.loads(cached)
        raw = self.r.get(f"card:{card_id}")
        features, new_state = compute_features(
            json.loads(raw) if raw else empty_state(), ts, amount)
        pipe = self.r.pipeline(transaction=True)
        pipe.set(f"card:{card_id}", json.dumps(new_state))
        pipe.set(cache_key, json.dumps(features), ex=FEATURE_CACHE_TTL)
        pipe.execute()
        return features

    def seed(self, cards: dict[str, dict]) -> None:
        """Load history from training so the replay does not start cold. Never overwrites."""
        pipe = self.r.pipeline(transaction=False)
        for card_id, state in cards.items():
            pipe.set(f"card:{card_id}", json.dumps(state), nx=True)
        pipe.execute()
