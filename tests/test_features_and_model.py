import fakeredis
import pytest

from fraud.drift import assess
from fraud.features import InMemoryFeatureStore, RedisFeatureStore
from fraud.train import best_threshold, total_cost

import numpy as np

EVENTS = [(f"t{i}", "c", ts, amt) for i, (ts, amt) in
          enumerate([(0, 10.0), (100, 20.0), (200, 90.0), (5000, 15.0)])]


def test_feature_values():
    out = [InMemoryFeatureStore().get_features(*EVENTS[0])]
    assert out[0] == {"hour_of_day": 0.0, "txn_count_1h": 1.0,
                      "amount_zscore": 0.0, "secs_since_last": -1.0}
    store = InMemoryFeatureStore()
    out = [store.get_features(*e) for e in EVENTS]
    assert out[2]["txn_count_1h"] == 3
    assert out[2]["amount_zscore"] == pytest.approx((90 - 15) / np.std([10, 20], ddof=1))
    assert out[3]["txn_count_1h"] == 1          # older events left the 1-hour window
    assert out[3]["secs_since_last"] == 4800


def test_online_equals_offline_and_redelivery_is_harmless():
    offline = InMemoryFeatureStore()
    online = RedisFeatureStore(fakeredis.FakeRedis())
    for event in EVENTS:
        expected = offline.get_features(*event)
        assert online.get_features(*event) == expected
        assert online.get_features(*event) == expected


def test_cost_threshold_is_optimal():
    rng = np.random.default_rng(0)
    y = (rng.random(500) < 0.05).astype(int)
    p = np.round(np.clip(rng.random(500) * 0.6 + 0.4 * y * rng.random(500), 0, 1), 2)
    chosen = best_threshold(y, p, 500, 10)
    brute = min(total_cost(y, p >= t, 500, 10) for t in [*np.unique(p), 2.0])
    assert total_cost(y, p >= chosen, 500, 10) == brute


def test_drift_detects_confidence_collapse():
    reference = {"mean_confidence": 0.99, "score_bins": [0, 0.5, 1.01],
                 "score_histogram": [0.999, 0.001], "flag_rate": 0.002}
    assert assess([0.001] * 1000, [False] * 1000, reference)["reasons"] == []
    assert "confidence_drop" in assess([0.45] * 1000, [False] * 1000, reference)["reasons"]
