import json

import pytest

from fraud.config import Settings
from fraud.features import PCA_COLUMNS


@pytest.fixture
def settings():
    return Settings(tps=10, duplicate_every=0, n_cards=10)


@pytest.fixture
def message():
    def make(**overrides):
        body = {"transaction_id": "tx-1", "card_id": "card-1", "event_seconds": 100.0,
                "amount": 25.5, "pca": {c: 0.0 for c in PCA_COLUMNS}, "ground_truth": 0}
        body.update(overrides)
        return json.dumps(body).encode()
    return make
