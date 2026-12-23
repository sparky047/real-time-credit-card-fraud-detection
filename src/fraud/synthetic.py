"""Small SYNTHETIC stand-in with the Kaggle schema, for smoke tests only.

Metrics obtained on this data say nothing about real fraud detection. Never quote them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from fraud.features import PCA_COLUMNS


def make_synthetic(n: int = 30_000, fraud_rate: float = 0.005, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    labels = (rng.random(n) < fraud_rate).astype(int)
    pcs = rng.normal(size=(n, len(PCA_COLUMNS)))
    pcs[labels == 1, :4] += np.array([-2.5, 2.0, -2.5, 2.0])
    frame = pd.DataFrame(pcs, columns=PCA_COLUMNS)
    frame.insert(0, "Time", np.sort(rng.uniform(0, 172_800, n)).round())
    frame["Amount"] = np.round(rng.lognormal(3.0, 1.2, n), 2)
    frame["Class"] = labels
    return frame
