"""Train, evaluate and save the fraud model.

Procedure:
  1. Load the CSV and add the engineered features in time order.
  2. Split by TIME: first 60 % train, next 20 % validation, last 20 % test (never shuffled).
  3. Fit a class-weighted logistic-regression baseline and an XGBoost model on train only.
  4. Choose each decision threshold on validation by minimising 500*FN + 10*FP.
  5. Report precision, recall, F1, AUC-PR and cost on the untouched test split.
  6. Save model, threshold, drift reference and card history to fraud_model.pkl.
"""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from fraud.config import Settings
from fraud.features import (FEATURE_COLUMNS, InMemoryFeatureStore, PCA_COLUMNS, assign_card_id,
                            transaction_id)
from fraud.synthetic import make_synthetic

log = logging.getLogger("train")
SCORE_BINS = [0.0, 0.0001, 0.001, 0.01, 0.1, 0.5, 1.0000001]  # fixed bins for drift (PSI)


def load_data(settings: Settings) -> tuple[pd.DataFrame, str]:
    path = Path(settings.csv_path)
    if path.exists():
        frame, source = pd.read_csv(path), "kaggle_csv"
    elif os.getenv("ALLOW_SYNTHETIC_DATA", "false").lower() == "true":
        log.warning("CSV not found: using SYNTHETIC data. Results are NOT meaningful.")
        frame, source = make_synthetic(), "synthetic"
    else:
        raise FileNotFoundError(
            f"{path} not found. Download creditcard.csv from Kaggle (mlg-ulb/creditcardfraud) "
            "into ./data, or set ALLOW_SYNTHETIC_DATA=true for a smoke test.")
    missing = {"Time", "Amount", "Class", *PCA_COLUMNS} - set(frame.columns)
    if missing:
        raise ValueError(f"CSV is missing columns: {sorted(missing)}")
    if not frame["Time"].is_monotonic_increasing:
        raise ValueError("CSV must be sorted by Time, otherwise the time split leaks the future.")
    return frame, source


def add_features(frame: pd.DataFrame, n_cards: int, store: InMemoryFeatureStore,
                 start: int, stop: int) -> pd.DataFrame:
    rows = []
    for i, ts, amount in zip(range(start, stop), frame["Time"].iloc[start:stop],
                             frame["Amount"].iloc[start:stop]):
        tx = transaction_id(i)
        rows.append(store.get_features(tx, assign_card_id(tx, n_cards), float(ts), float(amount)))
    engineered = pd.DataFrame(rows, index=frame.index[start:stop])
    return pd.concat([frame.iloc[start:stop], engineered], axis=1)


def total_cost(y: np.ndarray, flagged: np.ndarray, cost_fn: float, cost_fp: float) -> float:
    return float(cost_fn * np.sum((y == 1) & ~flagged) + cost_fp * np.sum((y == 0) & flagged))


def best_threshold(y, prob, cost_fn: float, cost_fp: float) -> float:
    """Exact search: evaluate every distinct score in O(n log n)."""
    y, prob = np.asarray(y), np.asarray(prob, dtype=float)
    order = np.argsort(-prob, kind="stable")
    p, t = prob[order], y[order]
    last_of_group = np.r_[p[1:] != p[:-1], True]
    tp = np.cumsum(t)[last_of_group]
    fp = np.cumsum(1 - t)[last_of_group]
    costs = cost_fn * (t.sum() - tp) + cost_fp * fp
    i = int(np.argmin(costs))
    if cost_fn * t.sum() <= costs[i]:          # flagging nothing is cheapest
        return float(np.nextafter(p[0], np.inf))
    return float(p[last_of_group][i])


def evaluate(y, prob, threshold: float, settings: Settings) -> dict:
    y = np.asarray(y)
    flagged = np.asarray(prob) >= threshold
    tn, fp, fn, tp = confusion_matrix(y, flagged, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y, flagged, zero_division=0)),
        "recall": float(recall_score(y, flagged, zero_division=0)),
        "f1": float(f1_score(y, flagged, zero_division=0)),
        "auc_pr": float(average_precision_score(y, prob)),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "cost": total_cost(y, flagged, settings.cost_fn, settings.cost_fp),
    }


def train(settings: Settings) -> dict:
    frame, source = load_data(settings)
    n = len(frame)
    train_end, valid_end = int(n * 0.6), int(n * 0.8)

    store = InMemoryFeatureStore()
    head = add_features(frame, settings.n_cards, store, 0, valid_end)
    card_state = dict(store.cards)             # history available when live replay begins
    data = pd.concat([head, add_features(frame, settings.n_cards, store, valid_end, n)])

    splits = {"train": data.iloc[:train_end], "valid": data.iloc[train_end:valid_end],
              "test": data.iloc[valid_end:]}
    for name, part in splits.items():
        if part["Class"].nunique() < 2:
            raise ValueError(f"The {name} split needs both classes.")
    X = {k: v[FEATURE_COLUMNS] for k, v in splits.items()}
    y = {k: v["Class"].to_numpy() for k, v in splits.items()}

    baseline = make_pipeline(StandardScaler(),
                             LogisticRegression(class_weight="balanced", max_iter=2000))
    baseline.fit(X["train"], y["train"])

    X_fit, y_fit, weight = X["train"], y["train"], 1.0
    if settings.imbalance_strategy == "smote":
        from imblearn.over_sampling import SMOTE  # applied to the TRAIN split only
        X_fit, y_fit = SMOTE(random_state=42).fit_resample(X_fit, y_fit)
    elif settings.imbalance_strategy == "scale_pos_weight":
        weight = float((y_fit == 0).sum() / (y_fit == 1).sum())  # XGBoost's 'balanced'
    else:
        raise ValueError("IMBALANCE_STRATEGY must be scale_pos_weight or smote")

    model = XGBClassifier(
        n_estimators=600, max_depth=4, learning_rate=0.05, subsample=0.9,
        colsample_bytree=0.9, min_child_weight=5, reg_lambda=2.0, scale_pos_weight=weight,
        eval_metric="aucpr", early_stopping_rounds=50, tree_method="hist",
        random_state=42, n_jobs=4)
    model.fit(X_fit, y_fit, eval_set=[(X["valid"], y["valid"])], verbose=False)

    results, thresholds, valid_prob = {}, {}, {}
    for name, estimator in (("logistic_regression", baseline), ("xgboost", model)):
        valid_prob[name] = estimator.predict_proba(X["valid"])[:, 1]
        thresholds[name] = best_threshold(y["valid"], valid_prob[name],
                                          settings.cost_fn, settings.cost_fp)
        test_prob = estimator.predict_proba(X["test"])[:, 1]
        results[name] = evaluate(y["test"], test_prob, thresholds[name], settings)
        if name == "xgboost":
            results["xgboost_at_0.5"] = evaluate(y["test"], test_prob, 0.5, settings)

    p = valid_prob["xgboost"]
    reference = {
        "mean_confidence": float(np.mean(np.maximum(p, 1 - p))),
        "score_histogram": (np.histogram(p, bins=SCORE_BINS)[0] / len(p)).tolist(),
        "score_bins": SCORE_BINS,
        "flag_rate": float(np.mean(p >= thresholds["xgboost"])),
    }
    metrics = {
        "data_source": source, "rows": n, "imbalance_strategy": settings.imbalance_strategy,
        "fraud_counts": {k: int(v.sum()) for k, v in y.items()},
        "cost_if_nothing_flagged": float(settings.cost_fn * y["test"].sum()),
        "test": results,
    }
    bundle = {
        "model": model, "threshold": thresholds["xgboost"], "features": FEATURE_COLUMNS,
        "version": datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S"),
        "data_source": source, "reference": reference, "card_state": card_state,
        "n_cards": settings.n_cards,
    }
    path = Path(settings.model_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    (path.parent / "metrics.json").write_text(json.dumps(metrics, indent=2))
    log.info("Saved %s\n%s", path, json.dumps(metrics, indent=2))
    return metrics


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    settings = Settings()
    path = Path(settings.model_path)
    if path.exists() and os.getenv("FORCE_RETRAIN", "false").lower() != "true":
        old = joblib.load(path)["data_source"]
        if not (old == "synthetic" and Path(settings.csv_path).exists()):
            log.info("Model already present (data: %s); skipping training.", old)
            return
    train(settings)


if __name__ == "__main__":
    main()
