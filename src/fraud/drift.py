"""Model-drift monitor. Every check looks at the last hour of predictions.

Signals (any one raises an alert):
  1. Mean confidence max(p, 1-p) is at least 15 % below the training reference (the requirement).
  2. PSI of the score distribution > 0.2 (a common rule of thumb).
  3. Flag rate more than 3x the reference rate.
Caveat: with 0.17 % fraud, mean confidence sits close to 1, so signal 1 fires only on severe
breakage. Signals 2 and 3 are more sensitive. None of them measures accuracy; that needs labels.
"""
from __future__ import annotations

import logging
import os
import time

import joblib
import numpy as np
import psycopg

from fraud.config import Settings, postgres_dsn

log = logging.getLogger("drift")
CONFIDENCE_DROP_LIMIT, PSI_LIMIT, FLAG_RATE_FACTOR = 0.15, 0.2, 3.0


def psi(expected, actual, eps: float = 1e-4) -> float:
    e = np.clip(np.asarray(expected, dtype=float), eps, None)
    a = np.clip(np.asarray(actual, dtype=float), eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def assess(probabilities, flags, reference: dict) -> dict:
    p = np.asarray(probabilities, dtype=float)
    confidence = float(np.mean(np.maximum(p, 1 - p)))
    drop = (reference["mean_confidence"] - confidence) / reference["mean_confidence"]
    histogram = np.histogram(p, bins=reference["score_bins"])[0] / len(p)
    score_psi = psi(reference["score_histogram"], histogram)
    flag_rate = float(np.mean(flags))
    reasons = []
    if drop >= CONFIDENCE_DROP_LIMIT:
        reasons.append("confidence_drop")
    if score_psi > PSI_LIMIT:
        reasons.append("score_psi")
    # floor the reference so that one alert in a tiny reference rate is not an alarm
    if flag_rate > FLAG_RATE_FACTOR * max(reference["flag_rate"], 0.001):
        reasons.append("flag_rate")
    return {"confidence": confidence, "baseline": reference["mean_confidence"],
            "drop_pct": 100 * drop, "psi": score_psi, "flag_rate": flag_rate,
            "n": len(p), "reasons": reasons}


def check_once(conn, reference: dict, min_samples: int) -> dict | None:
    rows = conn.execute(
        """SELECT fraud_probability, is_flagged FROM transactions
           WHERE processed_at >= now() - interval '1 hour'""").fetchall()
    if len(rows) < min_samples:
        return None
    result = assess([r[0] for r in rows], [r[1] for r in rows], reference)
    conn.execute(
        """INSERT INTO drift_log (window_confidence, baseline_confidence, confidence_drop_pct,
               score_psi, flag_rate, sample_size, is_alert, reason)
           VALUES (%s,%s,%s,%s,%s,%s,%s,%s)""",
        (result["confidence"], result["baseline"], result["drop_pct"], result["psi"],
         result["flag_rate"], result["n"], bool(result["reasons"]), ",".join(result["reasons"])))
    conn.commit()
    if result["reasons"]:
        log.warning("MODEL DRIFT ALERT: %s", result)
    return result


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    settings = Settings()
    reference = joblib.load(settings.model_path)["reference"]
    interval = float(os.getenv("DRIFT_INTERVAL_SECONDS", "60"))
    minimum = int(os.getenv("DRIFT_MIN_SAMPLES", "500"))
    while True:
        try:
            with psycopg.connect(postgres_dsn()) as conn:
                log.info("drift check: %s", check_once(conn, reference, minimum) or
                         "not enough data yet")
        except psycopg.OperationalError as exc:
            log.error("database unavailable: %s", exc)
        time.sleep(interval)


if __name__ == "__main__":
    main()
