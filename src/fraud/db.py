"""PostgreSQL access: idempotent transaction storage, double-entry ledger, alert outbox.

Algorithm per scored transaction (ONE database transaction, all or nothing):
  1. INSERT into transactions ... ON CONFLICT DO NOTHING. No row returned = duplicate -> stop.
  2. Post two ledger lines: DEBIT cardholder_receivable, CREDIT merchant_payable
     (or fraud_suspense when flagged, so suspicious money is held, not released).
  3. If flagged, insert into fraud_alerts with published_at = NULL (the outbox).
"""
from __future__ import annotations

import hashlib
import json
import logging
from decimal import Decimal

from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

log = logging.getLogger("db")


class IdempotencyConflictError(RuntimeError):
    """Raised when a transaction ID is reused with a different payload."""


def payload_hash(message: dict) -> str:
    return hashlib.sha256(json.dumps(message, sort_keys=True).encode()).hexdigest()


class Repository:
    def __init__(self, dsn: str) -> None:
        self.pool = ConnectionPool(dsn, min_size=1, max_size=4, open=True)

    def close(self) -> None:
        self.pool.close()

    def save(self, message: dict, probability: float, threshold: float, features: dict,
             reasons: list | None, model_version: str) -> bool:
        """Return True if newly processed, False if this transaction_id was already processed."""
        tx_id, amount = message["transaction_id"], Decimal(str(message["amount"]))
        flagged = probability >= threshold
        digest = payload_hash(message)
        with self.pool.connection() as conn, conn.transaction():
            inserted = conn.execute(
                """INSERT INTO transactions (transaction_id, card_id, event_seconds, amount,
                       fraud_probability, confidence, is_flagged, ground_truth, features,
                       payload_hash, model_version)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                   ON CONFLICT (transaction_id) DO NOTHING RETURNING transaction_id""",
                (tx_id, message["card_id"], message["event_seconds"], amount, probability,
                 max(probability, 1 - probability), flagged, message.get("ground_truth"),
                 Jsonb(features), digest, model_version)).fetchone()
            if inserted is None:
                stored_row = conn.execute(
                    "SELECT payload_hash FROM transactions WHERE transaction_id=%s",
                    (tx_id,)).fetchone()

                if stored_row is None:
                    raise RuntimeError(
                        f"Transaction {tx_id} conflicted but could not be retrieved"
                    )

                stored = stored_row[0]

                if stored != digest:
                    raise IdempotencyConflictError(
                        f"Transaction ID {tx_id} was reused with a different payload"
                    )

                return False
            if amount > 0:  # zero-value authorisations move no money, so post nothing
                credit = "fraud_suspense" if flagged else "merchant_payable"
                for account, direction in (("cardholder_receivable", "DEBIT"), (credit, "CREDIT")):
                    conn.execute(
                        """INSERT INTO ledger_entries (transaction_id, account, direction, amount)
                           VALUES (%s,%s,%s,%s)""", (tx_id, account, direction, amount))
            if flagged:
                conn.execute(
                    """INSERT INTO fraud_alerts (transaction_id, card_id, amount,
                           fraud_probability, threshold, top_reasons)
                       VALUES (%s,%s,%s,%s,%s,%s)""",
                    (tx_id, message["card_id"], amount, probability, threshold,
                     Jsonb(reasons or [])))
        return True

    def unpublished_alert(self, tx_id: str) -> dict | None:
        with self.pool.connection() as conn:
            row = conn.execute(
                """SELECT transaction_id, card_id, amount, fraud_probability, top_reasons
                   FROM fraud_alerts WHERE transaction_id=%s AND published_at IS NULL""",
                (tx_id,)).fetchone()
        if row is None:
            return None
        return {"transaction_id": row[0], "card_id": row[1], "amount": float(row[2]),
                "fraud_probability": row[3], "top_reasons": row[4]}

    def mark_published(self, tx_id: str) -> None:
        with self.pool.connection() as conn:
            conn.execute("UPDATE fraud_alerts SET published_at=now() WHERE transaction_id=%s",
                         (tx_id,))
