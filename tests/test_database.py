"""Integration tests against a real PostgreSQL. Skipped unless TEST_DATABASE_URL is set.
WARNING: they drop and recreate the public schema, so use a throw-away database."""
import json
import os
from pathlib import Path

import psycopg
import pytest

from fraud.db import IdempotencyConflictError, Repository

DSN = os.getenv("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not DSN, reason="TEST_DATABASE_URL not set")
SCHEMA = (Path(__file__).parent.parent / "sql" / "01_schema.sql").read_text()


@pytest.fixture
def repo():
    with psycopg.connect(DSN, autocommit=True) as conn:
        conn.execute("DROP SCHEMA public CASCADE; CREATE SCHEMA public")
        conn.execute(SCHEMA)
    repository = Repository(DSN)
    yield repository
    repository.close()


def count(sql):
    with psycopg.connect(DSN) as conn:
        return conn.execute(sql).fetchone()[0]


def test_idempotent_balanced_ledger_and_outbox(repo, message):
    body = json.loads(message())
    assert repo.save(body, 0.9, 0.5, {}, [], "v1") is True
    assert repo.save(body, 0.9, 0.5, {}, [], "v1") is False
    assert count("SELECT count(*) FROM transactions") == 1
    assert count("SELECT count(*) FROM ledger_entries") == 2
    assert count("SELECT account FROM ledger_entries WHERE direction='CREDIT'") == "fraud_suspense"
    assert repo.unpublished_alert("tx-1")["amount"] == 25.5
    repo.mark_published("tx-1")
    assert repo.unpublished_alert("tx-1") is None


def test_zero_amount_posts_no_ledger_lines(repo, message):
    assert repo.save(json.loads(message(amount=0)), 0.1, 0.5, {}, None, "v1")
    assert count("SELECT count(*) FROM ledger_entries") == 0


def test_database_rejects_unbalanced_and_edited_entries(repo, message):
    repo.save(json.loads(message()), 0.1, 0.5, {}, None, "v1")
    repo.save(json.loads(message(transaction_id="tx-2", amount=0)), 0.1, 0.5, {}, None, "v1")
    with pytest.raises(psycopg.errors.RaiseException), psycopg.connect(DSN) as conn:
        conn.execute("""INSERT INTO ledger_entries (transaction_id, account, direction, amount)
                        VALUES ('tx-2','merchant_payable','CREDIT',5)""")
    with pytest.raises(psycopg.errors.RaiseException), psycopg.connect(DSN) as conn:
        conn.execute("UPDATE ledger_entries SET amount = 1")



def test_same_transaction_id_with_different_payload_is_rejected(repo, message):
    original = json.loads(message())

    assert repo.save(original, 0.9, 0.5, {}, [], "v1") is True

    conflicting = dict(original)
    conflicting["amount"] = 99.99

    with pytest.raises(IdempotencyConflictError):
        repo.save(conflicting, 0.9, 0.5, {}, [], "v1")

    assert count("SELECT count(*) FROM transactions") == 1
    assert count("SELECT count(*) FROM ledger_entries") == 2
    assert count("SELECT amount FROM transactions") == 25.50
