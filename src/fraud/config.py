"""Central configuration. Every setting comes from environment variables (see .env.example)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default: str) -> str:
    value = os.getenv(name)
    return value if value not in (None, "") else default


def require_env(name: str) -> str:
    """Return a mandatory setting; fail loudly instead of falling back to a hard-coded secret."""
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Environment variable {name} is required. Copy .env.example to .env.")
    return value


def postgres_dsn() -> str:
    from psycopg.conninfo import make_conninfo  # quoting-safe for any password

    return make_conninfo(
        host=_env("POSTGRES_HOST", "postgres"),
        port=_env("POSTGRES_PORT", "5432"),
        dbname=require_env("POSTGRES_DB"),
        user=require_env("POSTGRES_USER"),
        password=require_env("POSTGRES_PASSWORD"),
    )


@dataclass(frozen=True)
class Settings:
    kafka_bootstrap: str = field(default_factory=lambda: _env("KAFKA_BOOTSTRAP", "kafka:9092"))
    tx_topic: str = field(default_factory=lambda: _env("TX_TOPIC", "transactions"))
    alert_topic: str = field(default_factory=lambda: _env("ALERT_TOPIC", "fraud-alerts"))
    dlq_topic: str = field(default_factory=lambda: _env("DLQ_TOPIC", "transactions-dlq"))
    consumer_group: str = field(default_factory=lambda: _env("CONSUMER_GROUP", "fraud-scorer"))
    redis_url: str = field(default_factory=lambda: _env("REDIS_URL", "redis://redis:6379/0"))

    csv_path: str = field(default_factory=lambda: _env("CSV_PATH", "data/creditcard.csv"))
    model_path: str = field(default_factory=lambda: _env("MODEL_PATH", "models/fraud_model.pkl"))
    n_cards: int = field(default_factory=lambda: int(_env("N_CARDS", "5000")))

    tps: float = field(default_factory=lambda: float(_env("TPS", "10")))
    replay_start_fraction: float = field(
        default_factory=lambda: float(_env("REPLAY_START_FRACTION", "0.8")))
    duplicate_every: int = field(default_factory=lambda: int(_env("REPLAY_DUPLICATE_EVERY", "200")))

    cost_fn: float = field(default_factory=lambda: float(_env("COST_FALSE_NEGATIVE", "500")))
    cost_fp: float = field(default_factory=lambda: float(_env("COST_FALSE_POSITIVE", "10")))
    imbalance_strategy: str = field(
        default_factory=lambda: _env("IMBALANCE_STRATEGY", "scale_pos_weight"))
