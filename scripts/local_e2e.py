"""End-to-end check without Docker: real producer, consumer, model and database, with
librdkafka's built-in MOCK Kafka cluster in place of a broker.

Needs a throw-away PostgreSQL with the schema loaded (POSTGRES_* variables) and a Redis
(REDIS_URL). Run:  PYTHONPATH=src python scripts/local_e2e.py
"""
import os
import tempfile

import joblib
import redis
from confluent_kafka import Consumer, Producer

from fraud.config import Settings, postgres_dsn
from fraud.consumer import FraudScorer, run
from fraud.db import Repository
from fraud.explain import Explainer
from fraud.features import RedisFeatureStore
from fraud.producer import read_rows, stream
from fraud.train import train

os.environ.setdefault("ALLOW_SYNTHETIC_DATA", "true")
work = tempfile.mkdtemp()
cluster = Producer({"test.mock.num.brokers": 1})
metadata = cluster.list_topics(timeout=10)
bootstrap = ",".join(f"{b.host}:{b.port}" for b in metadata.brokers.values())
settings = Settings(kafka_bootstrap=bootstrap, model_path=f"{work}/fraud_model.pkl",
                    tps=2000, duplicate_every=100)

train(settings)
bundle = joblib.load(settings.model_path)
producer = Producer({"bootstrap.servers": bootstrap})
rows = list(read_rows(settings, bundle["data_source"]))[:2000]
sent = stream(producer, rows, settings)

store = RedisFeatureStore(redis.Redis.from_url(settings.redis_url))
store.seed(bundle["card_state"])
consumer = Consumer({"bootstrap.servers": bootstrap, "group.id": "e2e",
                     "enable.auto.commit": False, "auto.offset.reset": "earliest"})
consumer.subscribe([settings.tx_topic])
repo = Repository(postgres_dsn())
scorer = FraudScorer(bundle, store, repo, Producer({"bootstrap.servers": bootstrap}),
                     settings, Explainer(bundle["model"]))
handled = run(consumer, scorer, lambda: True, max_messages=sent)
with repo.pool.connection() as conn:
    stored, alerts, unpublished = conn.execute(
        """SELECT (SELECT count(*) FROM transactions), (SELECT count(*) FROM fraud_alerts),
                  (SELECT count(*) FROM fraud_alerts WHERE published_at IS NULL)""").fetchone()
print(f"sent={sent} consumed={handled} stored={stored} alerts={alerts} unpublished={unpublished}")
assert handled == sent and stored == len(rows) and unpublished == 0 and alerts > 0
consumer.close()
repo.close()
