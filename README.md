# Real-Time Credit Card Fraud Detection with Kafka + ML

A CSV of card transactions is replayed into Kafka, scored by XGBoost, posted to a double-entry
ledger in PostgreSQL, and monitored on a Streamlit dashboard.

## Architecture

```text
creditcard.csv -> producer -> [transactions] -> consumer -> PostgreSQL (transactions, ledger, alerts)
                                                  |  ^  \-> [fraud-alerts] -> (optional) Kafka Streams
                                                  |  |
                                   SHAP <---------+  Redis (rolling features)
PostgreSQL -> FastAPI -> Streamlit        PostgreSQL -> drift monitor -> drift_log
```
## Dashboard Preview

The Streamlit dashboard provides visibility into transaction processing, fraud alerts, flagged transaction rates, and model explanations.

![Real-Time Fraud Detection Dashboard](Docs/images/fraud-dashboard.webp.png)

## Folder structure

```
fraud-detection/
├── docker-compose.yml      all services
├── Dockerfile              one Python image shared by all Python services
├── requirements.txt
├── .env.example            copy to .env
├── data/                   put creditcard.csv here
├── src/fraud/
│   ├── config.py           environment-based settings
│   ├── features.py         shared feature logic, Redis feature store
│   ├── synthetic.py        smoke-test data only
│   ├── train.py            training, cost-based threshold, evaluation
│   ├── producer.py         CSV -> Kafka
│   ├── consumer.py         scoring, idempotency, alerts, dead-letter topic
│   ├── db.py               ledger and alert outbox
│   ├── explain.py          SHAP
│   ├── drift.py            drift monitor
│   └── api.py              FastAPI
├── dashboard/app.py        Streamlit
├── sql/                    01_schema.sql, analysis_queries.sql
├── streams/                optional Java Kafka Streams job
├── scripts/local_e2e.py    end-to-end check without a Kafka broker
└── tests/
```

## Setup

1. Install Docker Desktop (or Docker Engine with Compose v2). Allow about 4 GB of memory.
2. Create the environment file and set `POSTGRES_PASSWORD`:
   `cp .env.example .env` (Windows PowerShell: `copy .env.example .env`)
3. Download `creditcard.csv` from https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud into `data/`.
   For a quick smoke test without it, set `ALLOW_SYNTHETIC_DATA=true`.
4. Start everything: `docker compose up --build` (later runs: `docker compose up`).
5. Open the dashboard at http://localhost:8501 and the API documentation at http://localhost:8000/docs.
6. Read the real evaluation results: `docker compose logs trainer`, or
   `docker compose cp trainer:/app/models/metrics.json .`
7. Stop with `docker compose down`. **Reset all state** with `docker compose down -v`.

Always reset with `down -v` when switching from synthetic to real data. Transaction ids are row
numbers, so old rows would make new ones look like duplicates. Reset too before replaying the
same file again, otherwise every message is (correctly) ignored as already processed.

At 10 transactions per second the replayed test period (about 57,000 rows) takes about 95 minutes.
Raise `TPS` for a faster demonstration.

### Useful commands

```bash
# SQL analysis
docker compose exec -T postgres sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB"' < sql/analysis_queries.sql
# Watch alerts on Kafka
docker compose exec kafka /opt/kafka/bin/kafka-console-consumer.sh --bootstrap-server kafka:9092 --topic fraud-alerts
# Optional Kafka Streams job (one-minute alert counts on topic fraud-alert-stats)
docker compose --profile streams up --build
# Retrain (set FORCE_RETRAIN=true in .env, or:)
docker compose run --rm -e FORCE_RETRAIN=true trainer && docker compose restart consumer api monitor
# Tests (Python 3.10-3.12)
python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt && pytest
```

The three database tests run only when `TEST_DATABASE_URL` points to a **throw-away** database;
they drop its `public` schema.

## Algorithms

**Training**
1. Sort by `Time`; build features in order.
2. Split 60 / 20 / 20 by time.
3. Fit a `class_weight='balanced'` logistic regression (baseline) and XGBoost
   (`scale_pos_weight`, or SMOTE on the training split via `IMBALANCE_STRATEGY=smote`).
4. On validation, choose the threshold `t` minimising `500 * FN(t) + 10 * FP(t)`.
5. Evaluate once on test: precision, recall, F1, AUC-PR, cost.

**Scoring one message**
1. Validate; invalid messages go to `transactions-dlq`.
2. Compute features (cached per `transaction_id`).
3. Score; if flagged, compute the top SHAP contributions.
4. In one database transaction: insert (skip if the id exists), post ledger lines, store the alert.
5. Publish unpublished alerts, then commit the Kafka offset.

**Ledger**: debit `cardholder_receivable`; credit `merchant_payable`, or `fraud_suspense` if flagged.
The database rejects unbalanced or edited entries.

**Drift check (every minute, last hour, at least 500 rows)**: alert if mean confidence is 15 % below
the training reference, or score PSI > 0.2, or the flag rate exceeds 3x the reference.

## Assumptions and limitations (read before an interview)

1. **No card id in the dataset.** `card_id` is synthetic, so velocity and z-score features show the
   technique but carry no genuine card behaviour. Do not claim that they improve detection.
2. **PCA features.** V1-V28 are anonymised; SHAP explains the model, not the business reason. The PCA
   was fitted by the data publisher, so it may include information from the test period.
3. **Threshold theory.** For calibrated probabilities the cost-optimal threshold is
   10 / (10 + 500) = 0.0196. Class weighting and SMOTE distort probabilities, so the threshold is
   searched empirically on validation instead. It rests on few frauds and is therefore noisy.
4. **Flat costs.** A $500 miss regardless of amount is a simplification. The dataset's amounts are not
   US dollars by documentation, and costs of true alerts (review time) are taken as zero.
5. **Two days of data** cannot show weekly or seasonal drift.
6. **Drift signal.** Confidence is near 1 for almost every legitimate transaction, so a 15 % fall
   would mean severe breakage. PSI and flag rate are the more useful signals. None measures accuracy.
7. **"Fraud rate" on the dashboard is the flagged rate**, which includes false positives. Use query 2
   in `sql/analysis_queries.sql` for precision and recall. Real labels would arrive days later.
8. **Delivery.** Database effects happen once per id. `fraud-alerts` is at-least-once.
9. **Scaling.** One consumer is run. Topics have 3 partitions keyed by card, so more can be added.
10. **Kafka Streams** is a Java library with no official Python version. The scoring service is a plain
    Python consumer; the optional Java job in `streams/` covers windowed aggregation.
11. **Not production security.** No TLS or authentication; ports are bound to localhost only.
    Never load a `.pkl` file from an untrusted source.

## Interview questions to prepare

- Why not accuracy? Predicting "never fraud" scores about 99.83 % and catches nothing.
- Why a time split? A random split lets the model learn from the future.
- What happens if the consumer crashes after the database commit? The message is redelivered, the
  insert is skipped, the unpublished alert is sent, and the offset is committed.


[def]: Docs/images/fraud-dashboard.webp