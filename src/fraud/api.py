"""Read-only FastAPI service used by the dashboard. Interactive docs at /docs."""
from __future__ import annotations

from contextlib import asynccontextmanager

import joblib
from fastapi import FastAPI, Query, Request
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from fraud.config import Settings, postgres_dsn


@asynccontextmanager
async def lifespan(app: FastAPI):
    bundle = joblib.load(Settings().model_path)
    app.state.model_info = {k: bundle[k] for k in ("version", "threshold", "data_source")}
    app.state.pool = ConnectionPool(postgres_dsn(), kwargs={"row_factory": dict_row}, open=True)
    yield
    app.state.pool.close()


app = FastAPI(title="Fraud Detection API", lifespan=lifespan)


def query(request: Request, sql: str, params: tuple = ()) -> list[dict]:
    with request.app.state.pool.connection() as conn:
        return conn.execute(sql, params).fetchall()


@app.get("/health")
def health(request: Request):
    query(request, "SELECT 1 AS ok")
    return {"status": "ok", "model": request.app.state.model_info}


@app.get("/stats")
def stats(request: Request):
    return query(request, """
        SELECT count(*) AS transactions,
               count(*) FILTER (WHERE is_flagged) AS flagged,
               coalesce(100.0 * count(*) FILTER (WHERE is_flagged) / nullif(count(*),0), 0)::float8
                   AS flag_rate_pct
        FROM transactions""")[0]


@app.get("/timeseries")
def timeseries(request: Request, minutes: int = Query(5, ge=1, le=60)):
    return query(request, """
        SELECT to_timestamp(floor(extract(epoch FROM processed_at) / 10) * 10) AS bucket,
               count(*) AS transactions,
               (100.0 * count(*) FILTER (WHERE is_flagged) / count(*))::float8 AS flag_rate_pct
        FROM transactions
        WHERE processed_at >= now() - make_interval(mins => %s)
        GROUP BY 1 ORDER BY 1""", (minutes,))


@app.get("/alerts")
def alerts(request: Request, limit: int = Query(10, ge=1, le=100)):
    return query(request, """
        SELECT created_at, transaction_id, card_id, amount::float8 AS amount,
               fraud_probability, top_reasons
        FROM fraud_alerts ORDER BY created_at DESC, transaction_id DESC LIMIT %s""", (limit,))


@app.get("/drift")
def drift(request: Request):
    rows = query(request, "SELECT * FROM drift_log ORDER BY checked_at DESC LIMIT 1")
    return rows[0] if rows else None
