"""Streamlit dashboard. It talks only to the FastAPI service, never to the database."""
import os

import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://api:8000")

st.set_page_config(page_title="Fraud Monitor", layout="wide")
st.title("Real-Time Fraud Monitor")


def get(path: str):
    response = requests.get(f"{API_URL}{path}", timeout=5)
    response.raise_for_status()
    return response.json()


@st.fragment(run_every=2)
def live_view() -> None:
    try:
        health, stats = get("/health"), get("/stats")
        series, alerts, drift = get("/timeseries?minutes=5"), get("/alerts?limit=10"), get("/drift")
    except requests.RequestException as exc:
        st.warning(f"Waiting for the API: {exc}")
        return

    if health["model"]["data_source"] == "synthetic":
        st.error("SYNTHETIC DATA: smoke-test mode. These numbers are not real results.")
    if drift and drift["is_alert"]:
        st.warning(f"Model drift alert: {drift['reason']}")

    a, b, c = st.columns(3)
    a.metric("Transactions processed", f"{stats['transactions']:,}")
    b.metric("Fraud alerts (flagged)", f"{stats['flagged']:,}")
    c.metric("Fraud rate (flagged)", f"{stats['flag_rate_pct']:.3f}%")

    st.subheader("Fraud rate (flagged), last 5 minutes, 10-second buckets")
    if series:
        frame = pd.DataFrame(series)
        frame["bucket"] = pd.to_datetime(frame["bucket"])
        st.line_chart(frame.set_index("bucket")["flag_rate_pct"])
    else:
        st.info("No transactions in the last 5 minutes.")

    st.subheader("Last 10 flagged transactions")
    if alerts:
        table = pd.DataFrame(alerts)
        table["top_reasons"] = table["top_reasons"].apply(
            lambda rs: ", ".join(f"{r['feature']} ({r['shap']:+.2f})" for r in rs[:3]))
        st.dataframe(table, hide_index=True)
    else:
        st.info("No alerts yet.")


live_view()
