"""Unit tests for Batch 2 features: Auto Insights, Forecast Upgrade, Anomaly Explainer, Segmentation, Trust Layer."""

from __future__ import annotations

import pandas as pd
from fastapi.testclient import TestClient

from api.main import app, state
from src.auto_insights import run_auto_insights


def _batch2_sample_df() -> pd.DataFrame:
    dates = pd.date_range("2026-01-01", periods=120, freq="D")
    rows = []
    for i, dt in enumerate(dates):
        prod = ["Laptop", "Mouse", "Printer", "Desk"][i % 4]
        reg = ["North", "South", "East"][i % 3]
        seg = ["VIP", "Regular"][i % 2]
        cust = f"CUST-{(i % 15) + 1}"
        # Inject an obvious spike on day 60 and drop on day 90
        base_sales = 500.0 + (i * 4.0)
        if i == 60:
            base_sales = 4800.0
        elif i == 90:
            base_sales = 30.0
        profit = base_sales * (0.25 if prod != "Printer" else -0.10)
        rows.append(
            {
                "Transaction_ID": f"TXN-{i:04d}",
                "Date": dt.strftime("%Y-%m-%d"),
                "Customer_ID": cust,
                "Customer_Segment": seg,
                "Product": prod,
                "Region": reg,
                "Quantity": 1 + (i % 5),
                "Net_Sales_EUR": round(base_sales, 2),
                "Gross_Profit_EUR": round(profit, 2),
            }
        )
    return pd.DataFrame(rows)


def test_auto_insights_returns_ranked_findings_and_endpoint(tmp_path) -> None:
    df = _batch2_sample_df()
    res = run_auto_insights(df, date_columns=["Date"], lang="en")
    assert res["supported"] is True
    assert 5 <= res["findings_count"] <= 10
    for f in res["findings"]:
        assert {"title", "text", "number", "severity"}.issubset(f.keys())
        assert f["severity"] in {"good", "neutral", "risk"}

    res_ur = run_auto_insights(df, date_columns=["Date"], lang="roman_ur")
    assert res_ur["supported"] is True

    state.df = df
    state.date_columns = ["Date"]
    state.logger.log_path = tmp_path / "queries.jsonl"
    client = TestClient(app)
    api_res = client.get("/auto-insights?lang=en").json()
    assert api_res["supported"] is True
    assert api_res["findings_count"] >= 5


def test_forecast_upgrade_holt_winters_holdout_and_api(tmp_path) -> None:
    from src.analytics import forecast_sales

    df = _batch2_sample_df()
    res = forecast_sales(df, date_columns=["Date"], horizons=(7, 30, 90), lang="en")
    assert res["supported"] is True
    assert res["model_used"] in {
        "Holt-Winters (ExponentialSmoothing)",
        "Linear Trend + Weekday Fallback",
    }
    assert res["holdout"] is not None
    assert "mae" in res["holdout"] and "mape" in res["holdout"]
    assert len(res["assumptions"]) >= 2

    state.df = df
    state.date_columns = ["Date"]
    state.logger.log_path = tmp_path / "queries.jsonl"
    client = TestClient(app)
    api_fc = client.get("/forecast?lang=en").json()
    assert api_fc["supported"] is True
    assert api_fc["holdout"] is not None
    assert "assumptions" in api_fc


def test_anomaly_explainer_with_root_cause_and_api(tmp_path) -> None:
    from src.anomaly_explainer import explain_anomalies

    df = _batch2_sample_df()
    res = explain_anomalies(df, date_columns=["Date"], lang="en")
    assert res["supported"] is True
    assert res["count"] >= 2
    dates_found = {a["date"] for a in res["anomalies"]}
    assert "2026-03-02" in dates_found or "2026-04-01" in dates_found
    assert all(a["explanation"] for a in res["anomalies"])

    state.df = df
    state.date_columns = ["Date"]
    state.logger.log_path = tmp_path / "queries.jsonl"
    client = TestClient(app)
    api_anom = client.get("/anomalies?lang=roman_ur").json()
    assert api_anom["supported"] is True
    assert api_anom["count"] >= 2


def test_customer_segmentation_rfm_kmeans_and_api(tmp_path) -> None:
    from src.segmentation import segment_customers

    df = _batch2_sample_df()
    res = segment_customers(df, date_columns=["Date"], lang="en")
    assert res["supported"] is True
    assert 3 <= res["best_k"] <= 6
    assert set(res["segments_df"]["Segment"]).issubset({"Champions", "Loyal", "At Risk", "Lost"})
    assert res["figure"] is not None

    # Unsupported check when Customer or Date column is missing
    no_cust = df.drop(columns=["Customer_ID"])
    assert segment_customers(no_cust, date_columns=["Date"])["supported"] is False

    state.df = df
    state.date_columns = ["Date"]
    state.logger.log_path = tmp_path / "queries.jsonl"
    client = TestClient(app)
    api_seg = client.get("/segments?lang=roman_ur").json()
    assert api_seg["supported"] is True
    assert api_seg["best_k"] >= 3
