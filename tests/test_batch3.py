"""Unit tests for Batch 3A features: What-If, Data Quality, Recommendations, and web UI tabs."""

from __future__ import annotations

import pandas as pd
from fastapi.testclient import TestClient

from api.main import app, state
from src.data_quality import analyze_data_quality, clean_dataset
from src.recommendations import generate_recommendations
from src.whatif import simulate_what_if


def _batch3_df() -> pd.DataFrame:
    rows = []
    for i in range(30):
        disc = 0.0 if i < 10 else (0.15 if i < 20 else 0.35)
        qty = 2 + (i % 5)
        price = 100.0
        sales = qty * price * (1.0 - disc)
        profit = sales * (0.30 if disc < 0.30 else -0.15)
        region = "West " if i % 3 == 0 else ("west" if i % 3 == 1 else "East")
        rows.append(
            {
                "Order Date": f"2026-10-{(i % 28) + 1:02d}",
                "Product": "Widget" if disc >= 0.30 else "Gadget",
                "Region": region,
                "Quantity": qty,
                "Unit Price": price,
                "Discount": disc,
                "Sales": round(sales, 2),
                "Profit": round(profit, 2),
            }
        )
    # Add an exact duplicate row and an extreme outlier
    rows.append(dict(rows[0]))
    outlier = dict(rows[2])
    outlier["Sales"] = 99999.0
    rows.append(outlier)
    return pd.DataFrame(rows)


def test_whatif_module_and_get_post_endpoints(tmp_path) -> None:
    df = _batch3_df()
    res = simulate_what_if(df, discount_delta_pct=-10.0, price_delta_pct=5.0, volume_delta_pct=0.0, lang="en")
    assert res["supported"] is True
    assert res["is_estimate"] is True
    assert "revenue" in res["baseline"] and "profit" in res["simulated"]
    assert res["figure"] is not None

    state.df = df
    state.date_columns = ["Order Date"]
    state.logger.log_path = tmp_path / "queries.jsonl"
    client = TestClient(app)

    post_r = client.post(
        "/what-if",
        json={"discount_change_pct": -10, "price_change_pct": 5, "volume_change_pct": 0},
    )
    assert post_r.status_code == 200
    assert post_r.json()["supported"] is True

    get_r = client.get("/what-if?discount_change_pct=-10")
    assert get_r.status_code == 200
    assert get_r.json()["supported"] is True


def test_data_quality_report_and_safe_clean_preserves_outliers(tmp_path) -> None:
    df = _batch3_df()
    rep = analyze_data_quality(df, date_columns=["Order Date"], lang="en")
    assert rep["supported"] is True
    assert 0.0 <= rep["score"] <= 100.0
    assert rep["duplicate_rows"] >= 1
    assert len(rep["inconsistent_categories"]) >= 1
    assert len(rep["outliers"]) >= 1

    cleaned = clean_dataset(df, date_columns=["Order Date"], lang="roman_ur")
    assert cleaned["supported"] is True
    assert cleaned["after"]["duplicates"] == 0
    assert cleaned["after"]["inconsistent_categories"] == 0
    # Extreme outlier MUST still exist after cleaning
    assert float(cleaned["cleaned_df"]["Sales"].max()) == 99999.0

    state.df = df
    state.date_columns = ["Order Date"]
    state.logger.log_path = tmp_path / "queries.jsonl"
    client = TestClient(app)

    dq_get = client.get("/data-quality")
    assert dq_get.status_code == 200 and dq_get.json()["supported"] is True

    dq_clean = client.post("/data-quality/clean")
    assert dq_clean.status_code == 200 and dq_clean.json()["after"]["duplicates"] == 0


def test_recommendations_attached_to_profit_leaks_and_briefing(tmp_path) -> None:
    df = _batch3_df()
    recs = generate_recommendations(df, lang="en")
    assert recs["supported"] is True
    assert recs["is_estimate"] is True
    assert len(recs["recommendations"]) >= 1
    assert "[Estimate]" in recs["recommendations"][0]["impact_label"]

    state.df = df
    state.date_columns = ["Order Date"]
    state.logger.log_path = tmp_path / "queries.jsonl"
    client = TestClient(app)

    pl = client.get("/profit-leaks").json()
    assert pl["supported"] is True
    assert isinstance(pl.get("recommendations"), list) and len(pl["recommendations"]) >= 1

    eb = client.get("/executive-briefing?format=json").json()
    assert eb["supported"] is True
    assert isinstance(eb.get("recommendations"), list) and len(eb["recommendations"]) >= 1
