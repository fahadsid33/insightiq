"""Unit tests for Batch 1 features: KPI Cards, Profit Leaks, Statistical Proof, Pareto & ABC, Executive Briefing."""

from __future__ import annotations

import pandas as pd
from fastapi.testclient import TestClient

from api.main import app, state
from src.executive_briefing import generate_executive_briefing
from src.kpi_cards import compute_period_kpi_cards
from src.pareto_abc import compute_pareto_abc
from src.profit_leaks import find_profit_leaks
from src.stat_proof import run_statistical_proof


def _batch1_sample_df() -> pd.DataFrame:
    dates = pd.date_range("2026-10-01", periods=40, freq="D")
    rows = []
    for i, dt in enumerate(dates):
        is_second_half = i >= 20
        prod = ["Laptop", "Mouse", "Printer", "Cable"][i % 4]
        reg = ["North", "South"][i % 2]
        seg = ["VIP", "Regular"][i % 2]
        disc = 0.35 if prod == "Printer" else 0.05
        sales = (1200.0 if prod == "Laptop" else (400.0 if prod == "Printer" else 120.0)) * (1.2 if is_second_half else 1.0)
        profit = -150.0 if prod == "Printer" else (300.0 if prod == "Laptop" else 35.0)
        rows.append(
            {
                "Transaction_ID": f"TXN-{i:04d}",
                "Date": dt.strftime("%Y-%m-%d"),
                "Product": prod,
                "Region": reg,
                "Customer_Segment": seg,
                "Customer_ID": f"CUST-{(i % 6) + 1}",
                "Discount_Rate": disc,
                "Net_Sales_EUR": sales,
                "Gross_Profit_EUR": profit,
                "Returned": "Yes" if (prod == "Printer" and i % 2 == 0) else "No",
            }
        )
    return pd.DataFrame(rows)


def test_kpi_cards_period_comparison_en_and_roman_ur() -> None:
    df = _batch1_sample_df()
    res_en = compute_period_kpi_cards(df, date_columns=["Date"], period="30d", lang="en")
    assert res_en["supported"] is True
    assert res_en["has_previous_period"] is True
    cards = {c["key"]: c for c in res_en["cards"]}
    assert cards["revenue"]["value"] > 0
    assert cards["revenue"]["arrow"] == "▲"
    assert cards["revenue"]["pct_change"] > 0
    assert cards["orders"]["value"] == 20

    res_ur = compute_period_kpi_cards(df, date_columns=["Date"], period="monthly", lang="roman_ur")
    assert res_ur["supported"] is True
    assert "Muddat" in res_ur["summary"]


def test_profit_leak_finder_ranks_losses() -> None:
    df = _batch1_sample_df()
    res = find_profit_leaks(df, top_n=5, lang="roman_ur")
    assert res["supported"] is True
    assert res["loss_order_count"] == 10
    assert res["total_money_lost"] == 1500.0
    ranked = res["ranked_leaks_df"]
    assert not ranked.empty
    assert "Printer" in ranked["Name"].values
    assert res["figure"] is not None
    assert "nuksan" in res["explanation"].lower()


def test_statistical_proof_ttest_anova_and_chisquare() -> None:
    df = _batch1_sample_df()

    # 2 groups -> Welch's t-test
    ttest_res = run_statistical_proof(df, group_col="Region", target_col="Net_Sales_EUR", lang="en")
    assert ttest_res["supported"] is True
    assert ttest_res["test_name"] == "Welch's t-test"
    assert 0.0 <= ttest_res["p_value"] <= 1.0

    # 4 groups -> One-way ANOVA (Laptop vs Mouse vs Printer vs Cable)
    anova_res = run_statistical_proof(df, group_col="Product", target_col="Net_Sales_EUR", lang="roman_ur")
    assert anova_res["supported"] is True
    assert anova_res["test_name"] == "One-way ANOVA"
    assert anova_res["is_significant"] is True
    assert "asli hai" in anova_res["verdict"]

    # Categorical target -> Chi-square
    chi_res = run_statistical_proof(df, group_col="Product", target_col="Returned", lang="en")
    assert chi_res["supported"] is True
    assert chi_res["test_name"] == "Chi-square test"


def test_pareto_abc_classification() -> None:
    df = _batch1_sample_df()
    res = compute_pareto_abc(df, entity="product", lang="en")
    assert res["supported"] is True
    assert res["class_counts"]["A"] >= 1
    assert set(res["pareto_df"]["ABC_Class"].unique()).issubset({"A", "B", "C"})
    assert res["figure"] is not None


def test_executive_briefing_exports_md_and_pdf() -> None:
    df = _batch1_sample_df()
    res = generate_executive_briefing(df, dataset_name="batch1_test.csv", date_columns=["Date"], period="30d", lang="en")
    assert res["supported"] is True
    assert len(res["wins"]) >= 1
    assert len(res["risks"]) >= 1
    assert len(res["actions"]) >= 1
    assert "[Estimate]" in res["actions"][0]["impact_label"]
    assert "# InsightIQ Executive Briefing" in res["markdown"]
    assert res["pdf_bytes"].startswith(b"%PDF")


def test_batch1_fastapi_endpoints_and_logging(tmp_path) -> None:
    df = _batch1_sample_df()
    state.df = df
    state.date_columns = ["Date"]
    state.dataset_name = "batch1_api.csv"
    state.logger.log_path = tmp_path / "queries.jsonl"

    client = TestClient(app)
    assert client.get("/kpis?period=30d&lang=en").json()["supported"] is True
    assert client.get("/profit-leaks?lang=roman_ur").json()["supported"] is True
    assert client.post("/stat-proof", json={"group_col": "Product", "target_col": "Net_Sales_EUR"}).json()["supported"] is True
    assert client.get("/pareto-abc?entity=product").json()["supported"] is True

    pdf_resp = client.get("/executive-briefing?format=pdf")
    assert pdf_resp.status_code == 200
    assert pdf_resp.content.startswith(b"%PDF")

    logs = state.logger.read_recent(limit=10)
    logged_modes = {entry["mode"] for entry in logs}
    assert {
        "feature:kpi_cards",
        "feature:profit_leaks",
        "feature:stat_proof",
        "feature:pareto_abc",
        "feature:executive_briefing",
    }.issubset(logged_modes)
