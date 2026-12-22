"""Tests for human-friendly root-cause formatting and advanced Data Science analytics."""

from __future__ import annotations

import io

import pandas as pd

from bot.telegram_bot import TelegramBotCore
from src.analytics import (
    analyze_customers,
    analyze_profit_margins,
    check_inventory_alerts,
    detect_anomalies,
    forecast_sales,
    generate_business_pdf_report,
)
from src.llm_agent import InsightIQAgent
from src.logger import QueryLogger
from src.memory import ConversationMemory
from src.profiler import compute_dashboard_kpis, load_tabular_file
from src.root_cause import compute_root_cause, format_human_root_cause


def _sample_business_df() -> pd.DataFrame:
    dates = pd.date_range("2025-05-01", periods=45, freq="D")
    rows = []
    for idx, dt in enumerate(dates):
        prod = ["Stationery", "Furniture", "Electronics"][idx % 3]
        cat = ["Office Supplies", "Furniture", "Technology"][idx % 3]
        reg = ["East", "West", "South"][idx % 3]
        cust = f"Cust_{(idx % 8) + 1}"
        sales = 1200.0 + (idx * 25.0)
        profit = 240.0 if prod != "Electronics" else -150.0
        expense = 300.0
        qty = 5 + (idx % 4)
        stock = 4 if prod == "Electronics" else 35
        # Inject anomalies on specific days
        if idx == 20:
            sales = 30.0  # unusual drop
            expense = 4500.0  # unexpected high expense
        rows.append(
            {
                "Order Date": dt,
                "Product Name": prod,
                "Category": cat,
                "Region": reg,
                "Customer Name": cust,
                "Sales": sales,
                "Profit": profit,
                "Expense": expense,
                "Quantity": qty,
                "Stock": stock,
            }
        )
    return pd.DataFrame(rows)


def test_human_root_cause_formatting_removes_jargon() -> None:
    df = pd.DataFrame(
        {
            "Order Date": pd.to_datetime(
                ["2025-05-05", "2025-05-10", "2025-05-15", "2025-06-05", "2025-06-10", "2025-06-15"]
            ),
            "Region": ["East", "East", "South", "East", "East", "South"],
            "Category": ["Stationery", "Furniture", "Electronics", "Stationery", "Furniture", "Electronics"],
            "Quantity": [20, 7, 7, 36, 10, 5],
        }
    )
    report = compute_root_cause(
        df=df,
        date_col="Order Date",
        metric_col="Quantity",
        period_a="2025-05",
        period_b="2025-06",
        dimensions=["Region", "Category"],
    )

    roman_text = format_human_root_cause(report, "June mein quantity kyun barhi?")
    for forbidden in ("Metric:", "Dimension:", "Driver:", "Offset:", "Delta:", "Share of change"):
        assert forbidden not in roman_text
    assert "50.0%" in roman_text
    assert "34" in roman_text and "51" in roman_text
    assert "East" in roman_text and "South" in roman_text

    en_text = format_human_root_cause(report, "Why did quantity increase in June?")
    assert "50.0%" in en_text
    assert "increased" in en_text.lower()

    ur_text = format_human_root_cause(report, "جون میں سیلز کیوں بڑھی؟")
    assert "50.0%" in ur_text


def test_agent_and_telegram_root_cause_fallback_is_human_friendly(tmp_path) -> None:
    df = _sample_business_df()
    agent = InsightIQAgent(
        api_key="",
        gemini_api_key="",
        memory=ConversationMemory(),
        logger=QueryLogger(tmp_path / "q.jsonl"),
    )
    bot = TelegramBotCore(
        agent=agent,
        uploads_dir=tmp_path / "uploads",
        activity_log_path=tmp_path / "tg.jsonl",
    )
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    bot.handle_file_upload("c1", "biz.csv", csv_bytes)
    reply = bot.handle_text_question("c1", "June mein sales kyun kam hui?")
    assert "Metric:" not in reply
    assert "Driver:" not in reply
    assert "Delta:" not in reply


def test_forecast_anomalies_margins_customers_inventory_and_pdf() -> None:
    df = _sample_business_df()

    fc = forecast_sales(df, date_columns=["Order Date"], horizons=(7, 30, 90), lang="roman_ur")
    assert fc["supported"] is True
    assert set(fc["horizons"].keys()) == {7, 30, 90}
    assert len(fc["forecast_df"]) == 90
    assert fc["horizons"][30]["total"] > 0

    anom = detect_anomalies(df, date_columns=["Order Date"], lang="roman_ur")
    assert anom["supported"] is True
    assert anom["count"] >= 2
    types = {a["Type"] for a in anom["anomalies"]}
    assert "Unusual Sales Drop" in types
    assert "Unexpected High Expense" in types

    pm = analyze_profit_margins(df, lang="en")
    assert pm["supported"] is True
    assert "Product" in pm["breakdowns"]
    assert "Category" in pm["breakdowns"]
    assert "Region" in pm["breakdowns"]

    ci = analyze_customers(df, lang="en")
    assert ci["supported"] is True
    assert ci["total_customers"] == 8
    assert ci["repeat_customers"] == 8

    inv = check_inventory_alerts(df, low_stock_threshold=10, lang="en")
    assert inv["supported"] is True
    assert "Electronics" in inv["low_stock_df"]["Product Name"].values

    pdf_bytes, out_path = generate_business_pdf_report(
        df, dataset_name="sample.csv", period="monthly", date_columns=["Order Date"]
    )
    assert pdf_bytes.startswith(b"%PDF")
    assert out_path.exists()
    out_path.unlink(missing_ok=True)


def test_missing_columns_do_not_fake_results() -> None:
    minimal_df = pd.DataFrame({"Item": ["A", "B"], "Notes": ["ok", "ok"]})
    assert forecast_sales(minimal_df)["supported"] is False
    assert analyze_profit_margins(minimal_df)["supported"] is False
    assert analyze_customers(minimal_df)["supported"] is False
    assert check_inventory_alerts(minimal_df)["supported"] is False


def test_telegram_advanced_analytics_routing_and_pdf(tmp_path) -> None:
    df = _sample_business_df()
    bot = TelegramBotCore(
        uploads_dir=tmp_path / "uploads",
        activity_log_path=tmp_path / "tg.jsonl",
    )
    bot.handle_file_upload("chat99", "biz.csv", df.to_csv(index=False).encode("utf-8"))

    fc_bundle = bot.answer_with_artifacts("chat99", "Agle 30 din ki sales forecast batao")
    assert "30 din" in fc_bundle.text
    assert fc_bundle.chart_png is not None

    pdf_bundle = bot.generate_pdf_report_bundle("chat99", period="weekly")
    assert pdf_bundle.pdf_bytes is not None and pdf_bundle.pdf_bytes.startswith(b"%PDF")
    assert bot.activity_logger.list_chat_ids() == ["chat99"]


def test_multisheet_excel_loads_primary_data_sheet() -> None:
    summary_df = pd.DataFrame(
        {"Metric": ["Total Sales", "Total Profit"], "Value": [50000, 12000]}
    )
    dates = pd.date_range("2026-11-01", periods=20, freq="D")
    sales_df = pd.DataFrame(
        {
            "Transaction_ID": [f"TXN-{i:04d}" for i in range(20)],
            "Date": dates.strftime("%Y-%m-%d"),
            "Customer_ID": [f"C{(i % 5) + 1}" for i in range(20)],
            "Customer_Segment": ["VIP" if i % 2 == 0 else "Regular" for i in range(20)],
            "Product": ["Laptop", "Mouse", "Desk", "Chair"][:4] * 5,
            "Category": ["Electronics", "Electronics", "Furniture", "Furniture"] * 5,
            "Region": ["North", "South", "East", "West"] * 5,
            "Quantity_Sold": [2 + (i % 4) for i in range(20)],
            "Net_Sales_EUR": [500.0 + i * 25.0 for i in range(20)],
            "Gross_Profit_EUR": [120.0 + i * 5.0 for i in range(20)],
            "Stock_On_Hand_After_Sale": [4 + (i % 12) for i in range(20)],
        }
    )
    dict_df = pd.DataFrame({"Topic": ["Overview"], "Description": ["Retail dataset"]})

    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="Monthly Summary", index=False)
        sales_df.to_excel(writer, sheet_name="Sales Data 12K", index=False)
        dict_df.to_excel(writer, sheet_name="Data Dictionary", index=False)
    buf.seek(0)

    loaded_df, date_cols = load_tabular_file(buf, filename="retail_test.xlsx")
    assert len(loaded_df) == 20
    assert "Net_Sales_EUR" in loaded_df.columns
    assert "Date" in date_cols

    kpis = compute_dashboard_kpis(loaded_df)
    assert kpis["total_orders"] == 20
    assert kpis["total_sales"] is not None and kpis["total_sales"] > 0
    assert kpis["total_profit"] is not None and kpis["total_profit"] > 0

    assert forecast_sales(loaded_df, date_cols, horizons=(7, 30))["supported"] is True
    assert analyze_profit_margins(loaded_df)["supported"] is True
    assert analyze_customers(loaded_df)["supported"] is True
    assert check_inventory_alerts(loaded_df)["supported"] is True
