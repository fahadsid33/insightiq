"""Tests for Excel support, Dashboard KPIs, Multi-API manager, VPN guard, and Telegram voice+chart."""

from __future__ import annotations

import io

import pandas as pd

from bot.telegram_bot import TelegramBotCore
from src import api_manager
from src.llm_agent import InsightIQAgent
from src.logger import QueryLogger
from src.profiler import (
    compute_dashboard_kpis,
    compute_loss_contributors,
    generate_dukandaar_insights,
    load_tabular_file,
)
from src.voice import render_chart_png
from src.vpn_manager import connect_vpn_and_start_workflow


def _make_excel_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.to_excel(buf, index=False)
    buf.seek(0)
    return buf.read()


def test_excel_loading_and_dashboard_kpis(tmp_path) -> None:
    df_src = pd.DataFrame(
        {
            "Order ID": ["O1", "O2", "O3"],
            "Order Date": ["2026-01-10", "2026-02-10", "2026-02-15"],
            "Category": ["Electronics", "Furniture", "Electronics"],
            "Sales": [1000.0, 400.0, 600.0],
            "Profit": [250.0, -80.0, 130.0],
        }
    )
    xlsx_path = tmp_path / "shop.xlsx"
    xlsx_path.write_bytes(_make_excel_bytes(df_src))

    df, date_cols = load_tabular_file(xlsx_path)
    assert "Order Date" in date_cols
    assert len(df) == 3

    kpis = compute_dashboard_kpis(df, date_columns=date_cols)
    assert kpis["total_sales"] == 2000.0
    assert kpis["total_profit"] == 300.0
    assert kpis["total_loss"] == 80.0
    assert kpis["total_orders"] == 3
    assert len(kpis["trend_df"]) == 2


class _MockTelegramLLM:
    def complete(self, system_prompt: str, user_prompt: str) -> str:
        if "Verified Pandas Result:" in user_prompt:
            return "Aap ki total sales 2,000 aur profit 300 hai."
        return (
            "result = df.groupby('Category', as_index=False)[['Sales', 'Profit']].sum()\n"
            "fig = px.bar(result, x='Category', y='Sales', title='Sales by Category')"
        )


def test_telegram_excel_upload_voice_and_chart_reply(tmp_path) -> None:
    df_a = pd.DataFrame(
        {
            "Order Date": ["2026-01-05", "2026-02-05"],
            "Category": ["Electronics", "Furniture"],
            "Sales": [1500.0, 500.0],
            "Profit": [350.0, -50.0],
        }
    )
    df_b = pd.DataFrame(
        {
            "Order Date": ["2026-01-05"],
            "Category": ["Grocery"],
            "Sales": [900.0],
            "Profit": [120.0],
        }
    )

    agent = InsightIQAgent(
        llm_client=_MockTelegramLLM(),
        logger=QueryLogger(tmp_path / "queries.jsonl"),
    )
    core = TelegramBotCore(
        agent=agent,
        transcribe_fn=lambda audio, name: "Meri total sales aur profit kitna hai?",
        tts_fn=lambda text: b"fake-mp3-bytes",
        uploads_dir=tmp_path / "tg_uploads",
        default_csv=tmp_path / "missing.csv",
        activity_log_path=tmp_path / "tg_activity.jsonl",
    )

    msg_a = core.handle_file_upload("user_1", "shop_a.xlsx", _make_excel_bytes(df_a))
    msg_b = core.handle_file_upload("user_2", "shop_b.xlsx", _make_excel_bytes(df_b))
    assert "shop_a.xlsx" in msg_a
    assert "shop_b.xlsx" in msg_b
    assert core.get_dataset("user_1").dataset_name == "shop_a.xlsx"
    assert core.get_dataset("user_2").dataset_name == "shop_b.xlsx"

    bundle = core.handle_voice_bundle("user_1", b"ogg-bytes", filename="voice.ogg")
    assert "Meri total sales aur profit kitna hai?" in bundle.text
    assert "2,000" in bundle.text
    assert bundle.voice_bytes == b"fake-mp3-bytes"
    assert bundle.chart_png is not None and bundle.chart_png[:4] == b"\x89PNG"

    events = core.activity_logger.read_recent(limit=10)
    assert len(events) == 3
    assert events[0]["event_type"] == "voice_message"
    assert events[0]["has_voice_reply"] is True
    assert events[0]["has_chart"] is True


def test_api_manager_never_fakes_green_and_persists_explicitly(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    env_file = tmp_path / ".env"
    res_unconf = api_manager.test_api_connection("gemini", env_path=env_file)
    assert res_unconf.status == "unconfigured"

    api_manager.save_api_key("gemini", "AIza_test_key", env_path=env_file)
    assert api_manager.get_saved_api_key("gemini", env_path=env_file) == "AIza_test_key"

    api_manager.save_ai_routing("gemini", "groq", env_path=env_file)
    assert api_manager.get_ai_routing(env_path=env_file) == ("gemini", "groq")


def test_vpn_never_fakes_connected_without_client(tmp_path, monkeypatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("", encoding="utf-8")
    monkeypatch.setattr("src.vpn_manager._detect_active_vpn_adapter", lambda: (False, "No VPN"))
    monkeypatch.setattr("src.vpn_manager._check_telegram_reachable", lambda timeout=4.0: False)
    monkeypatch.setattr("src.vpn_manager.shutil.which", lambda name: None)

    status = connect_vpn_and_start_workflow(env_path=env_file)
    assert status.status == "failed"
    assert status.workflow_pid is None


def test_render_chart_png_from_table() -> None:
    png = render_chart_png(table_data=[{"City": "Lahore", "Sales": 500}, {"City": "Karachi", "Sales": 800}])
    assert png is not None and png[:4] == b"\x89PNG"


def test_dynamic_api_registry_crud_and_masking(tmp_path) -> None:
    reg_file = tmp_path / "api_registry.json"
    env_file = tmp_path / ".env"

    entries = api_manager.list_api_configs(registry_path=reg_file, env_path=env_file)
    assert len(entries) == 4

    created = api_manager.upsert_api_config(
        name="Shop Groq Key",
        provider="groq",
        api_key="gsk_1234567890abcd",
        registry_path=reg_file,
        env_path=env_file,
    )
    assert api_manager.mask_api_key(created.api_key) == "gsk_••••abcd"
    assert api_manager.get_saved_api_key("groq", env_path=env_file) == "gsk_1234567890abcd"

    api_manager.delete_api_config(created.id, registry_path=reg_file, env_path=env_file)
    after = api_manager.list_api_configs(registry_path=reg_file, env_path=env_file)
    assert all(e.id != created.id for e in after)


def test_dukandaar_insights_and_loss_contributors() -> None:
    df = pd.DataFrame(
        {
            "Order ID": ["O1", "O2", "O3"],
            "Order Date": pd.to_datetime(["2026-01-10", "2026-02-10", "2026-02-15"]),
            "Category": ["Electronics", "Furniture", "Electronics"],
            "Product Name": ["Laptop", "Broken Table", "Mouse"],
            "Sales": [1000.0, 400.0, 200.0],
            "Profit": [250.0, -120.0, 50.0],
        }
    )
    kpis = compute_dashboard_kpis(df, date_columns=["Order Date"])
    assert kpis["avg_order_value"] == round(1600.0 / 3, 2)
    assert kpis["monthly_sales_change_pct"] == -40.0

    losses = compute_loss_contributors(df)
    assert len(losses) == 1
    assert losses.iloc[0]["Product Name"] == "Broken Table"

    insights = generate_dukandaar_insights(df, date_columns=["Order Date"])
    assert any("40.0% kam hui" in a for a in insights["alerts"])
    assert any("Broken Table" in a for a in insights["alerts"])
