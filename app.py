"""InsightIQ — AI-Powered Business Intelligence & Data Analyst Platform."""

from __future__ import annotations

import os
import time
import uuid
from pathlib import Path

import httpx
import pandas as pd
import plotly.express as px
import plotly.io as pio
import streamlit as st
from dotenv import load_dotenv

from src.analytics import (
    analyze_customers,
    analyze_profit_margins,
    check_inventory_alerts,
    forecast_sales,
    generate_business_pdf_report,
)
from src.anomaly_explainer import explain_anomalies
from src.api_manager import (
    PROVIDER_LABELS,
    delete_api_config,
    get_ai_routing,
    get_saved_api_key,
    list_api_configs,
    mask_api_key,
    save_ai_routing,
    test_api_connection,
    update_api_config_status,
    upsert_api_config,
)
from src.auto_insights import run_auto_insights
from src.data_quality import analyze_data_quality, clean_dataset
from src.executive_briefing import generate_executive_briefing
from src.kpi_cards import compute_period_kpi_cards
from src.llm_agent import (
    RECOMMENDED_GROQ_MODELS,
    InsightIQAgent,
    fetch_available_groq_models,
)
from src.logger import QueryLogger, TelegramActivityLogger
from src.pareto_abc import compute_pareto_abc
from src.profiler import (
    compute_dashboard_kpis,
    compute_loss_contributors,
    load_tabular_file,
    profile_dataframe,
)
from src.profit_leaks import find_profit_leaks
from src.recommendations import generate_recommendations
from src.root_cause import detect_root_cause_columns, list_available_periods
from src.segmentation import segment_customers
from src.stat_proof import run_statistical_proof
from src.voice import transcribe_audio
from src.vpn_manager import (
    connect_vpn_and_start_workflow,
    disconnect_vpn,
    get_vpn_config,
    get_vpn_status,
    save_vpn_config,
)
from src.whatif import simulate_what_if

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_DATASET_PATH = PROJECT_ROOT / os.getenv("INSIGHTIQ_DATASET_PATH", "data/superstore.csv")
DEFAULT_API_URL = os.getenv("INSIGHTIQ_API_URL", "http://127.0.0.1:8000")

# --- Permanent fix for StreamlitDuplicateElementId on charts -----------------
# Every plotly chart gets an automatic unique key, wherever it is drawn
# (st.plotly_chart, tabs, columns, expanders), now and in any future tab.
# Streamlit re-runs this file on every interaction, so the counter restarts
# at 0 each run and the keys stay stable.
from streamlit.delta_generator import DeltaGenerator as _DG  # noqa: E402

_PLOTLY_COUNTER = {"n": 0}
_orig_st_plotly = st.plotly_chart
_orig_dg_plotly = _DG.plotly_chart


def _next_plotly_key(kwargs: dict) -> dict:
    if kwargs.get("key") is None:
        _PLOTLY_COUNTER["n"] += 1
        kwargs["key"] = f"plotly_auto_{_PLOTLY_COUNTER['n']}"
    return kwargs


def _safe_st_plotly(fig, *args, **kwargs):
    return _orig_st_plotly(fig, *args, **_next_plotly_key(kwargs))


def _safe_dg_plotly(self, fig, *args, **kwargs):
    return _orig_dg_plotly(self, fig, *args, **_next_plotly_key(kwargs))


st.plotly_chart = _safe_st_plotly
_DG.plotly_chart = _safe_dg_plotly

SHOW_ADMIN_PAGES = os.getenv("SHOW_ADMIN_PAGES", "false").strip().lower() == "true"

NAV_PAGES = (
    [
        "📊 Dashboard",
        "🔑 API Management",
        "✈️ Telegram",
    ]
    if SHOW_ADMIN_PAGES
    else ["📊 Dashboard"]
)


def _plotly_chart(fig, **kw):
    """Render a Plotly figure using the patched unique-key plotly_chart."""
    return _safe_st_plotly(fig, **kw)

st.set_page_config(
    page_title="InsightIQ — AI Business Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

SAAS_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
}

.stApp {
    background:
        radial-gradient(ellipse 75% 50% at 8% 8%, rgba(56, 189, 248, 0.14), transparent 55%),
        radial-gradient(ellipse 65% 45% at 92% 10%, rgba(99, 102, 241, 0.16), transparent 55%),
        radial-gradient(ellipse 60% 45% at 50% 95%, rgba(16, 185, 129, 0.10), transparent 55%),
        linear-gradient(160deg, #050a18 0%, #091328 50%, #0d1b38 100%);
    color: #e2e8f0;
}

.block-container {
    padding-top: 1.3rem !important;
    padding-bottom: 2.5rem !important;
    max-width: 1360px;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(7, 13, 29, 0.92), rgba(10, 20, 44, 0.88)) !important;
    backdrop-filter: blur(22px) saturate(160%);
    -webkit-backdrop-filter: blur(22px) saturate(160%);
    border-right: 1px solid rgba(148, 163, 184, 0.14);
}

.iq-hero {
    background: linear-gradient(135deg, rgba(255, 255, 255, 0.08), rgba(255, 255, 255, 0.025));
    backdrop-filter: blur(22px) saturate(165%);
    -webkit-backdrop-filter: blur(22px) saturate(165%);
    border: 1px solid rgba(255, 255, 255, 0.14);
    border-top-color: rgba(125, 211, 252, 0.35);
    border-radius: 20px;
    padding: 1.25rem 1.6rem;
    margin-bottom: 1rem;
    box-shadow: 0 14px 36px rgba(0, 0, 0, 0.34);
}

.iq-hero h1 {
    margin: 0;
    font-size: 1.75rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    background: linear-gradient(95deg, #ffffff 0%, #7dd3fc 52%, #a5b4fc 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.iq-sub {
    color: #cbd5e1;
    font-size: 0.9rem;
    margin-top: 0.3rem;
}

.iq-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    margin-top: 0.75rem;
}

.iq-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.25rem 0.72rem;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 600;
    color: #e2e8f0;
    background: rgba(255, 255, 255, 0.07);
    border: 1px solid rgba(255, 255, 255, 0.14);
}

.iq-badge.ok {
    border-color: rgba(52, 211, 153, 0.48);
    background: rgba(16, 185, 129, 0.15);
    color: #a7f3d0;
}

.iq-badge.accent {
    border-color: rgba(56, 189, 248, 0.48);
    background: rgba(56, 189, 248, 0.14);
    color: #bae6fd;
}

.glass-card {
    background: linear-gradient(145deg, rgba(255, 255, 255, 0.065), rgba(255, 255, 255, 0.02));
    backdrop-filter: blur(18px) saturate(155%);
    -webkit-backdrop-filter: blur(18px) saturate(155%);
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-top-color: rgba(255, 255, 255, 0.22);
    border-radius: 16px;
    padding: 0.95rem 1.1rem;
    box-shadow: 0 10px 26px rgba(0, 0, 0, 0.26);
    transition: transform 0.18s ease, border-color 0.18s ease;
}

.glass-card:hover {
    transform: translateY(-2px);
    border-color: rgba(125, 211, 252, 0.32);
}

.kpi-label {
    font-size: 0.7rem;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: #94a3b8;
    margin-bottom: 0.22rem;
}

.kpi-val {
    font-size: 1.32rem;
    font-weight: 700;
    color: #f8fafc;
    line-height: 1.2;
}

.kpi-sub {
    font-size: 0.74rem;
    color: #7dd3fc;
    margin-top: 0.2rem;
}

.summary-glass {
    background: linear-gradient(135deg, rgba(56, 189, 248, 0.10), rgba(99, 102, 241, 0.08));
    backdrop-filter: blur(18px);
    border: 1px solid rgba(125, 211, 252, 0.28);
    border-radius: 16px;
    padding: 1rem 1.2rem;
    margin: 0.75rem 0;
}

.summary-title {
    font-size: 0.94rem;
    font-weight: 700;
    color: #e0f2fe;
    margin-bottom: 0.45rem;
}

.summary-line {
    font-size: 0.88rem;
    color: #e2e8f0;
    line-height: 1.55;
}

.alert-line {
    font-size: 0.88rem;
    color: #fecaca;
    line-height: 1.55;
}

.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.24rem 0.7rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
}

.status-dot {
    width: 9px;
    height: 9px;
    border-radius: 50%;
    display: inline-block;
}

.status-connected {
    background: rgba(16, 185, 129, 0.16);
    border: 1px solid rgba(52, 211, 153, 0.48);
    color: #a7f3d0;
}
.status-connected .status-dot { background: #22c55e; box-shadow: 0 0 8px #22c55e; }

.status-failed {
    background: rgba(239, 68, 68, 0.16);
    border: 1px solid rgba(248, 113, 113, 0.48);
    color: #fecaca;
}
.status-failed .status-dot { background: #ef4444; box-shadow: 0 0 8px #ef4444; }

.status-unconfigured, .status-disconnected {
    background: rgba(148, 163, 184, 0.14);
    border: 1px solid rgba(148, 163, 184, 0.35);
    color: #cbd5e1;
}
.status-unconfigured .status-dot, .status-disconnected .status-dot { background: #94a3b8; }

div[data-testid="stMetric"] {
    background: rgba(255, 255, 255, 0.055);
    backdrop-filter: blur(16px);
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 14px;
    padding: 0.8rem 1rem;
}

div[data-testid="stChatMessage"] {
    background: rgba(255, 255, 255, 0.05);
    backdrop-filter: blur(16px);
    border: 1px solid rgba(255, 255, 255, 0.10);
    border-radius: 16px;
    padding: 0.85rem 1rem;
    margin-bottom: 0.65rem;
}

div[data-testid="stFileUploaderDropzone"] {
    background: rgba(255, 255, 255, 0.04) !important;
    border: 1px dashed rgba(125, 211, 252, 0.45) !important;
    border-radius: 14px !important;
}

.stButton > button {
    background: rgba(255, 255, 255, 0.065);
    border: 1px solid rgba(255, 255, 255, 0.15);
    border-radius: 11px;
    color: #e2e8f0;
    transition: all 0.18s ease;
}

.stButton > button:hover {
    background: rgba(56, 189, 248, 0.20);
    border-color: rgba(125, 211, 252, 0.60);
    color: #ffffff;
    transform: translateY(-1px);
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: linear-gradient(145deg, rgba(255, 255, 255, 0.055), rgba(255, 255, 255, 0.02));
    backdrop-filter: blur(18px) saturate(155%);
    -webkit-backdrop-filter: blur(18px) saturate(155%);
    border: 1px solid rgba(255, 255, 255, 0.12) !important;
    border-radius: 16px !important;
    padding: 0.75rem 0.95rem !important;
}

div[data-testid="stExpander"] {
    background: rgba(255, 255, 255, 0.035);
    border: 1px solid rgba(255, 255, 255, 0.10);
    border-radius: 14px;
}

@media (max-width: 768px) {
    .iq-hero h1 { font-size: 1.4rem; }
    .kpi-val { font-size: 1.1rem; }
}
</style>
"""


@st.cache_data(ttl=300, show_spinner=False)
def _cached_groq_models(api_key: str) -> list[str]:
    return fetch_available_groq_models(api_key)


def _check_api_health(api_url: str) -> bool:
    try:
        resp = httpx.get(f"{api_url.rstrip('/')}/health", timeout=1.5)
        return resp.status_code == 200
    except Exception:
        return False


def _available_sample_files() -> dict[str, Path]:
    samples: dict[str, Path] = {}
    if DATA_DIR.exists():
        for p in sorted(DATA_DIR.iterdir()):
            if p.is_file() and p.suffix.lower() in {".csv", ".xlsx", ".xls"}:
                samples[p.name] = p
    return samples


def _render_status_pill(state: str, label: str) -> None:
    st.markdown(
        f'<span class="status-pill status-{state}"><span class="status-dot"></span>{label}</span>',
        unsafe_allow_html=True,
    )


def _init_session_state() -> None:
    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())[:8]
    if "active_page" not in st.session_state:
        st.session_state.active_page = NAV_PAGES[0]
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "session_activity" not in st.session_state:
        st.session_state.session_activity = []
    if "uploader_nonce" not in st.session_state:
        st.session_state.uploader_nonce = 0
    if "agent" not in st.session_state:
        st.session_state.agent = InsightIQAgent()
    if "vpn_pid" not in st.session_state:
        st.session_state.vpn_pid = None
    if "vpn_last_status" not in st.session_state:
        st.session_state.vpn_last_status = None
    if "df" not in st.session_state:
        st.session_state.df = None
        st.session_state.date_columns = []
        st.session_state.dataset_name = "None"


def _reset_dashboard(use_api: bool, api_url: str) -> None:
    """Clear active dataset, chat, and session activity to return to a clean welcome screen."""
    st.session_state.df = None
    st.session_state.date_columns = []
    st.session_state.dataset_name = "None"
    st.session_state._last_upload_sig = None
    st.session_state.messages = []
    st.session_state.session_activity = []
    st.session_state.uploader_nonce += 1
    st.session_state.agent.memory.clear(st.session_state.session_id)
    if use_api:
        try:
            httpx.post(
                f"{api_url.rstrip('/')}/memory/clear",
                params={"session_id": st.session_state.session_id},
                timeout=3.0,
            )
        except Exception:
            pass
    st.rerun()


def _apply_glass_plotly_theme(fig) -> object:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.03)",
        font=dict(color="#e2e8f0"),
    )
    return fig


def _sync_agent_from_env(agent: InsightIQAgent, model: str) -> None:
    primary, backup = get_ai_routing()
    agent.api_key = get_saved_api_key("groq") or os.getenv("GROQ_API_KEY", "")
    agent.gemini_api_key = get_saved_api_key("gemini") or os.getenv("GEMINI_API_KEY", "")
    agent.primary_provider = primary
    agent.backup_provider = backup
    agent.model = model


def _handle_uploaded_dataset(uploaded, use_api: bool, api_url: str) -> None:
    upload_sig = f"{uploaded.name}:{uploaded.size}"
    if st.session_state.get("_last_upload_sig") == upload_sig:
        return
    file_bytes = uploaded.getvalue()
    df_up, date_cols_up = load_tabular_file(uploaded, filename=uploaded.name)
    st.session_state.df = df_up
    st.session_state.date_columns = date_cols_up
    st.session_state.dataset_name = uploaded.name
    st.session_state._last_upload_sig = upload_sig
    st.session_state.messages = []
    st.session_state.session_activity = []
    st.session_state.agent.memory.clear(st.session_state.session_id)
    if use_api:
        try:
            httpx.post(
                f"{api_url.rstrip('/')}/upload",
                files={"file": (uploaded.name, file_bytes, "application/octet-stream")},
                timeout=10.0,
            )
        except Exception:
            pass
    st.success(f"Loaded `{uploaded.name}` ({len(df_up):,} rows)")


def _render_trust_badge(msg: dict) -> None:
    """Render the Trust Layer confidence badge and any verification warning."""
    confidence = msg.get("confidence")
    if not confidence:
        return
    colors = {"High": "🟢", "Medium": "🟡", "Low": "🔴"}
    icon = colors.get(confidence, "⚪")
    verification = msg.get("verification") or {}
    st.caption(f"{icon} Confidence: **{confidence}**")
    if verification.get("warning"):
        st.warning(verification["warning"])
    elif verification.get("status") == "verified":
        st.caption(
            f"✅ Independently verified via `{verification.get('method', 'second method')}` "
            f"(diff {verification.get('diff_pct', 0.0):.2f}%)"
        )


def _render_response_artifacts(msg: dict, simple_mode: bool) -> None:
    if msg.get("role") == "assistant" or msg.get("confidence"):
        _render_trust_badge(msg)

    if msg.get("result_type") == "table" and isinstance(msg.get("result_data"), list):
        st.dataframe(pd.DataFrame(msg["result_data"]), use_container_width=True)

    rc_report = msg.get("root_cause_report")
    if rc_report:
        c1, c2, c3 = st.columns(3)
        c1.metric(
            f"{rc_report['period_a']} ({rc_report['metric_col']})",
            f"{rc_report['total_a']:,.2f}",
        )
        c2.metric(
            f"{rc_report['period_b']} ({rc_report['metric_col']})",
            f"{rc_report['total_b']:,.2f}",
        )
        c3.metric(
            "Change",
            f"{rc_report['abs_change']:+,.2f}",
            delta=f"{rc_report['pct_change']:+.2f}%",
        )
        for dim, buckets in rc_report.get("dimensions", {}).items():
            drivers = buckets.get("top_drivers", [])
            if drivers:
                st.caption(f"Top drivers by {dim}")
                st.dataframe(pd.DataFrame(drivers), use_container_width=True)

    if msg.get("fig_json"):
        fig = _apply_glass_plotly_theme(pio.from_json(msg["fig_json"]))
        if simple_mode:
            with st.expander("📊 Visual Chart (Optional — click to open)", expanded=False):
                _plotly_chart(fig, use_container_width=True)
        else:
            _plotly_chart(fig, use_container_width=True)

    if msg.get("code"):
        with st.expander("Show Generated Code & Execution Details"):
            st.caption(
                f"Mode: `{msg.get('mode', 'codegen')}` | "
                f"Attempts: `{msg.get('attempts', 1)}` | "
                f"Latency: `{msg.get('latency_ms', 0)} ms`"
            )
            st.code(msg["code"], language="python")


def _build_dynamic_sample_questions(df: pd.DataFrame, date_cols: list[str]) -> list[str]:
    if {"Sales", "Profit", "Region", "Category"}.issubset(df.columns):
        return [
            "Kul bikri (Total Sales) aur munafa (Profit) har region ka batao",
            "Top 5 sab se zyada bikne wale products batao",
            "Pichle mahine ke muqable sales kyun change hui?",
            "Sab se zyada loss kis sub-category mein hua?",
        ]

    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    cat_cols = [c for c in df.columns if c not in num_cols and c not in date_cols]
    metric = num_cols[0] if num_cols else df.columns[0]
    dim = cat_cols[0] if cat_cols else None

    suggestions = [f"Kul {metric} aur ausat (average) kitni hai?"]
    if dim:
        suggestions.append(f"Har {dim} ka total {metric} batao")
        suggestions.append(f"Top 5 {dim} by {metric}")
    if date_cols and num_cols:
        suggestions.append(f"Pichle mahine {metric} mein kya change aaya aur kyun?")
    return suggestions[:4]


def _render_welcome_upload(use_api: bool, api_url: str) -> None:
    """Minimalist welcome screen with CSV/Excel upload only."""
    with st.container(border=True):
        st.markdown("### 👋 Welcome to InsightIQ")
        st.caption(
            "Upload your own business CSV or Excel (.xlsx / .xls) file to view live KPIs, "
            "trends, Asaan Dukandaar insights, AI Data Analyst, and Root-Cause Analysis."
        )
        uploaded = st.file_uploader(
            "Upload CSV or Excel file",
            type=["csv", "xlsx", "xls"],
            key=f"welcome_uploader_{st.session_state.uploader_nonce}",
        )
        if uploaded is not None:
            _handle_uploaded_dataset(uploaded, use_api, api_url)
            st.rerun()


def _page_dashboard(
    df: pd.DataFrame,
    date_cols: list[str],
    model: str,
    simple_mode: bool,
    use_api: bool,
    api_url: str,
) -> None:
    top_l, top_r = st.columns([2.6, 1.0])
    top_l.markdown(f"**Active Dataset:** `{st.session_state.dataset_name}` ({len(df):,} rows)")
    if top_r.button("🔄 New Dataset / Reset Dashboard", use_container_width=True):
        _reset_dashboard(use_api, api_url)

    # --- Date & Dataset Filters ---
    filtered_df = df.copy()
    with st.expander("🎛️ Dashboard Filters (Date Range & Category/Region)", expanded=False):
        f1, f2 = st.columns(2)
        if date_cols:
            dcol = "Order Date" if "Order Date" in date_cols else date_cols[0]
            valid_dates = filtered_df[dcol].dropna()
            if not valid_dates.empty:
                min_d = valid_dates.min().date()
                max_d = valid_dates.max().date()
                date_range = f1.date_input(
                    f"Date Range ({dcol})",
                    value=(min_d, max_d),
                    min_value=min_d,
                    max_value=max_d,
                )
                if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
                    start_d, end_d = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
                    filtered_df = filtered_df[
                        (filtered_df[dcol] >= start_d) & (filtered_df[dcol] <= end_d)
                    ]
        cat_candidates = [
            c
            for c in filtered_df.columns
            if c not in date_cols and not pd.api.types.is_numeric_dtype(filtered_df[c])
            and 1 < filtered_df[c].nunique(dropna=True) <= 50
        ]
        if cat_candidates:
            dim_col = f2.selectbox("Filter Column", ["(All)"] + cat_candidates)
            if dim_col != "(All)":
                opts = sorted(filtered_df[dim_col].dropna().astype(str).unique().tolist())
                chosen_vals = f2.multiselect(f"Select {dim_col}", opts)
                if chosen_vals:
                    filtered_df = filtered_df[filtered_df[dim_col].astype(str).isin(chosen_vals)]

    kpis = compute_dashboard_kpis(filtered_df, date_columns=date_cols)
    monthly_str = "N/A"
    if kpis["monthly_sales_change_pct"] is not None:
        monthly_str = f"{kpis['monthly_sales_change_pct']:+.1f}%"

    # --- 6 Business KPI Cards ---
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.markdown(
        f"""<div class="glass-card"><div class="kpi-label">Total Sales</div>
        <div class="kpi-val">{kpis['total_sales']:,.0f}</div>
        <div class="kpi-sub">{kpis['sales_col'] or 'Revenue'}</div></div>""",
        unsafe_allow_html=True,
    )
    k2.markdown(
        f"""<div class="glass-card"><div class="kpi-label">Total Profit</div>
        <div class="kpi-val" style="color:#86efac;">{kpis['total_profit']:,.0f}</div>
        <div class="kpi-sub">{kpis['profit_col'] or 'Net Profit'}</div></div>""",
        unsafe_allow_html=True,
    )
    k3.markdown(
        f"""<div class="glass-card"><div class="kpi-label">Total Loss</div>
        <div class="kpi-val" style="color:#fca5a5;">{kpis['total_loss']:,.0f}</div>
        <div class="kpi-sub">Loss-making orders</div></div>""",
        unsafe_allow_html=True,
    )
    k4.markdown(
        f"""<div class="glass-card"><div class="kpi-label">Total Orders</div>
        <div class="kpi-val">{kpis['total_orders']:,}</div>
        <div class="kpi-sub">{len(filtered_df):,} rows</div></div>""",
        unsafe_allow_html=True,
    )
    k5.markdown(
        f"""<div class="glass-card"><div class="kpi-label">Avg Order Value</div>
        <div class="kpi-val">{kpis['avg_order_value']:,.0f}</div>
        <div class="kpi-sub">Per order average</div></div>""",
        unsafe_allow_html=True,
    )
    k6.markdown(
        f"""<div class="glass-card"><div class="kpi-label">Monthly Perf.</div>
        <div class="kpi-val">{monthly_str}</div>
        <div class="kpi-sub">{kpis['latest_month'] or 'Latest month'}</div></div>""",
        unsafe_allow_html=True,
    )

    # --- Dashboard Workspace Tabs (preserving all existing functionality) ---
    (
        t_over,
        t_insights,
        t_brief,
        t_kpis,
        t_leaks,
        t_stat,
        t_pareto,
        t_forecast,
        t_whatif,
        t_quality,
        t_cust,
        t_pdf,
        t_chat,
        t_rc,
        t_explore,
    ) = st.tabs(
        [
            "📈 Overview & Trends",
            "💡 Auto Insights",
            "📌 Executive Briefing",
            "📊 KPIs",
            "💸 Profit Leaks",
            "🧪 Statistical Proof",
            "⚖️ Pareto & ABC",
            "🔮 Forecast & Margins",
            "🎛️ What-If",
            "🧹 Data Quality",
            "👥 Customers & Inventory",
            "📑 PDF Reports",
            "💬 AI Data Analyst",
            "🔍 Root-Cause Analyzer",
            "📋 Dataset Explorer",
        ]
    )

    with t_over:
        trend_df: pd.DataFrame = kpis["trend_df"]
        if not trend_df.empty:
            t_col1, t_col2 = st.columns(2)
            with t_col1:
                if kpis["sales_col"] and kpis["sales_col"] in trend_df.columns:
                    fig_sales = px.area(
                        trend_df,
                        x="Month",
                        y=kpis["sales_col"],
                        title=f"Sales Trend ({kpis['sales_col']})",
                        markers=True,
                    )
                    _apply_glass_plotly_theme(fig_sales)
                    _plotly_chart(fig_sales, use_container_width=True)
            with t_col2:
                if kpis["profit_col"] and kpis["profit_col"] in trend_df.columns:
                    fig_profit = px.line(
                        trend_df,
                        x="Month",
                        y=kpis["profit_col"],
                        title=f"Profit Trend ({kpis['profit_col']})",
                        markers=True,
                    )
                    fig_profit.update_traces(line=dict(color="#34d399", width=3))
                    _apply_glass_plotly_theme(fig_profit)
                    _plotly_chart(fig_profit, use_container_width=True)
        else:
            st.info("Upload a dataset with a date column to view monthly Sales & Profit trends.")

        # Anomaly Detection & Root-Cause Explainer section
        st.subheader("🚨 Anomaly Explainer (With Root-Cause Attribution)")
        anom_lang = "roman_ur" if simple_mode else "en"
        anom_res = None
        if use_api:
            api_anom = _try_api_request("GET", api_url, "/anomalies", params={"lang": anom_lang})
            if api_anom is not None:
                anom_res = api_anom
                if anom_res.get("supported"):
                    anom_res["figure"] = pio.from_json(anom_res["fig_json"]) if anom_res.get("fig_json") else None
        if anom_res is None:
            anom_res = explain_anomalies(filtered_df, date_columns=date_cols, lang=anom_lang)

        if anom_res.get("supported"):
            if anom_res["count"] > 0:
                st.warning(anom_res["summary"])
                if anom_res.get("figure") is not None:
                    _apply_glass_plotly_theme(anom_res["figure"])
                    _plotly_chart(anom_res["figure"], use_container_width=True)
                for item in anom_res["anomalies"]:
                    with st.expander(f"{item['type']} on {item['date']} (Actual: {item['actual']:,.2f}, z={item['z_score']:+.2f})"):
                        st.write(item["explanation"])
                        if item.get("drivers"):
                            st.dataframe(pd.DataFrame(item["drivers"]), use_container_width=True)
            else:
                st.success(anom_res["summary"])
        else:
            st.info(anom_res.get("reason", "Anomaly detection requires dated financial columns."))

        st.subheader("🕒 Recent Activity")
        if st.session_state.session_activity:
            st.dataframe(
                pd.DataFrame(reversed(st.session_state.session_activity)),
                use_container_width=True,
            )
        else:
            st.caption("No queries run on this dataset yet.")

    with t_insights:
        _page_auto_insights(filtered_df, date_cols, simple_mode, use_api, api_url)

    with t_brief:
        _page_executive_briefing(filtered_df, date_cols, simple_mode, use_api, api_url)

    with t_kpis:
        _page_kpi_cards(filtered_df, date_cols, simple_mode, use_api, api_url)

    with t_leaks:
        _page_profit_leaks(filtered_df, simple_mode, use_api, api_url)

    with t_stat:
        _page_stat_proof(filtered_df, simple_mode, use_api, api_url)

    with t_pareto:
        _page_pareto_abc(filtered_df, simple_mode, use_api, api_url)

    with t_forecast:
        _page_forecast_and_margins(filtered_df, date_cols, simple_mode, use_api, api_url)

    with t_whatif:
        _page_what_if(filtered_df, simple_mode, use_api, api_url)

    with t_quality:
        _page_data_quality(filtered_df, date_cols, simple_mode, use_api, api_url)

    with t_cust:
        _page_customers_and_inventory(filtered_df, date_cols, simple_mode, use_api, api_url)

    with t_pdf:
        _page_pdf_reports(filtered_df, date_cols, simple_mode)

    with t_chat:
        _page_ai_analyst(filtered_df, date_cols, model, simple_mode, use_api, api_url)

    with t_rc:
        _page_root_cause(filtered_df, date_cols, model, simple_mode, use_api, api_url)

    with t_explore:
        _page_explorer(filtered_df, date_cols)


def _log_feature_call(feature: str, t0: float, success: bool, error: str | None = None) -> None:
    """Log every Batch 1+ feature execution to the monitoring JSONL log."""
    try:
        QueryLogger(Path("logs/queries.jsonl")).log_feature(
            feature=feature,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            success=success,
            session_id=str(st.session_state.get("session_id", "ui")),
            error=error,
        )
    except Exception:
        pass


def _try_api_request(
    method: str,
    api_url: str,
    endpoint: str,
    *,
    params: dict | None = None,
    json_body: dict | None = None,
) -> dict | None:
    """Call a FastAPI endpoint and return parsed JSON, or None if unreachable."""
    try:
        url = f"{api_url.rstrip('/')}{endpoint}"
        if method.upper() == "POST":
            resp = httpx.post(url, params=params, json=json_body, timeout=12.0)
        else:
            resp = httpx.get(url, params=params, timeout=12.0)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        return None
    return None


def _page_auto_insights(
    df: pd.DataFrame,
    date_cols: list[str],
    simple_mode: bool,
    use_api: bool = False,
    api_url: str = DEFAULT_API_URL,
) -> None:
    lang = "roman_ur" if simple_mode else "en"
    st.subheader("💡 Automated Dataset Insights")
    if st.button("🔍 Run Auto Insights", type="primary", key="btn_run_auto_insights"):
        t0 = time.perf_counter()
        try:
            res = None
            if use_api:
                api_res = _try_api_request("GET", api_url, "/auto-insights", params={"lang": lang})
                if api_res is not None:
                    res = api_res
                    if res.get("supported"):
                        for f in res.get("findings", []):
                            f["figure"] = pio.from_json(f["fig_json"]) if f.get("fig_json") else None
                else:
                    st.caption("FastAPI unreachable — falling back to local analysis.")
            if res is None:
                res = run_auto_insights(df, date_columns=date_cols, lang=lang)
            _log_feature_call("auto_insights", t0, bool(res.get("supported")), res.get("reason"))
            st.session_state["last_auto_insights"] = res
        except Exception:
            _log_feature_call("auto_insights", t0, False, "Auto insights error")
            st.error("Could not scan dataset for Auto Insights.")

    res = st.session_state.get("last_auto_insights")
    if res and res.get("supported"):
        st.info(res["summary"])
        for item in res.get("findings", []):
            sev = item.get("severity", "neutral")
            msg = f"**{item['title']}** — {item['text']}"
            if sev == "good":
                st.success(msg)
            elif sev == "risk":
                st.warning(msg)
            else:
                st.info(msg)
            if item.get("figure") is not None:
                _apply_glass_plotly_theme(item["figure"])
                _plotly_chart(item["figure"], use_container_width=True)
    elif res:
        st.info(res.get("reason", "Auto Insights unavailable for this dataset."))


def _page_executive_briefing(
    df: pd.DataFrame,
    date_cols: list[str],
    simple_mode: bool,
    use_api: bool = False,
    api_url: str = DEFAULT_API_URL,
) -> None:
    lang = "roman_ur" if simple_mode else "en"
    st.subheader("📌 Executive Briefing (Boss-Ready Report)")
    period = st.selectbox(
        "Briefing Period",
        options=["30d", "7d", "14d", "90d", "monthly", "all"],
        index=0,
        key="brief_period",
    )
    if st.button("✨ Generate Executive Briefing", type="primary", key="btn_exec_brief"):
        t0 = time.perf_counter()
        try:
            res = None
            if use_api:
                api_res = _try_api_request(
                    "GET",
                    api_url,
                    "/executive-briefing",
                    params={"period": period, "lang": lang, "format": "json"},
                )
                if api_res is not None:
                    res = api_res
                    if res.get("supported"):
                        res["charts"] = [pio.from_json(c) for c in res.get("charts_json", [])]
                        # Fetch PDF bytes from FastAPI as well for download button
                        try:
                            pdf_r = httpx.get(
                                f"{api_url.rstrip('/')}/executive-briefing",
                                params={"period": period, "lang": lang, "format": "pdf"},
                                timeout=12.0,
                            )
                            res["pdf_bytes"] = pdf_r.content if pdf_r.status_code == 200 else b""
                        except Exception:
                            res["pdf_bytes"] = b""
                else:
                    st.caption("FastAPI unreachable — falling back to local analysis.")

            if res is None:
                res = generate_executive_briefing(
                    df,
                    dataset_name=st.session_state.get("dataset_name", "dataset.csv"),
                    date_columns=date_cols,
                    period=period,
                    lang=lang,
                )
            _log_feature_call("executive_briefing", t0, bool(res.get("supported")), res.get("reason"))
            st.session_state["last_exec_brief"] = res
        except Exception:
            _log_feature_call("executive_briefing", t0, False, "Briefing error")
            st.error("Could not generate Executive Briefing for the current dataset.")

    res = st.session_state.get("last_exec_brief")
    if res and res.get("supported"):
        c_dl1, c_dl2 = st.columns(2)
        with c_dl1:
            if res.get("pdf_bytes"):
                st.download_button(
                    "⬇️ Download Briefing (PDF)",
                    data=res["pdf_bytes"],
                    file_name="executive_briefing.pdf",
                    mime="application/pdf",
                )
        with c_dl2:
            st.download_button(
                "⬇️ Download Briefing (Markdown)",
                data=res["markdown"],
                file_name="executive_briefing.md",
                mime="text/markdown",
            )
        st.markdown("### ✅ Top 3 Wins")
        for w in res["wins"]:
            st.success(w)
        st.markdown("### ⚠️ Top 3 Risks")
        for r in res["risks"]:
            st.warning(r)
        st.markdown("### 🎯 Recommended Actions (Estimated Impact & Assumptions)")
        for act in res["actions"]:
            st.info(f"**{act['action']}**\n\n- Impact: `{act['impact_label']}`\n- Assumption: {act['assumption']}")
        for chart in res["charts"]:
            _apply_glass_plotly_theme(chart)
            _plotly_chart(chart, use_container_width=True)
    elif res:
        st.info(res.get("reason", "Executive Briefing is not available for this dataset."))


def _page_kpi_cards(
    df: pd.DataFrame,
    date_cols: list[str],
    simple_mode: bool,
    use_api: bool = False,
    api_url: str = DEFAULT_API_URL,
) -> None:
    lang = "roman_ur" if simple_mode else "en"
    st.subheader("📊 Period-over-Period KPI Cards")
    period = st.selectbox(
        "Compare Period",
        options=["30d", "7d", "14d", "90d", "monthly", "all"],
        index=0,
        key="kpi_period_sel",
    )
    t0 = time.perf_counter()
    try:
        res = None
        if use_api:
            res = _try_api_request("GET", api_url, "/kpis", params={"period": period, "lang": lang})
            if res is None:
                st.caption("FastAPI unreachable — falling back to local analysis.")
        if res is None:
            res = compute_period_kpi_cards(df, date_columns=date_cols, period=period, lang=lang)
        _log_feature_call("kpi_cards", t0, bool(res.get("supported")), res.get("reason"))
    except Exception:
        _log_feature_call("kpi_cards", t0, False, "KPI calculation error")
        st.error("Could not compute KPI cards for the selected period.")
        return

    if not res.get("supported"):
        st.info(res.get("reason", "KPIs unavailable."))
        return

    st.caption(f"Current: **{res['current_period_label']}** | Previous: **{res['previous_period_label']}**")
    cols = st.columns(len(res["cards"]))
    for idx, card in enumerate(res["cards"]):
        val = card["value"]
        val_str = f"{val:,.0f}" if card["format"] == "int" else (f"{val:.1f}%" if card["format"] == "percent" else f"{val:,.2f}")
        delta_str = None
        if card["pct_change"] is not None:
            unit = "pp" if card.get("is_percentage_points") else "%"
            delta_str = f"{card['arrow']} {card['pct_change']:+.1f}{unit}"
        cols[idx].metric(card["label"], val_str if card["available"] else "N/A", delta=delta_str)
    st.info(res["summary"])


def _page_profit_leaks(
    df: pd.DataFrame,
    simple_mode: bool,
    use_api: bool = False,
    api_url: str = DEFAULT_API_URL,
) -> None:
    lang = "roman_ur" if simple_mode else "en"
    st.subheader("💸 Profit Leak Finder")
    t0 = time.perf_counter()
    try:
        res = None
        if use_api:
            api_res = _try_api_request("GET", api_url, "/profit-leaks", params={"top_n": 10, "lang": lang})
            if api_res is not None:
                res = api_res
                if res.get("supported"):
                    res["ranked_leaks_df"] = pd.DataFrame(res.get("ranked_leaks", []))
                    res["figure"] = pio.from_json(res["fig_json"]) if res.get("fig_json") else None
            else:
                st.caption("FastAPI unreachable — falling back to local analysis.")
        if res is None:
            res = find_profit_leaks(df, top_n=10, lang=lang)
        _log_feature_call("profit_leaks", t0, bool(res.get("supported")), res.get("reason"))
    except Exception:
        _log_feature_call("profit_leaks", t0, False, "Profit leak error")
        st.error("Could not analyze profit leaks.")
        return

    if not res.get("supported"):
        st.info(res.get("reason", "Profit Leak Finder requires a Profit column."))
        return

    c1, c2 = st.columns(2)
    c1.metric("Total Money Lost", f"{res['total_money_lost']:,.2f}")
    c2.metric("Loss-Making Orders", f"{res['loss_order_count']:,}")
    st.warning(res["explanation"])
    if res.get("figure") is not None:
        _apply_glass_plotly_theme(res["figure"])
        _plotly_chart(res["figure"], use_container_width=True)
    if not res["ranked_leaks_df"].empty:
        st.dataframe(res["ranked_leaks_df"], use_container_width=True)

    recs = res.get("recommendations")
    if recs is None:
        recs = generate_recommendations(df, lang=lang).get("recommendations", [])
    if recs:
        st.markdown("### 🎯 Recommended Actions (Estimates)")
        for rec in recs:
            st.info(
                f"**{rec['title']}** — {rec['action']}\n\n"
                f"- Estimated Impact: `{rec['impact_label']}`\n"
                f"- Assumption: {rec['assumption']}"
            )


def _page_stat_proof(
    df: pd.DataFrame,
    simple_mode: bool,
    use_api: bool = False,
    api_url: str = DEFAULT_API_URL,
) -> None:
    lang = "roman_ur" if simple_mode else "en"
    st.subheader("🧪 Statistical Proof (t-test / ANOVA / Chi-square)")
    cat_cols = [c for c in df.columns if df[c].nunique(dropna=True) >= 2 and df[c].nunique(dropna=True) <= 30]
    if not cat_cols:
        st.info("Need at least one grouping column with 2–30 distinct values.")
        return
    c1, c2 = st.columns(2)
    group_col = c1.selectbox("Group Column (Compare across)", options=cat_cols, key="stat_group_col")
    target_choices = [c for c in df.columns if c != group_col]
    target_col = c2.selectbox("Target Metric / Column", options=target_choices, key="stat_target_col")

    if st.button("🔬 Run Statistical Proof", key="btn_stat_proof"):
        t0 = time.perf_counter()
        try:
            res = None
            if use_api:
                api_res = _try_api_request(
                    "POST",
                    api_url,
                    "/stat-proof",
                    json_body={"group_col": group_col, "target_col": target_col, "lang": lang},
                )
                if api_res is not None:
                    res = api_res
                    if res.get("supported"):
                        res["summary_df"] = pd.DataFrame(res.get("summary", []))
                        res["figure"] = pio.from_json(res["fig_json"]) if res.get("fig_json") else None
                else:
                    st.caption("FastAPI unreachable — falling back to local analysis.")
            if res is None:
                res = run_statistical_proof(df, group_col=group_col, target_col=target_col, lang=lang)
            _log_feature_call("stat_proof", t0, bool(res.get("supported")), res.get("reason"))
        except Exception:
            _log_feature_call("stat_proof", t0, False, "Stat proof error")
            st.error("Could not run statistical test on the selected columns.")
            return

        if not res.get("supported"):
            st.info(res.get("reason", "Statistical test not supported for these columns."))
            return

        m1, m2, m3 = st.columns(3)
        m1.metric("Test Used", res["test_name"])
        m2.metric("p-value", f"{res['p_value']:.4g}")
        m3.metric(res["effect_size_name"], f"{res['effect_size']:.3f} ({res['effect_magnitude']})")
        if res["is_significant"]:
            st.success(res["verdict"])
        else:
            st.info(res["verdict"])
        if res.get("figure") is not None:
            _apply_glass_plotly_theme(res["figure"])
            _plotly_chart(res["figure"], use_container_width=True)
        st.dataframe(res["summary_df"], use_container_width=True)


def _page_pareto_abc(
    df: pd.DataFrame,
    simple_mode: bool,
    use_api: bool = False,
    api_url: str = DEFAULT_API_URL,
) -> None:
    lang = "roman_ur" if simple_mode else "en"
    st.subheader("⚖️ Pareto (80/20) & ABC Analysis")
    entity = st.selectbox("Analyze By", options=["auto", "product", "customer"], key="pareto_entity")
    t0 = time.perf_counter()
    try:
        res = None
        if use_api:
            api_res = _try_api_request("GET", api_url, "/pareto-abc", params={"entity": entity, "lang": lang})
            if api_res is not None:
                res = api_res
                if res.get("supported"):
                    res["pareto_df"] = pd.DataFrame(res.get("pareto_top", []))
                    res["figure"] = pio.from_json(res["fig_json"]) if res.get("fig_json") else None
            else:
                st.caption("FastAPI unreachable — falling back to local analysis.")
        if res is None:
            res = compute_pareto_abc(df, entity=entity, lang=lang)
        _log_feature_call("pareto_abc", t0, bool(res.get("supported")), res.get("reason"))
    except Exception:
        _log_feature_call("pareto_abc", t0, False, "Pareto error")
        st.error("Could not compute Pareto & ABC analysis.")
        return

    if not res.get("supported"):
        st.info(res.get("reason", "Pareto analysis unavailable."))
        return

    c1, c2, c3 = st.columns(3)
    c1.metric("Class A Items", f"{res['class_counts']['A']} ({res['a_items_pct']}%)")
    c2.metric("Class A Revenue Share", f"{res['a_revenue_pct']}%")
    c3.metric("Class B / C Items", f"{res['class_counts']['B']} / {res['class_counts']['C']}")
    st.info(res["explanation"])
    if res.get("figure") is not None:
        _apply_glass_plotly_theme(res["figure"])
        _plotly_chart(res["figure"], use_container_width=True, key="pareto_abc_chart")
    st.dataframe(res["pareto_df"], use_container_width=True)


def _page_forecast_and_margins(
    df: pd.DataFrame,
    date_cols: list[str],
    simple_mode: bool,
    use_api: bool = False,
    api_url: str = DEFAULT_API_URL,
) -> None:
    lang = "roman_ur" if simple_mode else "en"
    st.subheader("🔮 AI Sales Forecasting (7, 30 & 90 Days)")
    fc = None
    if use_api:
        api_fc = _try_api_request("GET", api_url, "/forecast", params={"lang": lang})
        if api_fc is not None:
            fc = api_fc
            if fc.get("supported"):
                fc["horizons"] = {int(k): v for k, v in fc["horizons"].items()}
                fc["figure"] = pio.from_json(fc["fig_json"]) if fc.get("fig_json") else None
        else:
            st.caption("FastAPI unreachable — falling back to local forecast.")
    if fc is None:
        fc = forecast_sales(df, date_columns=date_cols, horizons=(7, 30, 90), lang=lang)
    if fc.get("supported"):
        h7, h30, h90 = fc["horizons"][7], fc["horizons"][30], fc["horizons"][90]
        c1, c2, c3 = st.columns(3)
        c1.metric("Next 7 Days Forecast (Est.)", f"{h7['total']:,.0f}", f"{h7['vs_recent_pct']:+.1f}% vs 30d avg")
        c2.metric("Next 30 Days Forecast (Est.)", f"{h30['total']:,.0f}", f"{h30['vs_recent_pct']:+.1f}% vs 30d avg")
        c3.metric("Next 90 Days Forecast (Est.)", f"{h90['total']:,.0f}", f"{h90['vs_recent_pct']:+.1f}% vs 30d avg")
        if fc.get("holdout"):
            ho = fc["holdout"]
            st.caption(
                f"Model: **{fc.get('model_used', 'Holt-Winters')}** | "
                f"Hold-out ({ho['holdout_days']}d) MAE: **{ho['mae']:,.2f}** | MAPE: **{ho['mape']:.1f}%**"
            )
        st.info(fc["explanation"])
        if fc.get("assumptions"):
            with st.expander("Assumptions & Estimate Notes"):
                for a in fc["assumptions"]:
                    st.write(f"- {a}")
        _apply_glass_plotly_theme(fc["figure"])
        _plotly_chart(fc["figure"], use_container_width=True)
    else:
        st.info(fc.get("reason", "Forecasting is not supported for this dataset."))

    st.divider()
    st.subheader("💹 Profit Margin Analyzer")
    pm = analyze_profit_margins(df, lang=lang)
    if pm.get("supported"):
        st.metric("Overall Profit Margin", f"{pm['overall_margin_pct']:.1f}%")
        st.info(pm["explanation"])
        for label, fig in pm["figures"].items():
            _apply_glass_plotly_theme(fig)
            _plotly_chart(fig, use_container_width=True)
            with st.expander(f"View {label}-wise Profit Margin Table"):
                st.dataframe(pm["breakdowns"][label], use_container_width=True)
    else:
        st.info(pm.get("reason", "Profit Margin Analyzer requires Sales and Profit/Cost columns."))


def _page_what_if(
    df: pd.DataFrame,
    simple_mode: bool,
    use_api: bool = False,
    api_url: str = DEFAULT_API_URL,
) -> None:
    lang = "roman_ur" if simple_mode else "en"
    st.subheader("🎛️ What-If Simulator (Estimates)")
    c1, c2, c3 = st.columns(3)
    disc_pct = c1.slider("Discount Change (%)", -50, 50, 0, step=5, key="wi_disc")
    price_pct = c2.slider("Price Change (%)", -50, 50, 0, step=5, key="wi_price")
    vol_pct = c3.slider("Volume Change (%)", -50, 50, 0, step=5, key="wi_vol")

    t0 = time.perf_counter()
    try:
        res = None
        if use_api:
            api_res = _try_api_request(
                "POST",
                api_url,
                "/what-if",
                json_body={
                    "discount_change_pct": float(disc_pct),
                    "price_change_pct": float(price_pct),
                    "volume_change_pct": float(vol_pct),
                    "lang": lang,
                },
            )
            if api_res is not None:
                res = api_res
                if res.get("supported"):
                    res["figure"] = pio.from_json(res["fig_json"]) if res.get("fig_json") else None
            else:
                st.caption("FastAPI unreachable — falling back to local What-If engine.")
        if res is None:
            res = simulate_what_if(
                df,
                discount_delta_pct=float(disc_pct),
                price_delta_pct=float(price_pct),
                volume_delta_pct=float(vol_pct),
                lang=lang,
            )
        _log_feature_call("what_if", t0, bool(res.get("supported")), res.get("reason"))
    except Exception:
        _log_feature_call("what_if", t0, False, "What-If error")
        st.error("Could not run What-If simulation for this dataset.")
        return

    if not res.get("supported"):
        st.info(res.get("reason", "What-If Simulator is not supported for this dataset."))
        return

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Baseline Revenue", f"{res['baseline']['revenue']:,.2f}")
    m2.metric(
        "Simulated Revenue (Est.)",
        f"{res['simulated']['revenue']:,.2f}",
        f"{res['delta']['revenue']:+,.2f} ({res['delta']['revenue_pct']:+.1f}%)",
    )
    m3.metric("Baseline Profit", f"{res['baseline']['profit']:,.2f}")
    m4.metric(
        "Simulated Profit (Est.)",
        f"{res['simulated']['profit']:,.2f}",
        f"{res['delta']['profit']:+,.2f} ({res['delta']['profit_pct']:+.1f}%)",
    )
    if res.get("weak_warning"):
        st.warning(res["weak_warning"])
    st.caption(f"Model R²: {res.get('r2', {})}")
    if res.get("figure") is not None:
        _apply_glass_plotly_theme(res["figure"])
        _plotly_chart(res["figure"], use_container_width=True)
    if res.get("assumptions"):
        with st.expander("Assumptions & Estimate Notes", expanded=True):
            for a in res["assumptions"]:
                st.write(f"- {a}")


def _page_data_quality(
    df: pd.DataFrame,
    date_cols: list[str],
    simple_mode: bool,
    use_api: bool = False,
    api_url: str = DEFAULT_API_URL,
) -> None:
    lang = "roman_ur" if simple_mode else "en"
    st.subheader("🧹 Data Quality Report & Safe Cleaning")
    t0 = time.perf_counter()
    try:
        res = None
        if use_api:
            res = _try_api_request("GET", api_url, "/data-quality", params={"lang": lang})
            if res is None:
                st.caption("FastAPI unreachable — falling back to local Data Quality check.")
        if res is None:
            res = analyze_data_quality(df, date_columns=date_cols, lang=lang)
        _log_feature_call("data_quality", t0, bool(res.get("supported")), res.get("reason"))
    except Exception:
        _log_feature_call("data_quality", t0, False, "Data quality error")
        st.error("Could not generate Data Quality report.")
        return

    if not res.get("supported"):
        st.info(res.get("reason", "Data Quality report unavailable."))
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Quality Score", f"{res['score']:.1f} / 100")
    c2.metric("Duplicate Rows", f"{res['duplicate_rows']:,}")
    c3.metric("Missing Cells", f"{res['total_missing_cells']:,}")
    c4.metric("Outlier Columns (Reported Only)", f"{len(res['outliers'])}")
    st.info(res["summary"])

    if res["missing_values"]:
        st.markdown("**Missing Values by Column**")
        st.dataframe(pd.DataFrame(res["missing_values"]), use_container_width=True)
    if res["outliers"]:
        st.markdown("**IQR Outliers (Reported Only — Never Deleted)**")
        st.dataframe(pd.DataFrame(res["outliers"]), use_container_width=True)
    if res["wrong_types"]:
        st.markdown("**Suspected Wrong Data Types**")
        st.dataframe(pd.DataFrame(res["wrong_types"]), use_container_width=True)
    if res["inconsistent_categories"]:
        st.markdown("**Inconsistent Categories (Case / Whitespace)**")
        st.dataframe(pd.DataFrame(res["inconsistent_categories"]), use_container_width=True)

    st.markdown("**Suggested Fixes**")
    for fix in res["suggested_fixes"]:
        st.write(f"- {fix}")

    if st.button("✨ Clean Data (Safe Fixes)", type="primary", key="btn_clean_data"):
        clean_res = clean_dataset(df, date_columns=date_cols, lang=lang)
        if clean_res.get("supported"):
            st.session_state["last_clean_result"] = clean_res
            if use_api:
                _try_api_request("POST", api_url, "/data-quality/clean", params={"lang": lang})

    clean_res = st.session_state.get("last_clean_result")
    if clean_res and clean_res.get("supported"):
        st.success(clean_res["summary"])
        b_col, a_col = st.columns(2)
        b_col.json(clean_res["before"])
        a_col.json(clean_res["after"])
        cleaned_df = clean_res["cleaned_df"]
        st.download_button(
            "⬇️ Download Cleaned CSV",
            data=cleaned_df.to_csv(index=False).encode("utf-8"),
            file_name="cleaned_dataset.csv",
            mime="text/csv",
        )


def _page_customers_and_inventory(
    df: pd.DataFrame,
    date_cols: list[str] | None = None,
    simple_mode: bool = False,
    use_api: bool = False,
    api_url: str = DEFAULT_API_URL,
) -> None:
    lang = "roman_ur" if simple_mode else "en"
    st.subheader("🎯 RFM + K-Means Customer Segmentation")
    seg_res = None
    if use_api:
        api_seg = _try_api_request("GET", api_url, "/segments", params={"lang": lang})
        if api_seg is not None:
            seg_res = api_seg
            if seg_res.get("supported"):
                seg_res["segments_df"] = pd.DataFrame(seg_res.get("segments", []))
                seg_res["win_back_df"] = pd.DataFrame(seg_res.get("win_back", []))
                seg_res["figure"] = pio.from_json(seg_res["fig_json"]) if seg_res.get("fig_json") else None
        else:
            st.caption("FastAPI unreachable — falling back to local segmentation.")
    if seg_res is None:
        seg_res = segment_customers(df, date_columns=date_cols, lang=lang)

    if seg_res.get("supported"):
        s1, s2, s3 = st.columns(3)
        s1.metric("Customers Clustered", f"{seg_res['total_customers']:,}")
        s2.metric("Optimal Clusters (k)", f"{seg_res['best_k']}")
        s3.metric("Silhouette Score", f"{seg_res['silhouette_score']:.2f}")
        st.info(seg_res["explanation"])
        if seg_res.get("figure") is not None:
            _apply_glass_plotly_theme(seg_res["figure"])
            _plotly_chart(seg_res["figure"], use_container_width=True)
        st.markdown("**Segment Sizes & Revenue Share**")
        st.dataframe(seg_res["segments_df"], use_container_width=True)
        win_df = seg_res.get("win_back_df", pd.DataFrame())
        if not win_df.empty:
            st.markdown("**🔔 Top At-Risk Customers (Win-Back List)**")
            st.dataframe(win_df, use_container_width=True)
            st.download_button(
                "⬇️ Download Win-Back List (CSV)",
                data=win_df.to_csv(index=False).encode("utf-8"),
                file_name="win_back_customers.csv",
                mime="text/csv",
            )
    else:
        st.info(seg_res.get("reason", "RFM segmentation unavailable for this dataset."))

    st.divider()
    st.subheader("👥 Customer Intelligence")
    ci = analyze_customers(df, lang=lang)
    if ci.get("supported"):
        c1, c2, c3 = st.columns(3)
        c1.metric("Unique Customers", f"{ci['total_customers']:,}")
        c2.metric("Repeat Customers", f"{ci['repeat_customers']:,}", f"{ci['repeat_rate_pct']:.1f}% repeat rate")
        c3.metric("Avg Customer Value", f"{ci['avg_customer_value']:,.0f}")
        st.info(ci["explanation"])
        _apply_glass_plotly_theme(ci["figure"])
        _plotly_chart(ci["figure"], use_container_width=True)
        col_top, col_low = st.columns(2)
        with col_top:
            st.markdown("**🌟 High-Value Customers**")
            st.dataframe(ci["top_customers_df"], use_container_width=True)
        with col_low:
            st.markdown("**📉 Low-Performing Customers**")
            st.dataframe(ci["low_customers_df"], use_container_width=True)
        if not ci["segment_df"].empty:
            st.markdown("**Segment Breakdown**")
            st.dataframe(ci["segment_df"], use_container_width=True)
    else:
        st.info(ci.get("reason", "No customer columns found in this dataset."))

    st.divider()
    st.subheader("📦 Smart Inventory Alerts")
    low_thresh = st.slider("Low-Stock Alert Threshold (units)", min_value=1, max_value=100, value=10)
    inv = check_inventory_alerts(df, low_stock_threshold=low_thresh, lang=lang)
    if inv.get("supported"):
        st.info(inv["explanation"])
        if inv.get("figure") is not None:
            _apply_glass_plotly_theme(inv["figure"])
            _plotly_chart(inv["figure"], use_container_width=True)
        if not inv["low_stock_df"].empty:
            st.markdown("**⚠️ Low-Stock Products**")
            st.dataframe(inv["low_stock_df"], use_container_width=True)
        if not inv["high_demand_df"].empty:
            st.markdown("**🔥 High-Demand Products**")
            st.dataframe(inv["high_demand_df"], use_container_width=True)
    else:
        st.info(inv.get("reason", "No product stock/quantity columns found in this dataset."))


def _page_pdf_reports(df: pd.DataFrame, date_cols: list[str], simple_mode: bool) -> None:
    st.subheader("📑 Automatic PDF Business Reports")
    st.caption("Generate a clean Daily, Weekly, or Monthly executive report from your uploaded dataset.")
    period = st.selectbox("Select Report Period", ["daily", "weekly", "monthly"], index=2)
    lang = "roman_ur" if simple_mode else "en"

    if st.button("📄 Generate PDF Report", type="primary"):
        with st.spinner("Generating executive PDF report..."):
            pdf_bytes, out_path = generate_business_pdf_report(
                df,
                dataset_name=st.session_state.get("dataset_name", "dataset.csv"),
                period=period,
                date_columns=date_cols,
                lang=lang,
            )
            st.session_state["last_pdf_bytes"] = pdf_bytes
            st.session_state["last_pdf_name"] = out_path.name
            st.success(f"Report generated: {out_path.name}")

    if st.session_state.get("last_pdf_bytes"):
        st.download_button(
            label="⬇️ Download PDF Report",
            data=st.session_state["last_pdf_bytes"],
            file_name=st.session_state.get("last_pdf_name", "InsightIQ_Report.pdf"),
            mime="application/pdf",
        )
        # Optional Telegram delivery to connected chats
        tg_logger = TelegramActivityLogger(PROJECT_ROOT / "logs" / "telegram_activity.jsonl")
        chat_ids = tg_logger.list_chat_ids()
        token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
        if token and chat_ids:
            target_chat = st.selectbox("Send PDF via Telegram Bot to Chat ID", chat_ids)
            if st.button("✈️ Send PDF to Telegram"):
                try:
                    proxy_url = os.getenv("TELEGRAM_PROXY_URL", "").strip() or None
                    with httpx.Client(proxy=proxy_url, timeout=30.0) as client:
                        resp = client.post(
                            f"https://api.telegram.org/bot{token}/sendDocument",
                            data={"chat_id": target_chat, "caption": "📑 InsightIQ Business Report"},
                            files={
                                "document": (
                                    st.session_state.get("last_pdf_name", "InsightIQ_Report.pdf"),
                                    st.session_state["last_pdf_bytes"],
                                    "application/pdf",
                                )
                            },
                        )
                    if resp.status_code == 200 and resp.json().get("ok"):
                        st.success("PDF report sent via Telegram!")
                    else:
                        st.error(f"Telegram delivery failed: {resp.text[:200]}")
                except Exception as exc:
                    st.error(f"Could not reach Telegram: {exc}")


def _page_ai_analyst(
    df: pd.DataFrame,
    date_cols: list[str],
    model: str,
    simple_mode: bool,
    use_api: bool,
    api_url: str,
) -> None:
    st.subheader("💬 AI Data Analyst")

    with st.expander("📎 Upload CSV/Excel or Ask via Voice inside Chat", expanded=False):
        c_up, c_mic = st.columns(2)
        chat_upload = c_up.file_uploader(
            "Upload CSV or Excel",
            type=["csv", "xlsx", "xls"],
            key="chat_inline_upload",
        )
        if chat_upload is not None:
            _handle_uploaded_dataset(chat_upload, use_api, api_url)

        chat_voice = c_mic.audio_input("Record voice question for chat", key="chat_inline_voice")
        voice_transcript = None
        if chat_voice is not None and c_mic.button("🎙️ Send Voice to Chat"):
            try:
                stt_key = get_saved_api_key("stt") or get_saved_api_key("groq")
                voice_transcript = transcribe_audio(
                    audio_bytes=chat_voice.getvalue(),
                    filename="chat_voice.wav",
                    api_key=stt_key,
                )
            except Exception as exc:
                st.error(f"Voice error: {exc}")

    st.markdown("**Suggested Questions:**")
    samples = _build_dynamic_sample_questions(df, date_cols)
    pill_cols = st.columns(len(samples))
    selected_sample = None
    for idx, text in enumerate(samples):
        if pill_cols[idx].button(text, key=f"sample_{idx}", use_container_width=True):
            selected_sample = text

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                _render_response_artifacts(msg, simple_mode=simple_mode)

    prompt_input = st.chat_input(
        "Ask a question about your data (English, Urdu, or Roman Urdu)..."
    )
    user_question = voice_transcript or selected_sample or prompt_input

    if user_question:
        st.session_state.messages.append({"role": "user", "content": user_question})
        with st.chat_message("user"):
            st.markdown(user_question)

        with st.chat_message("assistant"):
            with st.spinner("Analyzing data..."):
                _sync_agent_from_env(st.session_state.agent, model)
                if use_api:
                    try:
                        r = httpx.post(
                            f"{api_url.rstrip('/')}/ask",
                            json={
                                "question": user_question,
                                "session_id": st.session_state.session_id,
                                "api_key": st.session_state.agent.api_key or None,
                                "model": model,
                                "simple_mode": simple_mode,
                            },
                            timeout=60.0,
                        )
                        r.raise_for_status()
                        payload = r.json()
                    except Exception as exc:
                        payload = {"answer": f"API error: {exc}", "success": False}
                else:
                    resp = st.session_state.agent.ask(
                        question=user_question,
                        df=df,
                        session_id=st.session_state.session_id,
                        date_columns=date_cols,
                        simple_mode=simple_mode,
                    )
                    payload = {
                        "answer": resp.answer,
                        "mode": resp.mode,
                        "success": resp.success,
                        "code": resp.code,
                        "attempts": resp.attempts,
                        "result_type": resp.result_type,
                        "result_data": resp.result_data,
                        "fig_json": resp.fig_json,
                        "root_cause_report": resp.root_cause_report,
                        "latency_ms": resp.latency_ms,
                        "error": resp.error,
                        "confidence": resp.confidence,
                        "verification": resp.verification,
                    }

            st.markdown(payload["answer"])
            _render_response_artifacts(payload, simple_mode=simple_mode)
            st.session_state.messages.append(
                {"role": "assistant", "content": payload["answer"], **payload}
            )
            st.session_state.session_activity.append(
                {
                    "question": user_question,
                    "mode": payload.get("mode", "codegen"),
                    "success": payload.get("success", True),
                    "latency_ms": payload.get("latency_ms", 0),
                }
            )


def _page_root_cause(
    df: pd.DataFrame,
    date_cols: list[str],
    model: str,
    simple_mode: bool,
    use_api: bool,
    api_url: str,
) -> None:
    st.subheader("🔍 Root-Cause Analyzer (Sales, Profit & Loss Drivers)")
    default_date_col, default_metric_col, default_dims = detect_root_cause_columns(df, date_cols)

    # Always show Biggest Contributors to Losses right at the top if Profit exists
    losing_df = compute_loss_contributors(df, top_n=8)
    if not losing_df.empty:
        with st.expander("🚨 Biggest Contributors to Losses (Product / Sub-Category)", expanded=True):
            l_c1, l_c2 = st.columns([1.1, 1.2])
            l_c1.dataframe(losing_df, use_container_width=True)
            dim_name = losing_df.columns[0]
            fig_loss = px.bar(
                losing_df,
                x="Net Loss / Profit",
                y=dim_name,
                orientation="h",
                title=f"Top Loss-Making {dim_name}",
                color_discrete_sequence=["#ef4444"],
            )
            _apply_glass_plotly_theme(fig_loss)
            l_c2.plotly_chart(fig_loss, use_container_width=True)

    if not date_cols or not default_metric_col:
        st.warning("Period comparison requires at least one date column and one numeric column.")
        return

    c1, c2 = st.columns(2)
    rc_date_col = c1.selectbox(
        "Date Column",
        date_cols,
        index=date_cols.index(default_date_col) if default_date_col in date_cols else 0,
    )
    numeric_cols = [
        c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c not in date_cols
    ]
    rc_metric_col = c2.selectbox(
        "Analyze Metric (Sales / Profit Decline)",
        numeric_cols,
        index=numeric_cols.index(default_metric_col) if default_metric_col in numeric_cols else 0,
    )

    periods = list_available_periods(df, rc_date_col, freq="M")
    if len(periods) < 2:
        st.warning("Need at least 2 monthly periods in the selected date column.")
        return

    p1, p2 = st.columns(2)
    period_a = p1.selectbox("Baseline Period (A)", periods, index=max(0, len(periods) - 2))
    period_b = p2.selectbox("Comparison Period (B)", periods, index=len(periods) - 1)

    candidate_dims = [c for c in df.columns if c not in date_cols and c != rc_metric_col]
    preferred_rc_dims = [
        d for d in ("Region", "Category", "Sub-Category", "Product Name") if d in candidate_dims
    ]
    selected_dims = st.multiselect(
        "Breakdown Dimensions (Region, Category, Product, etc.)",
        candidate_dims,
        default=preferred_rc_dims or [d for d in default_dims if d in candidate_dims],
    )

    if st.button("🔍 Analyze Root Cause", type="primary"):
        with st.spinner("Computing Region, Category & Product drivers..."):
            _sync_agent_from_env(st.session_state.agent, model)
            if use_api:
                try:
                    r = httpx.post(
                        f"{api_url.rstrip('/')}/root-cause",
                        json={
                            "date_col": rc_date_col,
                            "metric_col": rc_metric_col,
                            "period_a": period_a,
                            "period_b": period_b,
                            "dimensions": selected_dims,
                            "api_key": st.session_state.agent.api_key or None,
                            "model": model,
                            "simple_mode": simple_mode,
                        },
                        timeout=60.0,
                    )
                    r.raise_for_status()
                    rc_payload = r.json()
                except Exception as exc:
                    rc_payload = {"answer": f"API error: {exc}"}
            else:
                resp = st.session_state.agent.run_explicit_root_cause(
                    df=df,
                    date_col=rc_date_col,
                    metric_col=rc_metric_col,
                    period_a=period_a,
                    period_b=period_b,
                    dimensions=selected_dims,
                    simple_mode=simple_mode,
                )
                rc_payload = {
                    "answer": resp.answer,
                    "mode": resp.mode,
                    "code": resp.code,
                    "fig_json": resp.fig_json,
                    "root_cause_report": resp.root_cause_report,
                    "latency_ms": resp.latency_ms,
                }

        st.markdown(rc_payload["answer"])
        _render_response_artifacts(rc_payload, simple_mode=False)


def _page_explorer(df: pd.DataFrame, date_cols: list[str]) -> None:
    st.subheader(f"📋 Dataset Explorer — `{st.session_state.dataset_name}`")
    profile = profile_dataframe(df, date_columns=date_cols)

    f_col1, f_col2, f_col3 = st.columns([1.4, 1.0, 1.0])
    search_text = f_col1.text_input("🔎 Search rows (any column)", value="")
    filter_cols = ["(None)"] + profile["categorical_columns"]
    chosen_filter_col = f_col2.selectbox("Filter by Column", filter_cols, index=0)

    filtered_df = df.copy()
    if chosen_filter_col != "(None)":
        unique_vals = sorted(filtered_df[chosen_filter_col].dropna().astype(str).unique().tolist())
        selected_vals = f_col3.multiselect(f"Values ({chosen_filter_col})", unique_vals[:100])
        if selected_vals:
            filtered_df = filtered_df[
                filtered_df[chosen_filter_col].astype(str).isin(selected_vals)
            ]

    if search_text.strip():
        mask = filtered_df.astype(str).apply(
            lambda s: s.str.contains(search_text.strip(), case=False, na=False)
        ).any(axis=1)
        filtered_df = filtered_df[mask]

    dl_c1, dl_c2 = st.columns([3, 1])
    dl_c1.caption(f"Showing {len(filtered_df):,} of {len(df):,} rows")
    dl_c2.download_button(
        "⬇️ Download Processed CSV",
        data=filtered_df.to_csv(index=False).encode("utf-8"),
        file_name=f"processed_{Path(st.session_state.dataset_name).stem}.csv",
        mime="text/csv",
        use_container_width=True,
    )

    st.dataframe(filtered_df.head(200), use_container_width=True)

    exp_c1, exp_c2 = st.columns(2)
    with exp_c1:
        st.markdown("**Missing Values & Column Types**")
        schema_df = pd.DataFrame(
            [
                {
                    "Column": c["name"],
                    "Type": c["dtype"],
                    "Missing": c["missing_count"],
                    "Missing %": c["missing_pct"],
                    "Unique": c["unique_count"],
                }
                for c in profile["columns"]
            ]
        )
        st.dataframe(schema_df, use_container_width=True)

    with exp_c2:
        st.markdown("**Column Statistics**")
        st.dataframe(filtered_df.describe(include="all").T.fillna(""), use_container_width=True)


def _page_api_management() -> None:
    st.subheader("🔑 API Management")
    st.caption(
        "Add, edit, save, test, and delete API integrations directly from the dashboard. "
        "Keys are only saved when you click Save (pressing Enter never saves or submits). "
        "Green lights appear only after a real successful connection test."
    )

    # --- Add New API Section ---
    with st.expander("➕ Add a New API Configuration", expanded=False):
        n_c1, n_c2, n_c3, n_c4 = st.columns([1.3, 1.1, 1.8, 0.8])
        new_name = n_c1.text_input("API Name", placeholder="e.g. Store Groq Key", key="new_api_name")
        new_prov = n_c2.selectbox(
            "API Provider",
            list(PROVIDER_LABELS.keys()),
            format_func=lambda k: PROVIDER_LABELS[k],
            key="new_api_prov",
        )
        new_key = n_c3.text_input(
            "API Key", type="password", placeholder="Paste API key...", key="new_api_key"
        )
        n_c4.write("")
        n_c4.write("")
        if n_c4.button("💾 Save New API", use_container_width=True):
            if not new_key.strip():
                st.warning("Please enter an API key before clicking Save.")
            else:
                upsert_api_config(name=new_name, provider=new_prov, api_key=new_key)
                if new_prov == "groq":
                    _cached_groq_models.clear()
                st.success(f"Saved '{new_name or PROVIDER_LABELS[new_prov]}'.")
                st.rerun()

    # --- Existing Saved APIs ---
    entries = list_api_configs()
    for entry in entries:
        state_str = entry.status if entry.api_key else "unconfigured"
        label_map = {
            "connected": "Connected",
            "failed": "Connection Failed",
            "unconfigured": "Not Configured",
        }
        with st.container(border=True):
            h1, h2, h3 = st.columns([2.0, 1.5, 1.2])
            h1.markdown(f"**{entry.name}** · `{PROVIDER_LABELS.get(entry.provider, entry.provider)}`")
            h2.caption(f"Saved Key: `{mask_api_key(entry.api_key)}`")
            with h3:
                _render_status_pill(state_str, label_map.get(state_str, "Not Configured"))

            c_in, c_save, c_test, c_del = st.columns([2.6, 0.8, 1.1, 0.7])
            edited_key = c_in.text_input(
                f"Edit {entry.name} Key",
                value="",
                type="password",
                placeholder="Enter new key to update (leave blank to keep saved key)",
                key=f"edit_key_{entry.id}",
                label_visibility="collapsed",
            )
            if c_save.button("💾 Save", key=f"save_{entry.id}", use_container_width=True):
                if not edited_key.strip():
                    st.warning("Enter an API key first, then click Save.")
                else:
                    upsert_api_config(
                        config_id=entry.id,
                        name=entry.name,
                        provider=entry.provider,
                        api_key=edited_key,
                    )
                    if entry.provider == "groq":
                        _cached_groq_models.clear()
                    st.rerun()

            if c_test.button("🔌 Test Connection", key=f"test_{entry.id}", use_container_width=True):
                key_to_test = edited_key.strip() or entry.api_key
                with st.spinner(f"Testing {entry.name}..."):
                    res = test_api_connection(entry.provider, api_key=key_to_test)
                update_api_config_status(entry.id, res.status, res.message)
                st.rerun()

            if c_del.button("🗑️", key=f"del_{entry.id}", help="Delete API config", use_container_width=True):
                delete_api_config(entry.id)
                st.rerun()

            if entry.status_message:
                st.caption(entry.status_message)

    # --- Primary & Backup AI Routing ---
    st.markdown("**Primary & Backup AI API Selection**")
    primary_ai, backup_ai = get_ai_routing()
    r1, r2, r3 = st.columns([1.2, 1.2, 1.0])
    sel_primary = r1.selectbox("Primary AI API", ["groq", "gemini"], index=0 if primary_ai == "groq" else 1)
    sel_backup = r2.selectbox(
        "Backup AI API", ["gemini", "groq", "none"], index=["gemini", "groq", "none"].index(backup_ai)
    )
    if r3.button("💾 Save AI Routing", use_container_width=True):
        save_ai_routing(sel_primary, sel_backup)
        st.success(f"Saved: Primary={sel_primary.upper()}, Backup={sel_backup.upper()}")


def _page_telegram() -> None:
    st.subheader("✈️ Telegram Bot & Live Activity")

    tg_token = os.getenv("TELEGRAM_BOT_TOKEN", "")
    tg_configured = bool(tg_token and tg_token != "your_telegram_bot_token_here")

    top1, top2, top3 = st.columns([2.2, 1.3, 0.9])
    top1.markdown("**Telegram Connection Status** — Existing bot integration (`t.me/SmitIQbot`)")
    with top2:
        if tg_configured:
            _render_status_pill("connected", "Connected (Token Active)")
        else:
            _render_status_pill("failed", "Disconnected (Not Configured)")
    if top3.button("🔄 Refresh", use_container_width=True):
        st.rerun()

    if not tg_configured:
        if st.button("🔌 Connect Telegram"):
            st.warning(
                "TELEGRAM_BOT_TOKEN is not set in `.env`. Add it in `.env` and restart InsightIQ."
            )

    tg_logger = TelegramActivityLogger(PROJECT_ROOT / "logs" / "telegram_activity.jsonl")
    records = tg_logger.read_recent(limit=200)
    uploads_dir = PROJECT_ROOT / "data" / "telegram_uploads"
    received_files = (
        sorted(p.name for p in uploads_dir.iterdir() if p.is_file())
        if uploads_dir.exists()
        else []
    )

    voice_records = [r for r in records if r.get("event_type") == "voice_message"]
    query_records = [
        r for r in records if r.get("event_type") in {"text_message", "voice_message"}
    ]
    file_records = [r for r in records if r.get("event_type") == "file_upload"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Bot Handle", "@SmitIQbot")
    c2.metric("User Queries", len(query_records))
    c3.metric("Voice Messages", len(voice_records))
    c4.metric("Files Received", max(len(file_records), len(received_files)))

    tg_t1, tg_t2, tg_t3, tg_t4 = st.tabs(
        [
            "💬 Recent Messages & AI Replies",
            "🎤 Voice Message History",
            "📁 Files Received",
            "👤 User-wise Conversation History",
        ]
    )

    with tg_t1:
        if records:
            df_rec = pd.DataFrame(records)[
                [
                    "timestamp",
                    "user_label",
                    "chat_id",
                    "event_type",
                    "filename",
                    "question",
                    "answer",
                    "has_voice_reply",
                    "has_chart",
                ]
            ]
            st.dataframe(df_rec, use_container_width=True)
        else:
            st.info(
                "No Telegram messages logged yet. Send a CSV/Excel file, text, or voice message to `@SmitIQbot` and click Refresh."
            )

    with tg_t2:
        if voice_records:
            st.dataframe(
                pd.DataFrame(voice_records)[
                    ["timestamp", "user_label", "chat_id", "question", "answer", "has_voice_reply"]
                ],
                use_container_width=True,
            )
        else:
            st.info("No voice messages received through Telegram yet.")

    with tg_t3:
        if file_records:
            st.dataframe(
                pd.DataFrame(file_records)[
                    ["timestamp", "user_label", "chat_id", "filename", "answer"]
                ],
                use_container_width=True,
            )
        if received_files:
            st.markdown("**Saved User Files (`data/telegram_uploads/`):**")
            for fname in received_files:
                st.caption(f"• `{fname}`")
        if not file_records and not received_files:
            st.info("No CSV or Excel files received through Telegram yet.")

    with tg_t4:
        if records:
            users = sorted({f"{r.get('user_label', 'User')} ({r['chat_id']})" for r in records})
            chosen_user = st.selectbox("Select Telegram User", users)
            chosen_cid = chosen_user.rsplit("(", 1)[-1].rstrip(")")
            user_msgs = [r for r in reversed(records) if str(r.get("chat_id")) == chosen_cid]
            for item in user_msgs:
                with st.container(border=True):
                    st.caption(
                        f"🕒 {item['timestamp']} · `{item['event_type']}` · File: `{item.get('filename') or '-'}`"
                    )
                    if item.get("question"):
                        st.markdown(f"**User:** {item['question']}")
                    if item.get("answer"):
                        st.markdown(f"**InsightIQ AI:** {item['answer']}")
        else:
            st.info("No user conversation history yet.")

    with st.expander("🛡️ VPN Connection & Bot Runner (Optional)", expanded=False):
        vpn_cfg = get_vpn_config()
        live_vpn = st.session_state.vpn_last_status or get_vpn_status(st.session_state.vpn_pid)
        vpn_labels = {
            "connected": "VPN Connected (Verified)",
            "failed": "Connection Failed",
            "disconnected": "Disconnected",
        }
        _render_status_pill(live_vpn.status, vpn_labels.get(live_vpn.status, "Disconnected"))
        st.caption(live_vpn.message)

        vc1, vc2, vc3 = st.columns(3)
        vpn_profile = vc1.text_input("Windows VPN Profile", value=vpn_cfg["profile_name"])
        vpn_conn = vc2.text_input(
            "Connect Command", value=vpn_cfg["connect_cmd"], placeholder="e.g. warp-cli connect"
        )
        vpn_disc = vc3.text_input(
            "Disconnect Command", value=vpn_cfg["disconnect_cmd"], placeholder="e.g. warp-cli disconnect"
        )

        vb1, vb2, vb3, vb4 = st.columns(4)
        if vb1.button("💾 Save VPN", use_container_width=True):
            save_vpn_config(vpn_profile, vpn_conn, vpn_disc)
            st.success("VPN settings saved.")
        if vb2.button("🟢 Connect VPN & Start Bot", use_container_width=True):
            with st.spinner("Connecting VPN and verifying connection..."):
                res = connect_vpn_and_start_workflow(existing_pid=st.session_state.vpn_pid)
            st.session_state.vpn_last_status = res
            st.session_state.vpn_pid = res.workflow_pid
            st.rerun()
        if vb3.button("🔴 Disconnect VPN", use_container_width=True):
            res = disconnect_vpn(workflow_pid=st.session_state.vpn_pid)
            st.session_state.vpn_last_status = res
            st.session_state.vpn_pid = None
            st.rerun()
        if vb4.button("🔄 Refresh VPN", use_container_width=True):
            st.session_state.vpn_last_status = get_vpn_status(st.session_state.vpn_pid)
            st.rerun()


def main() -> None:
    _init_session_state()
    st.markdown(SAAS_CSS, unsafe_allow_html=True)

    saved_groq = get_saved_api_key("groq")
    primary_ai, backup_ai = get_ai_routing()
    tg_token = os.getenv("TELEGRAM_BOT_TOKEN", "")
    tg_ready = bool(tg_token and tg_token != "your_telegram_bot_token_here")

    with st.sidebar:
        st.markdown("## 📊 InsightIQ")
        st.caption("AI Business Intelligence Platform")

        selected_page = st.radio(
            "Navigation",
            NAV_PAGES,
            index=NAV_PAGES.index(st.session_state.active_page),
            label_visibility="collapsed",
        )
        if selected_page != st.session_state.active_page:
            st.session_state.active_page = selected_page

        st.divider()
        simple_mode = st.toggle(
            "🏪 Asaan Dukandaar Mode (Plain Numbers)",
            value=True,
            help="Simple Urdu/Roman Urdu & everyday numbers for shopkeepers.",
        )

        col_m1, col_m2 = st.columns([3, 1])
        if col_m2.button("↻", help="Refresh Groq models"):
            _cached_groq_models.clear()
        available_models = (
            _cached_groq_models(saved_groq) if saved_groq else list(RECOMMENDED_GROQ_MODELS)
        )
        model_choices = available_models + ["Custom model ID..."]
        selected_choice = col_m1.selectbox("Groq Model", model_choices, index=0)
        if selected_choice == "Custom model ID...":
            model = st.text_input("Custom Model ID", value="llama-3.3-70b-versatile")
        else:
            model = selected_choice

        api_url = st.text_input("FastAPI URL", value=DEFAULT_API_URL)
        api_online = _check_api_health(api_url)
        use_api = st.toggle(
            f"FastAPI Backend ({'Online' if api_online else 'Offline'})",
            value=api_online,
            disabled=not api_online,
        )

        if SHOW_ADMIN_PAGES:
            st.divider()
            st.markdown("**Telegram Integration**")
            _render_status_pill(
                "connected" if tg_ready else "unconfigured",
                "Telegram Connected" if tg_ready else "Telegram Not Configured",
            )
            st.write("")
        if st.button("🔄 New Dataset / Reset Dashboard", use_container_width=True):
            _reset_dashboard(use_api, api_url)
        if st.button("🗑️ Clear Chat & Memory", use_container_width=True):
            st.session_state.messages = []
            st.session_state.agent.memory.clear(st.session_state.session_id)
            if use_api:
                try:
                    httpx.post(
                        f"{api_url.rstrip('/')}/memory/clear",
                        params={"session_id": st.session_state.session_id},
                        timeout=3.0,
                    )
                except Exception:
                    pass
            st.rerun()

    # --- Top Hero Bar ---
    backend_label = "FastAPI Live" if use_api else "Local Engine"
    badge_cls = "ok" if api_online else ""
    mode_badge = "🏪 Asaan Dukandaar Mode" if simple_mode else "📈 Analyst Chart Mode"
    st.markdown(
        f"""
        <div class="iq-hero">
            <h1>📊 InsightIQ — AI Business Intelligence &amp; Data Analyst</h1>
            <div class="iq-sub">
                Simple enough for a shopkeeper, powerful enough for a business analyst.
            </div>
            <div class="iq-badges">
                <span class="iq-badge {badge_cls}">● {backend_label}</span>
                <span class="iq-badge accent">{mode_badge}</span>
                <span class="iq-badge">🤖 Primary: {primary_ai.upper()} (Backup: {backup_ai.upper()})</span>
                <span class="iq-badge">📁 {st.session_state.dataset_name}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.session_state.active_page not in NAV_PAGES:
        st.session_state.active_page = NAV_PAGES[0]
    page = st.session_state.active_page
    df: pd.DataFrame | None = st.session_state.df
    date_cols: list[str] = st.session_state.date_columns

    if SHOW_ADMIN_PAGES and page == "🔑 API Management":
        _page_api_management()
        return
    if SHOW_ADMIN_PAGES and page == "✈️ Telegram":
        _page_telegram()
        return

    if df is None:
        _render_welcome_upload(use_api, api_url)
        return

    _page_dashboard(df, date_cols, model, simple_mode, use_api, api_url)


if __name__ == "__main__":
    main()
