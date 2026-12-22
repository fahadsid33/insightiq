"""FastAPI backend for InsightIQ."""

from __future__ import annotations

import base64
import io
import os
import secrets
import time
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field

from src.analytics import forecast_sales
from src.anomaly_explainer import explain_anomalies
from src.auto_insights import run_auto_insights
from src.data_quality import analyze_data_quality, clean_dataset
from src.executive_briefing import generate_executive_briefing
from src.kpi_cards import compute_period_kpi_cards
from src.llm_agent import DEFAULT_GROQ_MODEL, InsightIQAgent
from src.logger import QueryLogger
from src.memory import ConversationMemory
from src.pareto_abc import compute_pareto_abc
from src.profiler import generate_quick_summary, load_csv, load_tabular_file, profile_dataframe
from src.profit_leaks import find_profit_leaks
from src.recommendations import generate_recommendations
from src.report_builder import build_report_html, build_report_markdown, build_report_pdf
from src.root_cause import detect_root_cause_columns, list_available_periods
from src.segmentation import segment_customers
from src.stat_proof import run_statistical_proof
from src.whatif import simulate_what_if

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_PATH = PROJECT_ROOT / os.getenv("INSIGHTIQ_DATASET_PATH", "data/superstore.csv")

app = FastAPI(
    title="InsightIQ API",
    description="AI-Powered Business Data Analyst Agent API (Groq + Pandas + Root-Cause Analyzer)",
    version="1.0.0",
)

_cors_origins = [
    o.strip()
    for o in os.getenv("INSIGHTIQ_CORS_ORIGINS", "*").split(",")
    if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

WEB_INDEX_PATH = PROJECT_ROOT / "web" / "index.html"


@app.middleware("http")
async def basic_auth_middleware(request: Request, call_next: Any) -> Response:
    """Protect all endpoints with HTTP Basic Auth when APP_PASSWORD is set."""
    expected_pw = os.getenv("APP_PASSWORD", "")
    if not expected_pw:
        return await call_next(request)

    auth_header = request.headers.get("Authorization", "")
    authorized = False
    if auth_header.startswith("Basic "):
        encoded = auth_header[6:].strip()
        try:
            decoded = base64.b64decode(encoded).decode("utf-8")
            _, sep, supplied_pw = decoded.partition(":")
            if sep and secrets.compare_digest(supplied_pw, expected_pw):
                authorized = True
        except Exception:
            authorized = False

    if not authorized:
        return JSONResponse(
            status_code=401,
            content={"detail": "Authentication required."},
            headers={"WWW-Authenticate": 'Basic realm="InsightIQ"'},
        )
    return await call_next(request)


@app.get("/")
def serve_web_ui() -> Response:
    """Serve the single-page web UI from web/index.html."""
    if not WEB_INDEX_PATH.exists():
        raise HTTPException(status_code=404, detail="Web UI file not found.")
    return FileResponse(WEB_INDEX_PATH, media_type="text/html")


@app.get("/style.css")
def serve_web_css() -> Response:
    """Serve web/style.css."""
    css_path = PROJECT_ROOT / "web" / "style.css"
    if not css_path.exists():
        raise HTTPException(status_code=404, detail="Stylesheet not found.")
    return FileResponse(css_path, media_type="text/css")


@app.get("/app.js")
def serve_web_js() -> Response:
    """Serve web/app.js."""
    js_path = PROJECT_ROOT / "web" / "app.js"
    if not js_path.exists():
        raise HTTPException(status_code=404, detail="Script not found.")
    return FileResponse(js_path, media_type="application/javascript")


@app.get("/config.js")
def serve_web_config() -> Response:
    """Serve web/config.js."""
    cfg_path = PROJECT_ROOT / "web" / "config.js"
    if not cfg_path.exists():
        raise HTTPException(status_code=404, detail="Config not found.")
    return FileResponse(cfg_path, media_type="application/javascript")


class AppState:
    """In-memory state holding active DataFrame, profile, memory, and logger."""

    def __init__(self) -> None:
        self.df: pd.DataFrame | None = None
        self.date_columns: list[str] = []
        self.dataset_name: str = "superstore.csv"
        self.memory = ConversationMemory(max_turns=5)
        self.logger = QueryLogger(PROJECT_ROOT / "logs" / "queries.jsonl")

    def ensure_loaded(self) -> tuple[pd.DataFrame, list[str]]:
        if self.df is None:
            if not DEFAULT_DATASET_PATH.exists():
                raise HTTPException(
                    status_code=404,
                    detail=f"Default dataset not found at {DEFAULT_DATASET_PATH}. Upload a CSV first.",
                )
            self.df, self.date_columns = load_csv(DEFAULT_DATASET_PATH)
            self.dataset_name = DEFAULT_DATASET_PATH.name
        return self.df, self.date_columns


state = AppState()


class AskRequest(BaseModel):
    """Request payload for `/ask`."""

    question: str = Field(..., min_length=1)
    session_id: str = "default"
    api_key: str | None = None
    model: str = DEFAULT_GROQ_MODEL
    force_mode: str | None = None
    simple_mode: bool = True


class RootCauseRequest(BaseModel):
    """Request payload for `/root-cause`."""

    date_col: str | None = None
    metric_col: str | None = None
    period_a: str
    period_b: str
    dimensions: list[str] | None = None
    question: str | None = None
    api_key: str | None = None
    model: str = DEFAULT_GROQ_MODEL
    simple_mode: bool = True


@app.get("/health")
def health() -> dict[str, Any]:
    """Health check endpoint."""
    dataset_loaded = state.df is not None or DEFAULT_DATASET_PATH.exists()
    return {"status": "ok", "dataset_loaded": dataset_loaded, "dataset_name": state.dataset_name}


@app.get("/profile")
def get_profile() -> dict[str, Any]:
    """Return structured profile and available root-cause periods for the active dataset."""
    df, date_cols = state.ensure_loaded()
    profile = profile_dataframe(df, date_columns=date_cols)
    quick_summary = generate_quick_summary(df, date_columns=date_cols, dataset_name=state.dataset_name)
    default_date_col, default_metric_col, default_dims = detect_root_cause_columns(df, date_cols)
    periods = list_available_periods(df, default_date_col) if default_date_col else []
    return {
        "dataset_name": state.dataset_name,
        "profile": profile,
        "quick_summary": quick_summary,
        "root_cause_defaults": {
            "date_col": default_date_col,
            "metric_col": default_metric_col,
            "dimensions": default_dims,
            "periods": periods,
        },
    }


@app.post("/upload")
async def upload_csv(file: UploadFile = File(...)) -> dict[str, Any]:
    """Upload a new CSV or Excel file to replace the active dataset."""
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    try:
        df, date_cols = load_tabular_file(io.BytesIO(content), filename=file.filename)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid CSV/Excel file: {exc}") from exc

    state.df = df
    state.date_columns = date_cols
    state.dataset_name = file.filename or "uploaded.csv"
    return get_profile()


@app.post("/load-sample")
def load_sample(filename: str = "superstore.csv") -> dict[str, Any]:
    """Load one of the built-in sample CSV datasets from `data/`."""
    data_dir = (PROJECT_ROOT / "data").resolve()
    target = (data_dir / filename).resolve()
    if not str(target).startswith(str(data_dir)) or not target.exists():
        raise HTTPException(status_code=404, detail=f"Sample dataset '{filename}' not found.")
    df, date_cols = load_csv(target)
    state.df = df
    state.date_columns = date_cols
    state.dataset_name = target.name
    return get_profile()


@app.post("/ask")
def ask_question(payload: AskRequest) -> dict[str, Any]:
    """Answer a natural-language question using InsightIQAgent."""
    df, date_cols = state.ensure_loaded()
    agent = InsightIQAgent(
        api_key=payload.api_key or os.getenv("GROQ_API_KEY", ""),
        model=payload.model or os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL),
        memory=state.memory,
        logger=state.logger,
    )
    resp = agent.ask(
        question=payload.question,
        df=df,
        session_id=payload.session_id,
        date_columns=date_cols,
        force_mode=payload.force_mode,
        simple_mode=payload.simple_mode,
    )
    return {
        "question": resp.question,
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
        "timings": resp.timings,
    }


@app.post("/root-cause")
def run_root_cause(payload: RootCauseRequest) -> dict[str, Any]:
    """Run deterministic period-over-period root-cause analysis."""
    df, date_cols = state.ensure_loaded()
    default_date_col, default_metric_col, default_dims = detect_root_cause_columns(df, date_cols)
    date_col = payload.date_col or default_date_col
    metric_col = payload.metric_col or default_metric_col
    if not date_col or not metric_col:
        raise HTTPException(
            status_code=400,
            detail="Dataset does not have both a date column and a numeric metric column.",
        )

    agent = InsightIQAgent(
        api_key=payload.api_key or os.getenv("GROQ_API_KEY", ""),
        model=payload.model or os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL),
        memory=state.memory,
        logger=state.logger,
    )
    resp = agent.run_explicit_root_cause(
        df=df,
        date_col=date_col,
        metric_col=metric_col,
        period_a=payload.period_a,
        period_b=payload.period_b,
        dimensions=payload.dimensions or default_dims,
        question=payload.question,
        simple_mode=payload.simple_mode,
    )
    return {
        "question": resp.question,
        "answer": resp.answer,
        "mode": resp.mode,
        "success": resp.success,
        "code": resp.code,
        "result_type": resp.result_type,
        "fig_json": resp.fig_json,
        "root_cause_report": resp.root_cause_report,
        "latency_ms": resp.latency_ms,
        "error": resp.error,
        "confidence": resp.confidence,
        "verification": resp.verification,
        "timings": resp.timings,
    }


@app.post("/memory/clear")
def clear_memory(session_id: str = "default") -> dict[str, str]:
    """Clear conversation memory for a session."""
    state.memory.clear(session_id)
    return {"status": "cleared", "session_id": session_id}


@app.get("/logs")
def get_logs(limit: int = 50) -> dict[str, Any]:
    """Return recent query telemetry logs."""
    return {"logs": state.logger.read_recent(limit=limit)}


# ---------------------------------------------------------------------------
# Batch 1 Endpoints: KPIs, Profit Leaks, Statistical Proof, Pareto, Briefing
# ---------------------------------------------------------------------------


class StatProofRequest(BaseModel):
    """Request payload for `/stat-proof`."""

    group_col: str
    target_col: str
    alpha: float = 0.05
    lang: str = "en"


@app.get("/kpis")
def get_kpis(period: str = "30d", lang: str = "en") -> dict[str, Any]:
    """Compute period-over-period KPI cards with up/down arrows and % change."""
    t0 = time.perf_counter()
    try:
        df, date_cols = state.ensure_loaded()
        res = compute_period_kpi_cards(df, date_columns=date_cols, period=period, lang=lang)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        state.logger.log_feature(
            feature="kpi_cards",
            latency_ms=latency_ms,
            success=bool(res.get("supported")),
            error=None if res.get("supported") else res.get("reason"),
            detail=f"period={period}, lang={lang}",
        )
        return res
    except HTTPException:
        raise
    except Exception:
        latency_ms = (time.perf_counter() - t0) * 1000.0
        state.logger.log_feature(feature="kpi_cards", latency_ms=latency_ms, success=False, error="Unexpected KPI error")
        return {"supported": False, "reason": "Could not compute KPI cards for the current dataset."}


@app.get("/profit-leaks")
def get_profit_leaks(top_n: int = 10, lang: str = "en") -> dict[str, Any]:
    """Find and rank loss-making products, regions, segments, and discount levels."""
    t0 = time.perf_counter()
    try:
        df, _ = state.ensure_loaded()
        res = find_profit_leaks(df, top_n=top_n, lang=lang)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        state.logger.log_feature(
            feature="profit_leaks",
            latency_ms=latency_ms,
            success=bool(res.get("supported")),
            error=None if res.get("supported") else res.get("reason"),
            detail=f"top_n={top_n}, lang={lang}",
        )
        if not res.get("supported"):
            return res
        recs = generate_recommendations(df, lang=lang)
        return {
            "supported": True,
            "profit_col": res["profit_col"],
            "total_money_lost": res["total_money_lost"],
            "loss_order_count": res["loss_order_count"],
            "ranked_leaks": res["ranked_leaks_df"].to_dict(orient="records"),
            "fig_json": res["figure"].to_json() if res.get("figure") is not None else None,
            "explanation": res["explanation"],
            "recommendations": recs.get("recommendations", []),
        }
    except HTTPException:
        raise
    except Exception:
        latency_ms = (time.perf_counter() - t0) * 1000.0
        state.logger.log_feature(feature="profit_leaks", latency_ms=latency_ms, success=False, error="Unexpected profit-leak error")
        return {"supported": False, "reason": "Could not analyze profit leaks for the current dataset."}


@app.post("/stat-proof")
def post_stat_proof(payload: StatProofRequest) -> dict[str, Any]:
    """Run t-test, ANOVA, or Chi-square to verify whether group differences are real."""
    t0 = time.perf_counter()
    try:
        df, _ = state.ensure_loaded()
        res = run_statistical_proof(
            df,
            group_col=payload.group_col,
            target_col=payload.target_col,
            alpha=payload.alpha,
            lang=payload.lang,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        state.logger.log_feature(
            feature="stat_proof",
            latency_ms=latency_ms,
            success=bool(res.get("supported")),
            error=None if res.get("supported") else res.get("reason"),
            detail=f"{payload.group_col} vs {payload.target_col}",
        )
        if not res.get("supported"):
            return res
        return {
            "supported": True,
            "test_name": res["test_name"],
            "statistic": res["statistic"],
            "p_value": res["p_value"],
            "is_significant": res["is_significant"],
            "effect_size_name": res["effect_size_name"],
            "effect_size": res["effect_size"],
            "effect_magnitude": res["effect_magnitude"],
            "verdict": res["verdict"],
            "summary": res["summary_df"].to_dict(orient="records"),
            "fig_json": res["figure"].to_json() if res.get("figure") is not None else None,
        }
    except HTTPException:
        raise
    except Exception:
        latency_ms = (time.perf_counter() - t0) * 1000.0
        state.logger.log_feature(feature="stat_proof", latency_ms=latency_ms, success=False, error="Unexpected stat-proof error")
        return {"supported": False, "reason": "Could not run statistical proof for the selected columns."}


@app.get("/pareto-abc")
def get_pareto_abc(entity: str = "auto", lang: str = "en") -> dict[str, Any]:
    """Run Pareto (80/20) and ABC revenue concentration analysis."""
    t0 = time.perf_counter()
    try:
        df, _ = state.ensure_loaded()
        res = compute_pareto_abc(df, entity=entity, lang=lang)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        state.logger.log_feature(
            feature="pareto_abc",
            latency_ms=latency_ms,
            success=bool(res.get("supported")),
            error=None if res.get("supported") else res.get("reason"),
            detail=f"entity={entity}, lang={lang}",
        )
        if not res.get("supported"):
            return res
        return {
            "supported": True,
            "entity": res["entity"],
            "total_items": res["total_items"],
            "total_revenue": res["total_revenue"],
            "class_counts": res["class_counts"],
            "a_items_pct": res["a_items_pct"],
            "a_revenue_pct": res["a_revenue_pct"],
            "pareto_top": res["pareto_df"].head(50).to_dict(orient="records"),
            "fig_json": res["figure"].to_json() if res.get("figure") is not None else None,
            "explanation": res["explanation"],
        }
    except HTTPException:
        raise
    except Exception:
        latency_ms = (time.perf_counter() - t0) * 1000.0
        state.logger.log_feature(feature="pareto_abc", latency_ms=latency_ms, success=False, error="Unexpected pareto error")
        return {"supported": False, "reason": "Could not compute Pareto & ABC analysis for the current dataset."}


@app.get("/executive-briefing")
def get_executive_briefing(period: str = "30d", lang: str = "en", format: str = "json") -> Any:
    """Generate a one-click Executive Briefing (JSON, Markdown, or PDF)."""
    t0 = time.perf_counter()
    try:
        df, date_cols = state.ensure_loaded()
        res = generate_executive_briefing(
            df,
            dataset_name=state.dataset_name,
            date_columns=date_cols,
            period=period,
            lang=lang,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        state.logger.log_feature(
            feature="executive_briefing",
            latency_ms=latency_ms,
            success=bool(res.get("supported")),
            error=None if res.get("supported") else res.get("reason"),
            detail=f"period={period}, format={format}, lang={lang}",
        )
        if not res.get("supported"):
            return res

        fmt = format.strip().lower()
        if fmt == "pdf":
            return Response(
                content=res["pdf_bytes"],
                media_type="application/pdf",
                headers={"Content-Disposition": "attachment; filename=executive_briefing.pdf"},
            )
        if fmt in ("md", "markdown"):
            return Response(
                content=res["markdown"],
                media_type="text/markdown; charset=utf-8",
                headers={"Content-Disposition": "attachment; filename=executive_briefing.md"},
            )
        recs = generate_recommendations(df, lang=lang)
        return {
            "supported": True,
            "dataset_name": res["dataset_name"],
            "kpis": res["kpis"],
            "wins": res["wins"],
            "risks": res["risks"],
            "actions": res["actions"],
            "recommendations": recs.get("recommendations", []),
            "markdown": res["markdown"],
            "charts_json": [c.to_json() for c in res["charts"]],
        }
    except HTTPException:
        raise
    except Exception:
        latency_ms = (time.perf_counter() - t0) * 1000.0
        state.logger.log_feature(feature="executive_briefing", latency_ms=latency_ms, success=False, error="Unexpected briefing error")
        return {"supported": False, "reason": "Could not generate Executive Briefing for the current dataset."}


@app.get("/auto-insights")
def get_auto_insights(max_findings: int = 10, lang: str = "en") -> dict[str, Any]:
    """Scan the active dataset and return 5-10 ranked business insights."""
    t0 = time.perf_counter()
    try:
        df, date_cols = state.ensure_loaded()
        res = run_auto_insights(df, date_columns=date_cols, max_findings=max_findings, lang=lang)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        state.logger.log_feature(
            feature="auto_insights",
            latency_ms=latency_ms,
            success=bool(res.get("supported")),
            error=None if res.get("supported") else res.get("reason"),
            detail=f"lang={lang}",
        )
        if not res.get("supported"):
            return res
        serialized_findings = []
        for item in res["findings"]:
            fig = item.get("figure")
            serialized_findings.append(
                {
                    "title": item["title"],
                    "text": item["text"],
                    "number": item["number"],
                    "severity": item["severity"],
                    "importance": item["importance"],
                    "fig_json": fig.to_json() if fig is not None else None,
                }
            )
        return {
            "supported": True,
            "metric_col": res["metric_col"],
            "findings_count": res["findings_count"],
            "findings": serialized_findings,
            "summary": res["summary"],
        }
    except HTTPException:
        raise
    except Exception:
        latency_ms = (time.perf_counter() - t0) * 1000.0
        state.logger.log_feature(feature="auto_insights", latency_ms=latency_ms, success=False, error="Auto insights error")
        return {"supported": False, "reason": "Could not scan dataset for Auto Insights."}


@app.get("/forecast")
def get_forecast(lang: str = "en") -> dict[str, Any]:
    """Run 7, 30, and 90-day sales forecasting on the active dataset."""
    t0 = time.perf_counter()
    try:
        df, date_cols = state.ensure_loaded()
        res = forecast_sales(df, date_columns=date_cols, horizons=(7, 30, 90), lang=lang)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        state.logger.log_feature(
            feature="forecast",
            latency_ms=latency_ms,
            success=bool(res.get("supported")),
            error=None if res.get("supported") else res.get("reason"),
            detail=f"lang={lang}",
        )
        if not res.get("supported"):
            return res
        return {
            "supported": True,
            "model_used": res.get("model_used"),
            "holdout": res.get("holdout"),
            "assumptions": res.get("assumptions", []),
            "horizons": res["horizons"],
            "explanation": res["explanation"],
            "fig_json": res["figure"].to_json() if res.get("figure") is not None else None,
        }
    except HTTPException:
        raise
    except Exception:
        latency_ms = (time.perf_counter() - t0) * 1000.0
        state.logger.log_feature(feature="forecast", latency_ms=latency_ms, success=False, error="Unexpected forecast error")
        return {"supported": False, "reason": "Could not generate sales forecast for the current dataset."}


@app.get("/anomalies")
def get_anomalies(max_anomalies: int = 5, lang: str = "en") -> dict[str, Any]:
    """Detect time-series spikes/drops and run root-cause attribution on each anomaly."""
    t0 = time.perf_counter()
    try:
        df, date_cols = state.ensure_loaded()
        res = explain_anomalies(df, date_columns=date_cols, max_anomalies=max_anomalies, lang=lang)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        state.logger.log_feature(
            feature="anomaly_explainer",
            latency_ms=latency_ms,
            success=bool(res.get("supported")),
            error=None if res.get("supported") else res.get("reason"),
            detail=f"lang={lang}",
        )
        if not res.get("supported"):
            return res
        return {
            "supported": True,
            "metric_col": res["metric_col"],
            "date_col": res["date_col"],
            "count": res["count"],
            "anomalies": res["anomalies"],
            "fig_json": res["figure"].to_json() if res.get("figure") is not None else None,
            "summary": res["summary"],
        }
    except HTTPException:
        raise
    except Exception:
        latency_ms = (time.perf_counter() - t0) * 1000.0
        state.logger.log_feature(feature="anomaly_explainer", latency_ms=latency_ms, success=False, error="Anomaly explainer error")
        return {"supported": False, "reason": "Could not run Anomaly Explainer for the current dataset."}


@app.get("/segments")
def get_segments(lang: str = "en") -> dict[str, Any]:
    """Run RFM + K-Means customer segmentation with silhouette-based k selection."""
    t0 = time.perf_counter()
    try:
        df, date_cols = state.ensure_loaded()
        res = segment_customers(df, date_columns=date_cols, lang=lang)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        state.logger.log_feature(
            feature="customer_segmentation",
            latency_ms=latency_ms,
            success=bool(res.get("supported")),
            error=None if res.get("supported") else res.get("reason"),
            detail=f"lang={lang}",
        )
        if not res.get("supported"):
            return res
        return {
            "supported": True,
            "customer_col": res["customer_col"],
            "best_k": res["best_k"],
            "silhouette_score": res["silhouette_score"],
            "total_customers": res["total_customers"],
            "segments": res["segments_df"].to_dict(orient="records"),
            "win_back": res["win_back_df"].to_dict(orient="records"),
            "fig_json": res["figure"].to_json() if res.get("figure") is not None else None,
            "explanation": res["explanation"],
        }
    except HTTPException:
        raise
    except Exception:
        latency_ms = (time.perf_counter() - t0) * 1000.0
        state.logger.log_feature(feature="customer_segmentation", latency_ms=latency_ms, success=False, error="Segmentation error")
        return {"supported": False, "reason": "Could not run customer segmentation for the current dataset."}


class WhatIfRequest(BaseModel):
    """Request payload for `/what-if` (accepts both *_change_pct and *_delta_pct)."""

    discount_change_pct: float | None = None
    price_change_pct: float | None = None
    volume_change_pct: float | None = None
    discount_delta_pct: float = 0.0
    price_delta_pct: float = 0.0
    volume_delta_pct: float = 0.0
    lang: str = "en"


def _run_what_if(
    discount_pct: float,
    price_pct: float,
    volume_pct: float,
    lang: str,
) -> dict[str, Any]:
    """Shared implementation for GET and POST `/what-if`."""
    t0 = time.perf_counter()
    try:
        df, _ = state.ensure_loaded()
        res = simulate_what_if(
            df,
            discount_delta_pct=discount_pct,
            price_delta_pct=price_pct,
            volume_delta_pct=volume_pct,
            lang=lang,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        state.logger.log_feature(
            feature="what_if",
            latency_ms=latency_ms,
            success=bool(res.get("supported")),
            error=None if res.get("supported") else res.get("reason"),
            detail=f"disc={discount_pct}, price={price_pct}, vol={volume_pct}, lang={lang}",
        )
        if not res.get("supported"):
            return res
        return {
            "supported": True,
            "is_estimate": res["is_estimate"],
            "columns": res["columns"],
            "r2": res["r2"],
            "weak_models": res["weak_models"],
            "weak_warning": res.get("weak_warning"),
            "assumptions": res["assumptions"],
            "baseline": res["baseline"],
            "simulated": res["simulated"],
            "delta": res["delta"],
            "fig_json": res["figure"].to_json() if res.get("figure") is not None else None,
        }
    except HTTPException:
        raise
    except Exception:
        latency_ms = (time.perf_counter() - t0) * 1000.0
        state.logger.log_feature(feature="what_if", latency_ms=latency_ms, success=False, error="What-If error")
        return {"supported": False, "reason": "Could not run What-If simulation for the current dataset."}


@app.get("/what-if")
def get_what_if(
    discount_change_pct: float = 0.0,
    price_change_pct: float = 0.0,
    volume_change_pct: float = 0.0,
    lang: str = "en",
) -> dict[str, Any]:
    """Run What-If Simulator via query params for web UI generic tab rendering."""
    return _run_what_if(discount_change_pct, price_change_pct, volume_change_pct, lang)


@app.post("/what-if")
def post_what_if(payload: WhatIfRequest) -> dict[str, Any]:
    """Run What-If Simulator on the active dataset."""
    disc = payload.discount_change_pct if payload.discount_change_pct is not None else payload.discount_delta_pct
    price = payload.price_change_pct if payload.price_change_pct is not None else payload.price_delta_pct
    vol = payload.volume_change_pct if payload.volume_change_pct is not None else payload.volume_delta_pct
    return _run_what_if(disc, price, vol, payload.lang)


@app.get("/data-quality")
def get_data_quality(lang: str = "en") -> dict[str, Any]:
    """Return a data quality report (duplicates, missing, IQR outliers, types, categories)."""
    t0 = time.perf_counter()
    try:
        df, date_cols = state.ensure_loaded()
        res = analyze_data_quality(df, date_columns=date_cols, lang=lang)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        state.logger.log_feature(
            feature="data_quality",
            latency_ms=latency_ms,
            success=bool(res.get("supported")),
            error=None if res.get("supported") else res.get("reason"),
            detail=f"lang={lang}",
        )
        return res
    except HTTPException:
        raise
    except Exception:
        latency_ms = (time.perf_counter() - t0) * 1000.0
        state.logger.log_feature(feature="data_quality", latency_ms=latency_ms, success=False, error="Data quality error")
        return {"supported": False, "reason": "Could not run Data Quality Report for the current dataset."}


@app.post("/data-quality/clean")
def post_data_quality_clean(lang: str = "en") -> dict[str, Any]:
    """Apply safe cleaning (trim, unify case, drop exact duplicates, parse dates) and return before/after."""
    t0 = time.perf_counter()
    try:
        df, date_cols = state.ensure_loaded()
        res = clean_dataset(df, date_columns=date_cols, lang=lang)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        state.logger.log_feature(
            feature="data_quality_clean",
            latency_ms=latency_ms,
            success=bool(res.get("supported")),
            error=None if res.get("supported") else res.get("reason"),
            detail=f"lang={lang}",
        )
        if not res.get("supported"):
            return res
        cleaned_df = res["cleaned_df"]
        state.df = cleaned_df
        return {
            "supported": True,
            "before": res["before"],
            "after": res["after"],
            "actions_taken": res["actions_taken"],
            "summary": res["summary"],
            "cleaned_rows": int(len(cleaned_df)),
        }
    except HTTPException:
        raise
    except Exception:
        latency_ms = (time.perf_counter() - t0) * 1000.0
        state.logger.log_feature(feature="data_quality_clean", latency_ms=latency_ms, success=False, error="Clean error")
        return {"supported": False, "reason": "Could not clean the active dataset."}


@app.get("/report")
def get_report(
    period: str = "30d",
    lang: str = "en",
    format: str = "pdf",
    section: str | None = None,
) -> Response:
    """Export unified report (full or single section) as A4 PDF, self-contained HTML, or Markdown."""
    t0 = time.perf_counter()
    try:
        df, date_cols = state.ensure_loaded()
        fmt = (format or "pdf").strip().lower()
        stem = Path(state.dataset_name or "dataset").stem.replace(" ", "_")
        date_str = time.strftime("%Y-%m-%d")
        sec_part = f"_{section.strip().lower()}" if section else ""

        if fmt == "html":
            html = build_report_html(
                df,
                dataset_name=state.dataset_name,
                date_columns=date_cols,
                period=period,
                lang=lang,
                section=section,
            )
            state.logger.log_feature(
                feature="report",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                success=True,
                detail=f"format=html, period={period}, lang={lang}, section={section}",
            )
            return Response(
                content=html,
                media_type="text/html; charset=utf-8",
                headers={"Content-Disposition": f'attachment; filename="{stem}{sec_part}_{date_str}.html"'},
            )

        if fmt in ("md", "markdown"):
            md = build_report_markdown(
                df,
                dataset_name=state.dataset_name,
                date_columns=date_cols,
                period=period,
                lang=lang,
                section=section,
            )
            state.logger.log_feature(
                feature="report",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                success=True,
                detail=f"format=md, period={period}, lang={lang}, section={section}",
            )
            return Response(
                content=md,
                media_type="text/markdown; charset=utf-8",
                headers={"Content-Disposition": f'attachment; filename="{stem}{sec_part}_{date_str}.md"'},
            )

        pdf_bytes = build_report_pdf(
            df,
            dataset_name=state.dataset_name,
            date_columns=date_cols,
            period=period,
            lang=lang,
            section=section,
        )
        state.logger.log_feature(
            feature="report",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            success=True,
            detail=f"format=pdf, period={period}, lang={lang}, section={section}",
        )
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="{stem}{sec_part}_{date_str}.pdf"'},
        )
    except HTTPException:
        raise
    except Exception as exc:
        state.logger.log_feature(
            feature="report",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            success=False,
            error=str(exc),
        )
        raise HTTPException(status_code=500, detail="Could not generate report.") from exc
