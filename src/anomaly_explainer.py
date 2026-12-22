"""Feature 3 (Batch 2): Time-Series Anomaly Explainer for InsightIQ.

Detects unusual spikes and drops in daily sales using residual Z-score and IQR,
highlights them on a Plotly chart, and automatically runs `compute_root_cause`
comparing each anomaly day against the preceding day to explain *why* it happened.
All math is computed in pandas/numpy; supports English and Roman Urdu.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.analytics import _detect_date_col, _detect_financial_cols
from src.root_cause import compute_root_cause, detect_root_cause_columns, format_human_root_cause


def explain_anomalies(
    df: pd.DataFrame,
    *,
    date_columns: list[str] | None = None,
    max_anomalies: int = 5,
    lang: str = "en",
) -> dict[str, Any]:
    """Detect time-series spikes/drops and run root-cause attribution on each anomaly."""
    if df.empty:
        return {
            "supported": False,
            "reason": "Dataset is empty." if lang == "en" else "Dataset khali hai.",
        }

    date_col = _detect_date_col(df, date_columns)
    fin = _detect_financial_cols(df)
    sales_col = fin["sales"] or fin["profit"]

    if not date_col or not sales_col:
        return {
            "supported": False,
            "reason": (
                "Anomaly Explainer requires both a Date column and a numeric Sales/Profit column."
                if lang == "en"
                else "Anomaly Explainer ke liye Date aur Sales/Profit column hona zaroori hai."
            ),
        }

    work = df.copy()
    work[date_col] = pd.to_datetime(work[date_col], errors="coerce")
    work[sales_col] = pd.to_numeric(work[sales_col], errors="coerce")
    work = work.dropna(subset=[date_col, sales_col])
    if work.empty:
        return {"supported": False, "reason": "No valid dated financial rows found."}

    daily = (
        work.groupby(work[date_col].dt.floor("D"))[sales_col]
        .sum()
        .sort_index()
    )
    if len(daily) < 7:
        return {
            "supported": False,
            "reason": (
                f"Need at least 7 distinct days for time-series anomaly detection (found {len(daily)})."
                if lang == "en"
                else f"Kam az kam 7 din ka data zaroori hai (mojooda: {len(daily)} din)."
            ),
        }

    # Residual against rolling 7-day median baseline (fallback to overall median)
    baseline = daily.rolling(window=7, min_periods=1, center=True).median()
    residuals = daily - baseline
    res_std = float(np.std(residuals.to_numpy(dtype=float))) or 1e-6
    q1, q3 = float(residuals.quantile(0.25)), float(residuals.quantile(0.75))
    iqr = max(q3 - q1, 1e-6)

    _, _, default_dims = detect_root_cause_columns(work, [date_col])
    available_dates = list(daily.index)

    detected: list[dict[str, Any]] = []
    for idx, (dt, val) in enumerate(daily.items()):
        resid = float(residuals.loc[dt])
        z_score = resid / res_std
        is_spike = z_score >= 2.2 or resid > q3 + 2.0 * iqr
        is_drop = z_score <= -2.2 or resid < q1 - 2.0 * iqr
        if not (is_spike or is_drop):
            continue

        kind = "Spike" if is_spike else "Drop"
        period_b = dt.strftime("%Y-%m-%d")
        prev_dt = available_dates[idx - 1] if idx > 0 else available_dates[min(1, len(available_dates) - 1)]
        period_a = prev_dt.strftime("%Y-%m-%d")

        drivers: list[dict[str, Any]] = []
        rc_explanation = ""
        if period_a != period_b:
            try:
                rc_report = compute_root_cause(
                    work,
                    date_col=date_col,
                    metric_col=sales_col,
                    period_a=period_a,
                    period_b=period_b,
                    dimensions=default_dims,
                    top_n=3,
                )
                rc_explanation = format_human_root_cause(rc_report, lang=lang)
                for dim_name, buckets in rc_report.get("dimensions", {}).items():
                    for item in buckets.get("top_drivers", [])[:2]:
                        drivers.append({"dimension": dim_name, **item})
            except Exception:
                rc_explanation = ""

        if not rc_explanation:
            rc_explanation = (
                f"{kind} on {period_b}: {sales_col} was {float(val):,.2f} vs baseline {float(baseline.loc[dt]):,.2f}."
                if lang == "en"
                else f"{period_b} ko {kind} aaya: {sales_col} {float(val):,.2f} rahi (ausat {float(baseline.loc[dt]):,.2f})."
            )

        detected.append(
            {
                "date": period_b,
                "previous_date": period_a,
                "type": kind,
                "actual": round(float(val), 2),
                "baseline": round(float(baseline.loc[dt]), 2),
                "z_score": round(float(z_score), 2),
                "drivers": drivers,
                "explanation": rc_explanation,
            }
        )

    # Sort by |z_score| descending and cap at max_anomalies
    detected.sort(key=lambda x: abs(x["z_score"]), reverse=True)
    top_anomalies = detected[:max_anomalies]

    # Build Plotly chart highlighting spikes & drops
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=daily.index,
            y=daily.values,
            mode="lines",
            name=f"Daily {sales_col}",
            line=dict(color="#60a5fa", width=2),
        )
    )
    spikes = [a for a in top_anomalies if a["type"] == "Spike"]
    drops = [a for a in top_anomalies if a["type"] == "Drop"]
    if spikes:
        fig.add_trace(
            go.Scatter(
                x=[pd.to_datetime(s["date"]) for s in spikes],
                y=[s["actual"] for s in spikes],
                mode="markers",
                name="Spike",
                marker=dict(color="#f59e0b", size=11, symbol="star"),
            )
        )
    if drops:
        fig.add_trace(
            go.Scatter(
                x=[pd.to_datetime(d["date"]) for d in drops],
                y=[d["actual"] for d in drops],
                mode="markers",
                name="Drop",
                marker=dict(color="#ef4444", size=11, symbol="triangle-down"),
            )
        )
    fig.update_layout(title=f"Anomaly Explainer ({sales_col})", xaxis_title="Date", yaxis_title=sales_col)

    if not top_anomalies:
        summary = (
            "No major time-series spikes or drops detected."
            if lang == "en"
            else "Time-series mein koi bara spike ya drop nahi mila."
        )
    else:
        summary = (
            f"Detected {len(top_anomalies)} significant time-series anomaly(ies) with root-cause attribution."
            if lang == "en"
            else f"{len(top_anomalies)} gair-mamooli spikes/drops mile hain aur unki wajah neeche di gayi hai."
        )

    return {
        "supported": True,
        "metric_col": sales_col,
        "date_col": date_col,
        "count": len(top_anomalies),
        "anomalies": top_anomalies,
        "figure": fig,
        "summary": summary,
    }
