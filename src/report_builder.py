"""Unified A4 PDF, self-contained HTML, and Markdown report builder for InsightIQ.

Generates:
- White-background A4 PDF reports where Page 1 is the cover/executive summary + KPI table,
  and each subsequent section (KPIs, Profit Leaks, Pareto, Forecast, Segments, Anomalies,
  Recommendations) occupies ONE page containing heading, 3-5 lines of summary, key numbers,
  and its matplotlib chart on the same page.
- Self-contained HTML with inline CSS, base64 PNG charts, and a print stylesheet.
- Markdown report with identical sections and computed numbers.
- Single-section export via `section=...` for per-tab one-page PDF/HTML/MD downloads.
"""

from __future__ import annotations

import base64
import io
import re
import textwrap
from datetime import datetime
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from src.analytics import _detect_date_col, _detect_financial_cols, forecast_sales
from src.anomaly_explainer import explain_anomalies
from src.kpi_cards import compute_period_kpi_cards
from src.pareto_abc import compute_pareto_abc
from src.profit_leaks import find_profit_leaks
from src.recommendations import generate_recommendations
from src.segmentation import segment_customers

# Palette designed for crisp readability on white A4 paper
TEAL = "#0f7b8a"
MARIGOLD = "#f2b134"
INK = "#12263a"
SLATE = "#475569"
BORDER = "#cbd5e1"
LIGHT_BG = "#f8fafc"
RED = "#c94040"
GREEN = "#12805c"

_URDU_SCRIPT_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]+")


def _normalize_lang(lang: str | None) -> str:
    val = (lang or "en").strip().lower()
    if val in ("ur", "roman_ur", "roman-ur", "urdu"):
        return "roman_ur"
    return "en"


def _safe_text(text: Any, fallback_roman: str = "") -> str:
    """Ensure text has no unrenderable Urdu/Arabic script glyphs for matplotlib DejaVu."""
    s = str(text or "")
    if _URDU_SCRIPT_RE.search(s):
        cleaned = _URDU_SCRIPT_RE.sub("", s).strip()
        return cleaned if cleaned else fallback_roman
    return s


def _wrap_lines(text: str, width: int = 92, max_lines: int = 5) -> list[str]:
    lines: list[str] = []
    for para in text.splitlines():
        para = para.strip()
        if not para:
            continue
        lines.extend(textwrap.wrap(para, width=width))
    return lines[:max_lines]


def _fmt_num(val: Any, fmt: str = "float") -> str:
    try:
        num = float(val)
    except (TypeError, ValueError):
        return str(val)
    if fmt == "int":
        return f"{int(round(num)):,}"
    if fmt == "percent":
        return f"{num:.1f}%"
    return f"{num:,.2f}"


def _section_alias(section: str | None) -> str | None:
    if not section:
        return None
    s = section.strip().lower().replace("-", "_").replace(" ", "_")
    mapping = {
        "all": None,
        "full": None,
        "overview": "kpis",
        "kpi": "kpis",
        "kpis": "kpis",
        "executive_briefing": "kpis",
        "briefing": "kpis",
        "profit_leaks": "profit_leaks",
        "leaks": "profit_leaks",
        "pareto": "pareto",
        "pareto_abc": "pareto",
        "abc": "pareto",
        "forecast": "forecast",
        "segments": "segments",
        "customers": "segments",
        "anomalies": "anomalies",
        "recommendations": "recommendations",
        "actions": "recommendations",
    }
    return mapping.get(s, s)


def _chart_kpis(ax: plt.Axes, df: pd.DataFrame, date_columns: list[str] | None, kpis: dict[str, Any]) -> None:
    fin = _detect_financial_cols(df)
    sales_col = fin["sales"]
    profit_col = fin["profit"]
    date_col = _detect_date_col(df, date_columns)

    if date_col and sales_col:
        work = df[[date_col, sales_col] + ([profit_col] if profit_col else [])].copy()
        work[date_col] = pd.to_datetime(work[date_col], errors="coerce")
        work[sales_col] = pd.to_numeric(work[sales_col], errors="coerce").fillna(0.0)
        if profit_col:
            work[profit_col] = pd.to_numeric(work[profit_col], errors="coerce").fillna(0.0)
        work = work.dropna(subset=[date_col])
        if not work.empty:
            work["Period"] = work[date_col].dt.to_period("M").astype(str)
            agg = work.groupby("Period")[sales_col].sum().reset_index().sort_values("Period").tail(18)
            x = range(len(agg))
            ax.plot(x, agg[sales_col], marker="o", color=TEAL, linewidth=2.2, label=sales_col)
            ax.fill_between(x, agg[sales_col], color=TEAL, alpha=0.12)
            if profit_col:
                p_agg = work.groupby("Period")[profit_col].sum().reset_index().sort_values("Period").tail(18)
                ax.plot(x, p_agg[profit_col], marker="s", color=MARIGOLD, linewidth=1.8, label=profit_col)
            step = max(1, len(agg) // 8)
            ax.set_xticks(list(x)[::step])
            ax.set_xticklabels(agg["Period"].iloc[::step], rotation=25, ha="right", fontsize=8, color=INK)
            ax.set_title(f"{sales_col} Trend by Month", fontsize=11, fontweight="bold", color=INK, pad=8)
            ax.legend(frameon=False, fontsize=8)
            ax.grid(axis="y", alpha=0.25, color=BORDER)
            return

    cards = [c for c in kpis.get("cards", []) if c.get("available") and c.get("format") != "percent"]
    if cards:
        labels = [c["label"] for c in cards[:5]]
        vals = [float(c["value"]) for c in cards[:5]]
        bars = ax.bar(labels, vals, color=[TEAL, GREEN, MARIGOLD, INK, SLATE][: len(labels)])
        ax.bar_label(bars, fmt="%.0f", fontsize=8, color=INK, padding=3)
        ax.set_title("Key Metrics Overview", fontsize=11, fontweight="bold", color=INK, pad=8)
        ax.grid(axis="y", alpha=0.25, color=BORDER)
    else:
        ax.text(0.5, 0.5, "No numeric KPI chart data available", ha="center", va="center", color=SLATE)
        ax.axis("off")


def _chart_profit_leaks(ax: plt.Axes, leaks_res: dict[str, Any]) -> None:
    ranked = leaks_res.get("ranked_leaks_df", pd.DataFrame())
    if ranked.empty:
        ax.text(0.5, 0.5, "No profit leaks detected", ha="center", va="center", color=SLATE)
        ax.axis("off")
        return
    top = ranked.head(8).iloc[::-1]
    labels = [f"{str(r['Name'])[:24]} ({r['Dimension'][:4]})" for _, r in top.iterrows()]
    vals = [float(r["Leak_Amount"]) for _, r in top.iterrows()]
    bars = ax.barh(labels, vals, color=RED, alpha=0.88)
    ax.bar_label(bars, fmt="%.0f", fontsize=8, color=INK, padding=3)
    ax.set_title("Top Profit Leaks (Loss Amount)", fontsize=11, fontweight="bold", color=INK, pad=8)
    ax.set_xlabel("Loss Amount", fontsize=9, color=SLATE)
    ax.tick_params(axis="y", labelsize=8, colors=INK)
    ax.grid(axis="x", alpha=0.25, color=BORDER)


def _chart_pareto(ax: plt.Axes, pareto_res: dict[str, Any]) -> None:
    abc_df = pareto_res.get("abc_df", pd.DataFrame())
    if abc_df.empty:
        ax.text(0.5, 0.5, "No Pareto data available", ha="center", va="center", color=SLATE)
        ax.axis("off")
        return
    top = abc_df.head(12)
    name_col = top.columns[0]
    labels = [str(v)[:14] for v in top[name_col]]
    colors = [TEAL if c == "A" else (MARIGOLD if c == "B" else SLATE) for c in top["ABC_Class"]]
    x = range(len(top))
    ax.bar(x, top["Revenue"], color=colors)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=7.5, color=INK)
    ax.set_ylabel("Revenue", fontsize=9, color=TEAL)
    ax2 = ax.twinx()
    ax2.plot(x, top["Cumulative_Pct"], color=INK, marker="o", markersize=4, linewidth=1.8, label="Cumulative %")
    ax2.axhline(80, color=RED, linestyle="--", linewidth=1, alpha=0.7)
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Cumulative %", fontsize=9, color=INK)
    ax.set_title(f"Pareto & ABC ({pareto_res.get('entity', 'Product')})", fontsize=11, fontweight="bold", color=INK, pad=8)
    ax.grid(axis="y", alpha=0.2, color=BORDER)


def _chart_forecast(ax: plt.Axes, fc_res: dict[str, Any]) -> None:
    hist_df = fc_res.get("history_df", pd.DataFrame())
    fc_df = fc_res.get("forecast_df", pd.DataFrame())
    if hist_df.empty or fc_df.empty:
        ax.text(0.5, 0.5, "Insufficient history for forecast chart", ha="center", va="center", color=SLATE)
        ax.axis("off")
        return
    h_tail = hist_df.tail(45)
    ax.plot(pd.to_datetime(h_tail["Date"]), h_tail["Sales"], color=INK, linewidth=1.8, label="Historical")
    fc_dates = pd.to_datetime(fc_df["Date"])
    ax.plot(fc_dates, fc_df["Predicted_Sales"], color=TEAL, linewidth=2.2, linestyle="--", label="Forecast")
    ax.fill_between(fc_dates, fc_df["Lower_Bound"], fc_df["Upper_Bound"], color=TEAL, alpha=0.16, label="80% Band")
    ax.set_title(f"Sales Forecast ({fc_res.get('model_used', 'Model')})", fontsize=11, fontweight="bold", color=INK, pad=8)
    ax.legend(frameon=False, fontsize=8)
    ax.tick_params(axis="x", rotation=25, labelsize=8, colors=INK)
    ax.grid(alpha=0.25, color=BORDER)


def _chart_segments(ax: plt.Axes, seg_res: dict[str, Any]) -> None:
    seg_df = seg_res.get("segments_df", pd.DataFrame())
    if seg_df.empty:
        ax.text(0.5, 0.5, "No customer segments available", ha="center", va="center", color=SLATE)
        ax.axis("off")
        return
    top = seg_df.sort_values("Revenue", ascending=True)
    bars = ax.barh(top["Segment"].astype(str), top["Revenue"], color=TEAL)
    ax.bar_label(bars, fmt="%.0f", fontsize=8, color=INK, padding=3)
    ax.set_title("Customer Segments by Revenue", fontsize=11, fontweight="bold", color=INK, pad=8)
    ax.set_xlabel("Revenue", fontsize=9, color=SLATE)
    ax.tick_params(axis="y", labelsize=8.5, colors=INK)
    ax.grid(axis="x", alpha=0.25, color=BORDER)


def _chart_anomalies(ax: plt.Axes, df: pd.DataFrame, date_columns: list[str] | None, anom_res: dict[str, Any]) -> None:
    date_col = anom_res.get("date_col") or _detect_date_col(df, date_columns)
    metric_col = anom_res.get("metric_col") or _detect_financial_cols(df)["sales"]
    if not date_col or not metric_col:
        ax.text(0.5, 0.5, "No time-series data for anomaly chart", ha="center", va="center", color=SLATE)
        ax.axis("off")
        return
    work = df[[date_col, metric_col]].copy()
    work[date_col] = pd.to_datetime(work[date_col], errors="coerce")
    work[metric_col] = pd.to_numeric(work[metric_col], errors="coerce").fillna(0.0)
    work = work.dropna(subset=[date_col])
    daily = work.groupby(work[date_col].dt.floor("D"))[metric_col].sum().sort_index().tail(90)
    ax.plot(daily.index, daily.values, color=TEAL, linewidth=1.6, label=metric_col)
    anoms = anom_res.get("anomalies", [])
    if anoms:
        a_dates = pd.to_datetime([a["date"] for a in anoms if a.get("date")], errors="coerce")
        a_vals = [float(a.get("actual", 0.0)) for a in anoms if a.get("date")]
        if len(a_dates) == len(a_vals) and len(a_dates) > 0:
            ax.scatter(a_dates, a_vals, color=RED, s=55, zorder=5, label="Anomalies")
    ax.set_title(f"Anomalies in {metric_col}", fontsize=11, fontweight="bold", color=INK, pad=8)
    ax.legend(frameon=False, fontsize=8)
    ax.tick_params(axis="x", rotation=25, labelsize=8, colors=INK)
    ax.grid(alpha=0.25, color=BORDER)


def _chart_recommendations(ax: plt.Axes, recs_res: dict[str, Any]) -> None:
    recs = recs_res.get("recommendations", [])
    if not recs:
        ax.text(0.5, 0.5, "No recommendations available", ha="center", va="center", color=SLATE)
        ax.axis("off")
        return
    labels = [str(r.get("title", "Action"))[:32] for r in recs[:6]][::-1]
    vals = [float(r.get("estimated_impact", 0.0) or 0.0) for r in recs[:6]][::-1]
    bars = ax.barh(labels, vals, color=GREEN, alpha=0.88)
    ax.bar_label(bars, fmt="%.0f", fontsize=8, color=INK, padding=3)
    ax.set_title("Estimated Financial Impact by Action", fontsize=11, fontweight="bold", color=INK, pad=8)
    ax.set_xlabel("Estimated Impact", fontsize=9, color=SLATE)
    ax.tick_params(axis="y", labelsize=8, colors=INK)
    ax.grid(axis="x", alpha=0.25, color=BORDER)


def _collect_sections(
    df: pd.DataFrame,
    *,
    dataset_name: str,
    date_columns: list[str] | None,
    period: str,
    lang: str,
    only_section: str | None = None,
) -> dict[str, Any]:
    lang_norm = _normalize_lang(lang)
    target = _section_alias(only_section)

    def _want(sec_id: str) -> bool:
        return target is None or target == sec_id

    kpis = compute_period_kpi_cards(df, date_columns=date_columns, period=period, lang=lang_norm) if _want("kpis") else {}
    leaks = find_profit_leaks(df, top_n=8, lang=lang_norm) if _want("profit_leaks") else {}
    pareto = compute_pareto_abc(df, entity="auto", lang=lang_norm) if _want("pareto") else {}
    forecast = forecast_sales(df, date_columns=date_columns, horizons=(7, 30, 90), lang=lang_norm) if _want("forecast") else {}
    segments = segment_customers(df, date_columns=date_columns, lang=lang_norm) if _want("segments") else {}
    anomalies = explain_anomalies(df, date_columns=date_columns, max_anomalies=5, lang=lang_norm) if _want("anomalies") else {}
    recs = generate_recommendations(df, lang=lang_norm) if _want("recommendations") else {}

    sections: list[dict[str, Any]] = []

    if kpis.get("supported"):
        cards = [c for c in kpis.get("cards", []) if c.get("available")]
        key_nums = [
            f"{c['label']}: {_fmt_num(c['value'], c['format'])}"
            + (f" ({c['pct_change']:+.1f}%)" if c.get("pct_change") is not None else "")
            for c in cards[:5]
        ]
        summary = (
            f"Performance overview for {kpis.get('current_period_label', 'current period')} compared against {kpis.get('previous_period_label', 'prior period')}. "
            + (" ".join(key_nums[:3]) + ".")
            if lang_norm == "en"
            else f"{kpis.get('current_period_label', 'maujooda period')} ki karkardagi pichle period ({kpis.get('previous_period_label', 'guzishta')}) ke muqable mein. "
            + (" ".join(key_nums[:3]) + ".")
        )
        sections.append(
            {
                "id": "kpis",
                "title": "Key Performance Indicators" if lang_norm == "en" else "Ahem Karobari KPIs",
                "summary": _safe_text(summary, "KPIs summary."),
                "key_numbers": key_nums,
                "draw_chart": lambda ax: _chart_kpis(ax, df, date_columns, kpis),
            }
        )

    if leaks.get("supported"):
        ranked = leaks.get("ranked_leaks_df", pd.DataFrame())
        top_name = str(ranked.iloc[0]["Name"]) if not ranked.empty else "N/A"
        top_amt = float(ranked.iloc[0]["Leak_Amount"]) if not ranked.empty else 0.0
        key_nums = [
            f"Total Money Lost: {_fmt_num(leaks.get('total_money_lost', 0))}",
            f"Loss Orders: {leaks.get('loss_order_count', 0):,}",
            f"Top Leak: {top_name} ({_fmt_num(top_amt)})",
        ]
        summary = _safe_text(
            leaks.get("explanation", ""),
            f"Total loss across {leaks.get('loss_order_count', 0)} orders is {_fmt_num(leaks.get('total_money_lost', 0))}.",
        )
        sections.append(
            {
                "id": "profit_leaks",
                "title": "Profit Leaks Analysis" if lang_norm == "en" else "Munafe ke Nuksan (Profit Leaks)",
                "summary": summary,
                "key_numbers": key_nums,
                "draw_chart": lambda ax: _chart_profit_leaks(ax, leaks),
            }
        )

    if pareto.get("supported"):
        key_nums = [
            f"Total Revenue: {_fmt_num(pareto.get('total_revenue', 0))}",
            f"Class-A Items: {pareto['class_counts']['A']} ({pareto.get('a_items_pct', 0)}%)",
            f"Class-A Revenue Share: {pareto.get('a_revenue_pct', 0)}%",
        ]
        summary = _safe_text(
            pareto.get("explanation", ""),
            f"Top {pareto['class_counts']['A']} items drive {pareto.get('a_revenue_pct', 0)}% of revenue.",
        )
        sections.append(
            {
                "id": "pareto",
                "title": "Pareto (80/20) & ABC Analysis" if lang_norm == "en" else "Pareto (80/20) aur ABC Tajziya",
                "summary": summary,
                "key_numbers": key_nums,
                "draw_chart": lambda ax: _chart_pareto(ax, pareto),
            }
        )

    if forecast.get("supported"):
        horizons = forecast.get("horizons", {})
        key_nums = [
            f"Model: {forecast.get('model_used', 'Trend')}",
            f"Direction: {forecast.get('trend_direction', 'stable')}",
        ]
        for h_key in ("7d", "30d", "90d"):
            if h_key in horizons:
                key_nums.append(f"{h_key} Forecast: {_fmt_num(horizons[h_key].get('predicted_total', 0))}")
        summary = _safe_text(
            forecast.get("explanation", ""),
            f"Sales forecast generated using {forecast.get('model_used', 'time-series model')}.",
        )
        sections.append(
            {
                "id": "forecast",
                "title": "Sales Forecast (7 / 30 / 90 Days)" if lang_norm == "en" else "Sales Forecast (7 / 30 / 90 Din)",
                "summary": summary,
                "key_numbers": key_nums[:5],
                "draw_chart": lambda ax: _chart_forecast(ax, forecast),
            }
        )

    if segments.get("supported"):
        seg_df = segments.get("segments_df", pd.DataFrame())
        top_seg = str(seg_df.iloc[0]["Segment"]) if not seg_df.empty else "N/A"
        key_nums = [
            f"Total Customers: {segments.get('total_customers', 0):,}",
            f"Clusters (k): {segments.get('best_k', 0)}",
            f"Silhouette Score: {segments.get('silhouette_score', 0)}",
            f"Top Segment: {top_seg}",
        ]
        summary = _safe_text(
            segments.get("explanation", ""),
            f"{segments.get('total_customers', 0):,} customers grouped into {segments.get('best_k', 0)} RFM segments.",
        )
        sections.append(
            {
                "id": "segments",
                "title": "Customer Segments (RFM)" if lang_norm == "en" else "Customer Segments (RFM)",
                "summary": summary,
                "key_numbers": key_nums,
                "draw_chart": lambda ax: _chart_segments(ax, segments),
            }
        )

    if anomalies.get("supported"):
        anoms = anomalies.get("anomalies", [])
        key_nums = [
            f"Metric: {anomalies.get('metric_col', 'Sales')}",
            f"Anomalies Found: {anomalies.get('count', 0)}",
        ]
        if anoms:
            a0 = anoms[0]
            key_nums.append(f"Top Anomaly: {a0.get('date', '')} ({_fmt_num(a0.get('actual', 0))})")
        summary = _safe_text(
            anomalies.get("summary", ""),
            f"Detected {anomalies.get('count', 0)} significant spikes or drops.",
        )
        sections.append(
            {
                "id": "anomalies",
                "title": "Anomaly Detection & Root Causes" if lang_norm == "en" else "Gair-Mamooli Tabdeeliyan (Anomalies)",
                "summary": summary,
                "key_numbers": key_nums,
                "draw_chart": lambda ax: _chart_anomalies(ax, df, date_columns, anomalies),
            }
        )

    if recs.get("supported") and recs.get("recommendations"):
        rec_list = recs["recommendations"]
        total_est = sum(float(r.get("estimated_impact", 0.0) or 0.0) for r in rec_list)
        key_nums = [
            f"Recommendations: {len(rec_list)}",
            f"Total Est. Impact: +{_fmt_num(total_est)} [Estimate]",
        ]
        summary_lines = [f"{r.get('title', '')}: {r.get('action', '')}" for r in rec_list[:3]]
        summary = _safe_text(" ".join(summary_lines), "Recommended actions based on computed profit and revenue data.")
        sections.append(
            {
                "id": "recommendations",
                "title": "Recommended Actions" if lang_norm == "en" else "Amli Sifarishat (Recommendations)",
                "summary": summary,
                "key_numbers": key_nums,
                "draw_chart": lambda ax: _chart_recommendations(ax, recs),
            }
        )

    target = _section_alias(only_section)
    if target is not None:
        filtered = [s for s in sections if s["id"] == target]
        if filtered:
            sections = filtered
        elif sections:
            sections = [sections[0]]

    return {
        "dataset_name": dataset_name,
        "period": period,
        "period_label": kpis.get("current_period_label", period) if kpis.get("supported") else period,
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "lang": lang_norm,
        "kpis": kpis,
        "sections": sections,
        "single_section": target is not None,
    }


def _render_section_page(pdf: PdfPages, sec: dict[str, Any], dataset_name: str, generated_at: str, page_num: int) -> None:
    """Render ONE section onto ONE A4 white page: heading, 3-5 line summary, key numbers, chart below."""
    fig = plt.figure(figsize=(8.27, 11.69), facecolor="#ffffff")
    try:
        ax_txt = fig.add_axes([0.07, 0.54, 0.86, 0.41])
        ax_txt.set_facecolor("#ffffff")
        ax_txt.axis("off")

        # Top accent rule
        ax_txt.plot([0.0, 1.0], [0.97, 0.97], color=TEAL, linewidth=3.5, transform=ax_txt.transAxes)
        ax_txt.text(0.0, 0.88, _safe_text(sec["title"]), fontsize=17, fontweight="bold", color=INK)
        ax_txt.text(0.0, 0.81, f"Dataset: {dataset_name}", fontsize=9.5, color=SLATE)

        # 3-5 lines of plain-language summary
        y = 0.70
        for line in _wrap_lines(sec["summary"], width=88, max_lines=5):
            ax_txt.text(0.0, y, line, fontsize=10.5, color=INK)
            y -= 0.085

        # Key numbers strip
        y -= 0.04
        ax_txt.text(0.0, y, "Key Numbers:", fontsize=11, fontweight="bold", color=TEAL)
        y -= 0.075
        for kn in sec.get("key_numbers", [])[:5]:
            ax_txt.text(0.02, y, f"• {_safe_text(kn)[:86]}", fontsize=10, color=INK)
            y -= 0.068

        # Chart below the text on the SAME page
        ax_chart = fig.add_axes([0.11, 0.09, 0.80, 0.39])
        ax_chart.set_facecolor("#ffffff")
        sec["draw_chart"](ax_chart)

        # Footer
        fig.text(0.07, 0.025, f"InsightIQ  |  {generated_at}", fontsize=8.5, color=SLATE)
        fig.text(0.93, 0.025, f"Page {page_num}", fontsize=8.5, color=SLATE, ha="right")

        pdf.savefig(fig, facecolor="#ffffff")
    finally:
        plt.close(fig)


def _render_cover_page(pdf: PdfPages, data: dict[str, Any]) -> None:
    """Render Page 1: Title, dataset name, date, KPI table, and short executive summary."""
    fig = plt.figure(figsize=(8.27, 11.69), facecolor="#ffffff")
    try:
        ax = fig.add_axes([0.07, 0.06, 0.86, 0.88])
        ax.set_facecolor("#ffffff")
        ax.axis("off")

        is_ur = data["lang"] == "roman_ur"
        title = "InsightIQ — Karobari Tajziya Report" if is_ur else "InsightIQ — Business Analytics Report"
        ax.plot([0.0, 1.0], [0.98, 0.98], color=TEAL, linewidth=4)
        ax.plot([0.0, 0.28], [0.98, 0.98], color=MARIGOLD, linewidth=4)
        ax.text(0.0, 0.92, title, fontsize=20, fontweight="bold", color=INK)
        ax.text(
            0.0,
            0.88,
            f"Dataset: {data['dataset_name']}   |   Period: {data['period_label']}   |   Date: {data['generated_at']}",
            fontsize=10,
            color=SLATE,
        )

        # KPI Table
        y = 0.81
        ax.text(0.0, y, "Executive KPI Summary" if not is_ur else "Ahem KPIs ka Khulasa", fontsize=13, fontweight="bold", color=TEAL)
        y -= 0.035

        kpis = data.get("kpis", {})
        cards = [c for c in kpis.get("cards", []) if c.get("available")] if kpis.get("supported") else []
        if cards:
            # Table header
            ax.add_patch(plt.Rectangle((0.0, y - 0.01), 1.0, 0.035, facecolor=TEAL, edgecolor="none"))
            ax.text(0.02, y, "Metric", fontsize=9.5, fontweight="bold", color="#ffffff")
            ax.text(0.50, y, "Value", fontsize=9.5, fontweight="bold", color="#ffffff")
            ax.text(0.76, y, "Change", fontsize=9.5, fontweight="bold", color="#ffffff")
            y -= 0.04

            for idx, card in enumerate(cards[:6]):
                bg = LIGHT_BG if idx % 2 == 0 else "#ffffff"
                ax.add_patch(plt.Rectangle((0.0, y - 0.01), 1.0, 0.035, facecolor=bg, edgecolor=BORDER, linewidth=0.4))
                val_str = _fmt_num(card["value"], card["format"])
                chg_str = (
                    f"{card['arrow']} {card['pct_change']:+.1f}{'pp' if card.get('is_percentage_points') else '%'}"
                    if card.get("pct_change") is not None
                    else "—"
                )
                ax.text(0.02, y, _safe_text(card["label"]), fontsize=9.5, color=INK)
                ax.text(0.50, y, val_str, fontsize=9.5, fontweight="bold", color=INK)
                ax.text(0.76, y, chg_str, fontsize=9.5, color=SLATE)
                y -= 0.038
        else:
            ax.text(0.02, y, "No KPI metrics available for this dataset.", fontsize=10, color=SLATE)
            y -= 0.04

        # Full Analytics Executive Summary
        y -= 0.03
        ax.text(0.0, y, "Executive Summary (Full Analytics)" if not is_ur else "Mukhtasar Khulasa", fontsize=13, fontweight="bold", color=TEAL)
        y -= 0.03
        max_ln = 1 if len(data["sections"]) > 5 else 2
        for sec in data["sections"]:
            if y < 0.06:
                break
            first_line = _wrap_lines(sec["summary"], width=92, max_lines=max_ln)
            ax.text(0.0, y, f"• {sec['title']}:", fontsize=9.5, fontweight="bold", color=INK)
            y -= 0.022
            for ln in first_line:
                ax.text(0.025, y, ln, fontsize=9, color=SLATE)
                y -= 0.021
            y -= 0.008

        fig.text(0.07, 0.025, f"InsightIQ  |  {data['generated_at']}", fontsize=8.5, color=SLATE)
        fig.text(0.93, 0.025, "Page 1", fontsize=8.5, color=SLATE, ha="right")
        pdf.savefig(fig, facecolor="#ffffff")
    finally:
        plt.close(fig)


def build_report_pdf(
    df: pd.DataFrame,
    *,
    dataset_name: str = "dataset.csv",
    date_columns: list[str] | None = None,
    period: str = "30d",
    lang: str = "en",
    section: str | None = None,
) -> bytes:
    """Build a crisp A4 white-background PDF report (full or single-section)."""
    data = _collect_sections(
        df,
        dataset_name=dataset_name,
        date_columns=date_columns,
        period=period,
        lang=lang,
        only_section=section,
    )
    buf = io.BytesIO()
    with plt.rc_context(matplotlib.rcParamsDefault):
        with PdfPages(buf) as pdf:
            if data["single_section"]:
                for idx, sec in enumerate(data["sections"], start=1):
                    _render_section_page(pdf, sec, data["dataset_name"], data["generated_at"], idx)
            else:
                _render_cover_page(pdf, data)
                for idx, sec in enumerate(data["sections"], start=2):
                    _render_section_page(pdf, sec, data["dataset_name"], data["generated_at"], idx)
    return buf.getvalue()


def _chart_png_b64(draw_fn: Any) -> str:
    with plt.rc_context(matplotlib.rcParamsDefault):
        fig, ax = plt.subplots(figsize=(7.4, 3.6), dpi=130, facecolor="#ffffff")
        try:
            ax.set_facecolor("#ffffff")
            draw_fn(ax)
            fig.tight_layout()
            buf = io.BytesIO()
            fig.savefig(buf, format="png", facecolor="#ffffff")
            return base64.b64encode(buf.getvalue()).decode("ascii")
        finally:
            plt.close(fig)


def build_report_html(
    df: pd.DataFrame,
    *,
    dataset_name: str = "dataset.csv",
    date_columns: list[str] | None = None,
    period: str = "30d",
    lang: str = "en",
    section: str | None = None,
) -> str:
    """Build a single self-contained HTML report with inline CSS, base64 PNG charts, and print stylesheet."""
    data = _collect_sections(
        df,
        dataset_name=dataset_name,
        date_columns=date_columns,
        period=period,
        lang=lang,
        only_section=section,
    )
    kpis = data.get("kpis", {})
    cards = [c for c in kpis.get("cards", []) if c.get("available")] if kpis.get("supported") else []

    kpi_rows_list: list[str] = []
    for c in cards:
        chg_str = f"{c['arrow']} {c['pct_change']:+.1f}%" if c.get("pct_change") is not None else "—"
        kpi_rows_list.append(
            f"<tr><td>{c['label']}</td><td><strong>{_fmt_num(c['value'], c['format'])}</strong></td><td>{chg_str}</td></tr>"
        )
    kpi_rows_html = "".join(kpi_rows_list)

    sections_html_parts: list[str] = []
    for sec in data["sections"]:
        b64 = _chart_png_b64(sec["draw_chart"])
        bullets = "".join(f"<li>{kn}</li>" for kn in sec.get("key_numbers", []))
        sections_html_parts.append(
            f"""
            <section class="report-section">
              <h2>{sec['title']}</h2>
              <p class="summary">{sec['summary']}</p>
              <ul class="key-numbers">{bullets}</ul>
              <div class="chart-wrap"><img src="data:image/png;base64,{b64}" alt="{sec['title']}" /></div>
            </section>
            """
        )

    cover_html = ""
    if not data["single_section"]:
        exec_summary_items = "".join(
            f"<li><strong>{sec['title']}:</strong> {sec['summary']}</li>"
            for sec in data["sections"]
        )
        cover_html = f"""
        <section class="report-section cover">
          <div class="accent-bar"></div>
          <h1>InsightIQ — Business Analytics Report</h1>
          <p class="meta">Dataset: <strong>{data['dataset_name']}</strong> &nbsp;|&nbsp; Period: <strong>{data['period_label']}</strong> &nbsp;|&nbsp; Generated: {data['generated_at']}</p>
          <h3>Key Performance Indicators</h3>
          <table>
            <thead><tr><th>Metric</th><th>Value</th><th>Change</th></tr></thead>
            <tbody>{kpi_rows_html or '<tr><td colspan="3">No KPI metrics available</td></tr>'}</tbody>
          </table>
          <h3>Executive Summary (Full Analytics)</h3>
          <ul class="exec-summary">{exec_summary_items}</ul>
        </section>
        """

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>InsightIQ Report — {data['dataset_name']}</title>
  <style>
    :root {{ --teal: #0f7b8a; --marigold: #f2b134; --ink: #12263a; --slate: #475569; --border: #cbd5e1; }}
    * {{ box-sizing: border-box; }}
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; color: var(--ink); background: #ffffff; margin: 0; padding: 24px; line-height: 1.55; }}
    .container {{ max-width: 860px; margin: 0 auto; }}
    .accent-bar {{ height: 5px; background: linear-gradient(90deg, var(--marigold) 0%, var(--marigold) 28%, var(--teal) 28%, var(--teal) 100%); margin-bottom: 16px; border-radius: 3px; }}
    h1 {{ margin: 0 0 6px; font-size: 24px; color: var(--ink); }}
    h2 {{ margin: 0 0 10px; font-size: 19px; color: var(--teal); border-bottom: 2px solid var(--teal); padding-bottom: 6px; }}
    .meta {{ color: var(--slate); font-size: 13px; margin-bottom: 20px; }}
    .report-section {{ background: #ffffff; border: 1px solid var(--border); border-radius: 10px; padding: 22px; margin-bottom: 24px; }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 14px; }}
    th {{ background: var(--teal); color: #ffffff; text-align: left; padding: 9px 12px; }}
    td {{ padding: 8px 12px; border-bottom: 1px solid var(--border); }}
    tr:nth-child(even) td {{ background: #f8fafc; }}
    .summary {{ font-size: 14.5px; color: var(--ink); margin: 10px 0 12px; }}
    .key-numbers {{ display: flex; flex-wrap: wrap; gap: 8px 18px; padding-left: 18px; margin: 0 0 14px; font-size: 13.5px; color: var(--ink); }}
    .chart-wrap {{ text-align: center; margin-top: 10px; }}
    .chart-wrap img {{ max-width: 100%; height: auto; border-radius: 6px; }}
    @media print {{
      @page {{ size: A4; margin: 14mm; }}
      body {{ padding: 0; }}
      .report-section {{ border: none; padding: 0; margin: 0; page-break-after: always; }}
      .report-section:last-child {{ page-break-after: auto; }}
    }}
  </style>
</head>
<body>
  <div class="container">
    {cover_html}
    {"".join(sections_html_parts)}
  </div>
</body>
</html>"""


def build_report_markdown(
    df: pd.DataFrame,
    *,
    dataset_name: str = "dataset.csv",
    date_columns: list[str] | None = None,
    period: str = "30d",
    lang: str = "en",
    section: str | None = None,
) -> str:
    """Build a Markdown report with the same computed sections and numbers."""
    data = _collect_sections(
        df,
        dataset_name=dataset_name,
        date_columns=date_columns,
        period=period,
        lang=lang,
        only_section=section,
    )
    lines: list[str] = [
        f"# InsightIQ Report — {data['dataset_name']}",
        f"**Period:** {data['period_label']} | **Generated:** {data['generated_at']}",
        "",
    ]
    if not data["single_section"] and data["kpis"].get("supported"):
        lines.append("## Executive KPI Table")
        lines.append("| Metric | Value | Change |")
        lines.append("| --- | --- | --- |")
        for c in data["kpis"].get("cards", []):
            if not c.get("available"):
                continue
            chg = f"{c['arrow']} {c['pct_change']:+.1f}%" if c.get("pct_change") is not None else "—"
            lines.append(f"| {c['label']} | {_fmt_num(c['value'], c['format'])} | {chg} |")
        lines.append("")

    if not data["single_section"] and data["sections"]:
        lines.append("## Executive Summary (Full Analytics)")
        for sec in data["sections"]:
            lines.append(f"- **{sec['title']}:** {sec['summary']}")
        lines.append("")

    for sec in data["sections"]:
        lines.append(f"## {sec['title']}")
        lines.append(sec["summary"])
        lines.append("")

    if not data["single_section"] and data["sections"]:
        lines.append("## Executive Summary (Full Analytics)")
        for sec in data["sections"]:
            lines.append(f"- **{sec['title']}:** {sec['summary']}")
        lines.append("")
        for kn in sec.get("key_numbers", []):
            lines.append(f"- {kn}")
        lines.append("")

    if not data["single_section"] and data["sections"]:
        lines.append("## Executive Summary (Full Analytics)")
        for sec in data["sections"]:
            lines.append(f"- **{sec['title']}:** {sec['summary']}")
        lines.append("")

    return "\n".join(lines)
