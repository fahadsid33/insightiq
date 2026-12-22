"""Feature 1 (Batch 2): Automated Dataset Insights Scanner for InsightIQ.

Scans the uploaded dataset using pandas, numpy, and scipy to surface the top
5 to 10 ranked findings across:
1. Monthly sales trend slope
2. Best and worst performing segments (Region / Category / Segment)
3. Strongest numeric outlier transaction
4. Seasonality (best and worst calendar months)
5. Strongest correlation pair among numeric columns
6. Time-series / transaction anomalies

All arithmetic is performed strictly in pandas/numpy/scipy; supports English and Roman Urdu.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.analytics import _detect_date_col, _detect_financial_cols, _find_col, detect_anomalies


def run_auto_insights(
    df: pd.DataFrame,
    *,
    date_columns: list[str] | None = None,
    max_findings: int = 10,
    lang: str = "en",
) -> dict[str, Any]:
    """Scan `df` and return 5-10 ranked business findings with supporting numbers and charts."""
    if df.empty or df.shape[1] < 2:
        return {
            "supported": False,
            "reason": (
                "Dataset is too small or empty for Auto Insights."
                if lang == "en"
                else "Auto Insights ke liye dataset mein kam az kam kuch rows aur columns hone chahiye."
            ),
        }

    fin = _detect_financial_cols(df)
    sales_col = fin["sales"]
    profit_col = fin["profit"]
    date_col = _detect_date_col(df, date_columns)
    metric_col = sales_col or profit_col

    if not metric_col:
        num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        metric_col = num_cols[0] if num_cols else None

    if not metric_col:
        return {
            "supported": False,
            "reason": (
                "No numeric metric column found for Auto Insights."
                if lang == "en"
                else "Auto Insights ke liye koi numeric column nahi mila."
            ),
        }

    work = df.copy()
    work[metric_col] = pd.to_numeric(work[metric_col], errors="coerce")
    if date_col:
        work[date_col] = pd.to_datetime(work[date_col], errors="coerce")
    findings: list[dict[str, Any]] = []

    # 1. Overall Total & Margin Snapshot
    total_metric = float(work[metric_col].dropna().sum())
    if profit_col and sales_col and profit_col != sales_col:
        total_profit = float(pd.to_numeric(work[profit_col], errors="coerce").dropna().sum())
        margin_pct = (total_profit / total_metric * 100.0) if total_metric else 0.0
        findings.append(
            {
                "title": "Overall Margin Health" if lang == "en" else "Kul Munafa aur Margin",
                "text": (
                    f"Total {metric_col} is {total_metric:,.2f} with {total_profit:,.2f} profit ({margin_pct:.1f}% margin)."
                    if lang == "en"
                    else f"Kul {metric_col} {total_metric:,.2f} aur munafa {total_profit:,.2f} hai ({margin_pct:.1f}% margin)."
                ),
                "number": round(margin_pct, 2),
                "severity": "good" if margin_pct >= 15.0 else ("risk" if margin_pct < 5.0 else "neutral"),
                "importance": 85.0,
                "figure": None,
            }
        )

    # 2. Monthly Sales Trend (Linear Slope) & Seasonality (Best/Worst Month)
    if date_col:
        dt_work = work.dropna(subset=[date_col, metric_col]).copy()
        dt_work[date_col] = pd.to_datetime(dt_work[date_col], errors="coerce")
        dt_work = dt_work.dropna(subset=[date_col])
        if not dt_work.empty:
            dt_work["_ym"] = dt_work[date_col].dt.to_period("M").astype(str)
            monthly = dt_work.groupby("_ym")[metric_col].sum().reset_index().sort_values("_ym")
            if len(monthly) >= 3:
                x_idx = np.arange(len(monthly), dtype=float)
                y_vals = monthly[metric_col].to_numpy(dtype=float)
                slope = float(np.polyfit(x_idx, y_vals, 1)[0])
                mean_m = float(np.mean(y_vals)) or 1.0
                slope_pct = (slope / abs(mean_m)) * 100.0
                fig_trend = px.line(monthly, x="_ym", y=metric_col, markers=True, title=f"Monthly {metric_col} Trend")
                findings.append(
                    {
                        "title": "Monthly Growth Trend" if lang == "en" else "Mahana Sales Trend",
                        "text": (
                            f"Monthly {metric_col} changes by {slope:+,.2f} per month ({slope_pct:+.1f}%/mo) across {len(monthly)} months."
                            if lang == "en"
                            else f"{len(monthly)} mahinon mein {metric_col} har mahine {slope:+,.2f} ({slope_pct:+.1f}%) ke hisab se badal rahi hai."
                        ),
                        "number": round(slope, 2),
                        "severity": "good" if slope > 0 else ("risk" if slope < 0 else "neutral"),
                        "importance": 95.0 + min(abs(slope_pct), 20.0),
                        "figure": fig_trend,
                    }
                )

            # Seasonality by calendar month name
            dt_work["_month_num"] = dt_work[date_col].dt.month
            dt_work["_month_name"] = dt_work[date_col].dt.strftime("%b")
            cal_m = (
                dt_work.groupby(["_month_num", "_month_name"])[metric_col]
                .sum()
                .reset_index()
                .sort_values(metric_col, ascending=False)
            )
            if len(cal_m) >= 2:
                best_m = cal_m.iloc[0]
                worst_m = cal_m.iloc[-1]
                findings.append(
                    {
                        "title": "Seasonality Peak & Trough" if lang == "en" else "Behtareen aur Kamzor Mahina",
                        "text": (
                            f"Peak month is {best_m['_month_name']} ({float(best_m[metric_col]):,.2f}); lowest is {worst_m['_month_name']} ({float(worst_m[metric_col]):,.2f})."
                            if lang == "en"
                            else f"Sab se tez mahina {best_m['_month_name']} ({float(best_m[metric_col]):,.2f}) aur sab se halka {worst_m['_month_name']} ({float(worst_m[metric_col]):,.2f}) raha."
                        ),
                        "number": round(float(best_m[metric_col]), 2),
                        "severity": "neutral",
                        "importance": 78.0,
                        "figure": None,
                    }
                )

    # 3. Best & Worst Segment across Region / Category / Customer Segment
    for dim_label, candidates in [
        ("Region", ("Region", "City", "Area", "Market", "State")),
        ("Category", ("Category", "Sub-Category", "Department", "Product")),
        ("Segment", ("Customer_Segment", "Segment", "Customer Segment", "Loyalty_Tier")),
    ]:
        col = _find_col(work, candidates, (dim_label.lower(),))
        if col and work[col].nunique(dropna=True) >= 2:
            grp = work.groupby(col, dropna=True)[metric_col].sum().sort_values(ascending=False)
            if len(grp) >= 2:
                best_name, best_val = str(grp.index[0]), float(grp.iloc[0])
                worst_name, worst_val = str(grp.index[-1]), float(grp.iloc[-1])
                fig_seg = go.Figure(
                    go.Bar(
                        x=[str(i) for i in grp.head(10).index],
                        y=[float(v) for v in grp.head(10).values],
                        marker_color="#38bdf8",
                    )
                )
                fig_seg.update_layout(title=f"{metric_col} by {col}", xaxis_title=col, yaxis_title=metric_col)
                findings.append(
                    {
                        "title": f"Best & Worst {dim_label}" if lang == "en" else f"Behtareen aur Kamzor {dim_label}",
                        "text": (
                            f"Top {dim_label.lower()}: {best_name} ({best_val:,.2f}); weakest: {worst_name} ({worst_val:,.2f})."
                            if lang == "en"
                            else f"Sab se aage {dim_label}: {best_name} ({best_val:,.2f}); sab se peeche: {worst_name} ({worst_val:,.2f})."
                        ),
                        "number": round(best_val, 2),
                        "severity": "risk" if worst_val < 0 else "good",
                        "importance": 88.0 if worst_val < 0 else 80.0,
                        "figure": fig_seg,
                    }
                )

    # 4. Strongest Outlier Transaction (Z-score)
    vals = work[metric_col].dropna()
    if len(vals) >= 10 and float(vals.std()) > 0:
        z_scores = (vals - float(vals.mean())) / float(vals.std())
        max_idx = z_scores.abs().idxmax()
        max_z = float(z_scores.loc[max_idx])
        outlier_val = float(vals.loc[max_idx])
        prod_col = _find_col(work, ("Product", "Product Name", "Item"), ("product", "item"))
        item_label = f" ({work.loc[max_idx, prod_col]})" if prod_col and pd.notna(work.loc[max_idx, prod_col]) else ""
        findings.append(
            {
                "title": "Strongest Numeric Outlier" if lang == "en" else "Sab se Bara Outlier Record",
                "text": (
                    f"Extreme {metric_col} value of {outlier_val:,.2f}{item_label} is {abs(max_z):.1f} std devs from the mean ({float(vals.mean()):,.2f})."
                    if lang == "en"
                    else f"{metric_col} ki aik gair-mamooli raqam {outlier_val:,.2f}{item_label} ausat ({float(vals.mean()):,.2f}) se {abs(max_z):.1f}x door hai."
                ),
                "number": round(outlier_val, 2),
                "severity": "risk" if abs(max_z) >= 3.0 else "neutral",
                "importance": 72.0 + min(abs(max_z) * 3.0, 15.0),
                "figure": None,
            }
        )

    # 5. Strongest Numeric Correlation Pair
    num_df = work.select_dtypes(include=[np.number]).dropna(axis=1, how="all")
    num_df = num_df.loc[:, num_df.nunique(dropna=True) > 1]
    if num_df.shape[1] >= 2:
        corr = num_df.corr().abs()
        corr_arr = corr.to_numpy(copy=True)
        np.fill_diagonal(corr_arr, 0.0)
        corr_clean = pd.DataFrame(corr_arr, index=corr.index, columns=corr.columns)
        stacked = corr_clean.unstack().sort_values(ascending=False)
        if not stacked.empty and float(stacked.iloc[0]) > 0:
            col_a, col_b = stacked.index[0]
            signed_r = float(num_df[col_a].corr(num_df[col_b]))
            direction = "positive" if signed_r > 0 else "negative"
            findings.append(
                {
                    "title": "Strongest Correlation Pair" if lang == "en" else "Sab se Mazboot Talluq (Correlation)",
                    "text": (
                        f"Strongest {direction} relationship is between {col_a} and {col_b} (r = {signed_r:+.2f})."
                        if lang == "en"
                        else f"{col_a} aur {col_b} ke darmiyan sab se mazboot {direction} talluq hai (r = {signed_r:+.2f})."
                    ),
                    "number": round(signed_r, 3),
                    "severity": "neutral",
                    "importance": 70.0 + abs(signed_r) * 15.0,
                    "figure": None,
                }
            )

    # 6. Anomaly Scan
    anom = detect_anomalies(work, date_columns=date_columns, lang=lang)
    if anom.get("supported"):
        cnt = int(anom.get("count", 0))
        findings.append(
            {
                "title": "Time-Series & Expense Anomalies" if lang == "en" else "Gair-Mamooli Halat (Anomalies)",
                "text": anom["explanation"],
                "number": cnt,
                "severity": "risk" if cnt > 0 else "good",
                "importance": 92.0 if cnt > 0 else 60.0,
                "figure": anom.get("figure"),
            }
        )

    # Rank by importance descending and keep 5-10 findings
    findings.sort(key=lambda item: float(item.get("importance", 0.0)), reverse=True)
    top_findings = findings[: max(5, min(max_findings, 10))]

    summary = (
        f"Auto Insights scanned {len(work):,} rows and surfaced {len(top_findings)} key findings."
        if lang == "en"
        else f"Auto Insights ne {len(work):,} rows check kar ke {len(top_findings)} ahem nataij nikale hain."
    )

    return {
        "supported": True,
        "metric_col": metric_col,
        "findings_count": len(top_findings),
        "findings": top_findings,
        "summary": summary,
    }
