"""Advanced Data Science & Business Intelligence analytics for InsightIQ.

Implements deterministic, dataset-grounded analytics:
1. AI Sales Forecasting (7, 30, 90 days via trend + weekday seasonality)
2. Anomaly Detection (rolling Z-score / IQR on daily sales, losses, expenses)
3. Profit Margin Analyzer (product, category, region margins)
4. Customer Intelligence (repeat rate, high-value & low-performing segments)
5. Smart Inventory Alerts (low-stock & high-demand products)
6. Automatic PDF Business Reports (daily, weekly, monthly via Matplotlib PdfPages)
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats

REPORTS_DIR = Path(__file__).resolve().parent.parent / "data" / "reports"


def _find_col(df: pd.DataFrame, exact_names: tuple[str, ...], substrs: tuple[str, ...] = ()) -> str | None:
    """Find the first matching column by exact case-insensitive name, then substring."""
    lower_map = {c.lower().strip(): c for c in df.columns}
    for name in exact_names:
        if name.lower() in lower_map:
            return lower_map[name.lower()]
    for sub in substrs:
        for col in df.columns:
            if sub.lower() in col.lower():
                return col
    return None


def _detect_date_col(df: pd.DataFrame, date_columns: list[str] | None = None) -> str | None:
    if date_columns:
        for preferred in ("Order Date", "Date", "order_date", "date"):
            if preferred in date_columns:
                return preferred
        return date_columns[0]
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col
    return None


def _detect_financial_cols(df: pd.DataFrame) -> dict[str, str | None]:
    numeric_cols = {c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])}
    sales_col = _find_col(
        df,
        (
            "Net_Sales_EUR",
            "Revenue_EUR",
            "Net Sales",
            "Sales",
            "Revenue",
            "Total Sales",
            "Gross_Sales_EUR",
            "Amount",
        ),
        ("net_sales", "sales", "revenue", "turnover"),
    )
    if sales_col not in numeric_cols:
        sales_col = None

    profit_col = _find_col(
        df,
        ("Gross_Profit_EUR", "Net Profit", "Profit", "Gross Profit", "Margin"),
        ("profit",),
    )
    if profit_col not in numeric_cols:
        profit_col = None

    expense_col = _find_col(
        df,
        ("COGS_EUR", "Fulfilment_Cost_EUR", "Expense", "Expenses", "Total Cost", "COGS", "Cost"),
        ("expense", "cogs", "fulfilment_cost", "total_cost", "cost"),
    )
    if expense_col not in numeric_cols:
        expense_col = None

    qty_col = _find_col(
        df,
        ("Quantity_Sold", "Quantity", "Qty", "Units", "Units Sold"),
        ("quantity", "qty", "units"),
    )
    if qty_col not in numeric_cols:
        qty_col = None

    stock_col = _find_col(
        df,
        ("Stock_On_Hand_After_Sale", "Stock", "Inventory", "Stock Quantity", "Available Stock", "On Hand", "Stock Level"),
        ("stock_on_hand", "stock", "inventory", "on_hand"),
    )
    if stock_col not in numeric_cols:
        stock_col = None

    return {
        "sales": sales_col,
        "profit": profit_col,
        "expense": expense_col,
        "quantity": qty_col,
        "stock": stock_col,
    }


def _fmt_money(val: float) -> str:
    if abs(val - round(val)) < 1e-6:
        return f"{int(round(val)):,}"
    return f"{val:,.2f}"


# ---------------------------------------------------------------------------
# 1. AI SALES FORECASTING (7, 30, 90 DAYS)
# ---------------------------------------------------------------------------

def forecast_sales(
    df: pd.DataFrame,
    date_columns: list[str] | None = None,
    horizons: tuple[int, ...] = (7, 30, 90),
    lang: str = "roman_ur",
) -> dict[str, Any]:
    """Forecast future sales for 7, 30, and 90 days using historical trend + weekday seasonality."""
    date_col = _detect_date_col(df, date_columns)
    fin = _detect_financial_cols(df)
    sales_col = fin["sales"]

    if not date_col or not sales_col:
        return {
            "supported": False,
            "reason": (
                "Forecasting ke liye dataset mein Date aur Sales/Revenue column hona zaroori hai."
                if lang != "en"
                else "Sales forecasting requires both a date column and a numeric Sales/Revenue column."
            ),
        }

    work = df[[date_col, sales_col]].dropna().copy()
    work[date_col] = pd.to_datetime(work[date_col], errors="coerce")
    work = work.dropna(subset=[date_col])
    if work.empty:
        return {"supported": False, "reason": "No valid dated sales rows found."}

    daily = (
        work.groupby(work[date_col].dt.floor("D"))[sales_col]
        .sum()
        .sort_index()
    )
    if len(daily) < 7:
        return {
            "supported": False,
            "reason": (
                f"Forecast ke liye kam az kam 7 din ka data chahiye (mojooda data: {len(daily)} din)."
                if lang != "en"
                else f"At least 7 distinct days of data are required for forecasting (found {len(daily)})."
            ),
        }

    # Reindex to continuous daily frequency between min and max date
    full_idx = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    daily_full = daily.reindex(full_idx, fill_value=0.0)

    # Use recent window (up to last 365 days) for trend stability
    train = daily_full.iloc[-365:] if len(daily_full) > 365 else daily_full

    def _fit_and_predict(series: pd.Series, steps: int) -> tuple[np.ndarray, float, str, float]:
        """Try Holt-Winters (statsmodels) with safe fallback to linear trend + weekday multipliers."""
        y_arr = series.values.astype(float)
        n_pts = len(y_arr)
        if n_pts >= 10 and float(np.std(y_arr)) > 1e-6:
            try:
                from statsmodels.tsa.holtwinters import ExponentialSmoothing

                use_seasonal = n_pts >= 14
                hw_model = ExponentialSmoothing(
                    y_arr,
                    trend="add",
                    damped_trend=True,
                    seasonal="add" if use_seasonal else None,
                    seasonal_periods=7 if use_seasonal else None,
                ).fit(optimized=True)
                fc_vals = np.maximum(0.0, np.asarray(hw_model.forecast(steps), dtype=float))
                resid = y_arr - np.asarray(hw_model.fittedvalues, dtype=float)
                resid_std_hw = float(np.std(resid)) if len(resid) > 2 else float(np.std(y_arr))
                slope_est = float(fc_vals[-1] - y_arr[-1]) / max(steps, 1)
                return fc_vals, resid_std_hw, "Holt-Winters (ExponentialSmoothing)", slope_est
            except Exception:
                pass

        t_arr = np.arange(n_pts, dtype=float)
        slope_lin, intercept_lin, _, _, _ = stats.linregress(t_arr, y_arr)
        damped_slope_lin = slope_lin * 0.75
        trend_vals_lin = intercept_lin + damped_slope_lin * t_arr
        mean_lin = float(np.mean(y_arr)) if float(np.mean(y_arr)) > 0 else 1.0
        wd_series = pd.Series(y_arr, index=series.index).groupby(series.index.day_of_week).mean()
        wd_mult = {
            int(wd): float(np.clip(val / mean_lin, 0.5, 1.8))
            for wd, val in wd_series.items()
        }
        resid_lin = y_arr - trend_vals_lin
        resid_std_lin = float(np.std(resid_lin)) if len(resid_lin) > 2 else float(np.std(y_arr))
        f_idx = pd.date_range(series.index.max() + pd.Timedelta(days=1), periods=steps, freq="D")
        fc_lin = []
        for s_i, f_dt in enumerate(f_idx, start=1):
            base_t = intercept_lin + damped_slope_lin * (n_pts - 1 + s_i)
            fc_lin.append(max(0.0, float(base_t * wd_mult.get(int(f_dt.day_of_week), 1.0))))
        return np.asarray(fc_lin, dtype=float), resid_std_lin, "Linear Trend + Weekday Fallback", float(damped_slope_lin)

    # Hold-out backtest on last N days when enough history exists
    holdout_info: dict[str, Any] | None = None
    if len(train) >= 12:
        holdout_n = min(max(len(train) // 5, 3), 14)
        tr_sub = train.iloc[:-holdout_n]
        te_sub = train.iloc[-holdout_n:]
        ho_preds, _, _, _ = _fit_and_predict(tr_sub, holdout_n)
        actual_ho = te_sub.values.astype(float)
        mae = float(np.mean(np.abs(actual_ho - ho_preds)))
        nonzero_mask = np.abs(actual_ho) > 1e-6
        mape = (
            float(np.mean(np.abs((actual_ho[nonzero_mask] - ho_preds[nonzero_mask]) / actual_ho[nonzero_mask])) * 100.0)
            if np.any(nonzero_mask)
            else 0.0
        )
        holdout_info = {
            "holdout_days": int(holdout_n),
            "mae": round(mae, 2),
            "mape": round(mape, 2),
        }

    max_horizon = max(horizons)
    last_date = train.index.max()
    future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=max_horizon, freq="D")
    raw_preds, resid_std, model_used, damped_slope = _fit_and_predict(train, max_horizon)
    n = len(train)
    overall_mean = float(np.mean(train.values.astype(float))) if len(train) else 1.0

    preds: list[float] = []
    lowers: list[float] = []
    uppers: list[float] = []
    for step_idx, pred_val in enumerate(raw_preds, start=1):
        pred = max(0.0, float(pred_val))
        band = 1.28 * resid_std * np.sqrt(1.0 + step_idx / max(n, 14))
        preds.append(round(pred, 2))
        lowers.append(round(max(0.0, pred - band), 2))
        uppers.append(round(pred + band, 2))

    forecast_df = pd.DataFrame(
        {
            "Date": future_dates,
            "Predicted_Sales": preds,
            "Lower_Bound": lowers,
            "Upper_Bound": uppers,
        }
    )

    recent_30_avg = float(daily_full.iloc[-min(30, len(daily_full)):].mean())
    horizon_summary: dict[int, dict[str, float]] = {}
    for h in horizons:
        sub = forecast_df.head(h)
        tot = float(sub["Predicted_Sales"].sum())
        avg = float(sub["Predicted_Sales"].mean())
        vs_pct = ((avg - recent_30_avg) / recent_30_avg * 100.0) if recent_30_avg > 0 else 0.0
        horizon_summary[h] = {
            "total": round(tot, 2),
            "daily_avg": round(avg, 2),
            "vs_recent_pct": round(vs_pct, 1),
        }

    # Plot last 90 days of history + forecast
    hist_tail = daily_full.iloc[-min(90, len(daily_full)):]
    hist_df = pd.DataFrame({"Date": hist_tail.index, "Sales": hist_tail.values})

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=hist_df["Date"],
            y=hist_df["Sales"],
            mode="lines",
            name="Historical Sales",
            line=dict(color="#60a5fa", width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=forecast_df["Date"],
            y=forecast_df["Predicted_Sales"],
            mode="lines",
            name="AI Forecast (90 Days)",
            line=dict(color="#34d399", width=2.5, dash="dash"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=pd.concat([forecast_df["Date"], forecast_df["Date"][::-1]]),
            y=pd.concat([forecast_df["Upper_Bound"], forecast_df["Lower_Bound"][::-1]]),
            fill="toself",
            fillcolor="rgba(52, 211, 153, 0.15)",
            line=dict(color="rgba(255,255,255,0)"),
            name="Confidence Range",
        )
    )
    fig.update_layout(
        title=f"AI Sales Forecast ({sales_col}) — Next 7, 30 & 90 Days",
        xaxis_title="Date",
        yaxis_title=sales_col,
        hovermode="x unified",
    )

    trend_dir = "upward" if damped_slope > 0.01 * overall_mean / max(n, 1) else (
        "downward" if damped_slope < -0.01 * overall_mean / max(n, 1) else "steady"
    )
    h7, h30, h90 = horizon_summary.get(7, {}), horizon_summary.get(30, {}), horizon_summary.get(90, {})

    if lang == "en":
        explanation = (
            f"Based on your historical {sales_col} trend ({trend_dir}), here is the forecast:\n"
            f"- Next 7 days: ~{_fmt_money(h7.get('total', 0))} total (~{_fmt_money(h7.get('daily_avg', 0))}/day)\n"
            f"- Next 30 days: ~{_fmt_money(h30.get('total', 0))} total (~{_fmt_money(h30.get('daily_avg', 0))}/day)\n"
            f"- Next 90 days: ~{_fmt_money(h90.get('total', 0))} total (~{_fmt_money(h90.get('daily_avg', 0))}/day)"
        )
    elif lang == "ur":
        explanation = (
            f"آپ کے پچھلے ریکارڈ کے مطابق ({sales_col}) کی متوقع پیش گوئی:\n"
            f"• اگلے 7 دن: تقریباً {_fmt_money(h7.get('total', 0))} (روزانہ {_fmt_money(h7.get('daily_avg', 0))})\n"
            f"• اگلے 30 دن: تقریباً {_fmt_money(h30.get('total', 0))} (روزانہ {_fmt_money(h30.get('daily_avg', 0))})\n"
            f"• اگلے 90 دن: تقریباً {_fmt_money(h90.get('total', 0))} (روزانہ {_fmt_money(h90.get('daily_avg', 0))})"
        )
    else:
        trend_ur = "barhne ka rujhan" if trend_dir == "upward" else ("kami ka rujhan" if trend_dir == "downward" else "mustahkam (steady)")
        explanation = (
            f"Aapke pichle record ke mutabiq {sales_col} mein {trend_ur} hai. Aane wale dino ka andaza:\n"
            f"- Agle 7 din: taqreeban {_fmt_money(h7.get('total', 0))} (rozana {_fmt_money(h7.get('daily_avg', 0))})\n"
            f"- Agle 30 din: taqreeban {_fmt_money(h30.get('total', 0))} (rozana {_fmt_money(h30.get('daily_avg', 0))})\n"
            f"- Agle 90 din: taqreeban {_fmt_money(h90.get('total', 0))} (rozana {_fmt_money(h90.get('daily_avg', 0))})"
        )

    assumptions = (
        [
            f"Estimate generated using {model_used} on {n} historical days.",
            "Assumes recent trend and weekly seasonality continue without sudden shocks.",
            "Shaded band represents an 80% uncertainty range based on historical residuals.",
        ]
        if lang == "en"
        else [
            f"Yeh andaza {model_used} ke zariye pichle {n} din ke data par banaya gaya hai.",
            "Farz kiya gaya hai ke maujooda trend aur haftawar pattern aage bhi jari rahega.",
            "Shaded range guzishta utaar-charhao ki buniyad par 80% confidence band dikhati hai.",
        ]
    )

    return {
        "supported": True,
        "sales_col": sales_col,
        "date_col": date_col,
        "model_used": model_used,
        "holdout": holdout_info,
        "assumptions": assumptions,
        "trend_direction": trend_dir,
        "horizons": horizon_summary,
        "history_df": hist_df,
        "forecast_df": forecast_df,
        "figure": fig,
        "explanation": explanation,
    }


# ---------------------------------------------------------------------------
# 2. ANOMALY DETECTION
# ---------------------------------------------------------------------------

def detect_anomalies(
    df: pd.DataFrame,
    date_columns: list[str] | None = None,
    lang: str = "roman_ur",
) -> dict[str, Any]:
    """Detect unusual daily sales drops/spikes, heavy loss orders, and abnormal expenses."""
    date_col = _detect_date_col(df, date_columns)
    fin = _detect_financial_cols(df)
    sales_col = fin["sales"]
    profit_col = fin["profit"]
    expense_col = fin["expense"]
    prod_col = _find_col(df, ("Product Name", "Product", "Item"), ("product", "item"))

    if not sales_col and not profit_col and not expense_col:
        return {
            "supported": False,
            "reason": "Anomaly detection ke liye kam az kam ek Sales, Profit, ya Expense column zaroori hai.",
        }

    anomalies: list[dict[str, Any]] = []
    fig: go.Figure | None = None

    # A) Daily Sales drops & spikes using IQR + rolling Z-score
    if date_col and sales_col:
        work = df[[date_col, sales_col]].dropna().copy()
        work[date_col] = pd.to_datetime(work[date_col], errors="coerce")
        daily = work.dropna(subset=[date_col]).groupby(work[date_col].dt.floor("D"))[sales_col].sum().sort_index()
        if len(daily) >= 6:
            median_val = float(daily.median())
            q1, q3 = float(daily.quantile(0.25)), float(daily.quantile(0.75))
            iqr = max(q3 - q1, 1e-6)
            std_val = float(daily.std()) or 1e-6

            drop_dates: list[pd.Timestamp] = []
            spike_dates: list[pd.Timestamp] = []
            for dt, val in daily.items():
                z = (float(val) - float(daily.mean())) / std_val
                if float(val) < max(0.0, q1 - 1.5 * iqr) or (median_val > 0 and float(val) < 0.35 * median_val and z < -1.5):
                    drop_dates.append(dt)
                    anomalies.append(
                        {
                            "Type": "Unusual Sales Drop",
                            "Date": dt.strftime("%Y-%m-%d"),
                            "Item": "Daily Total",
                            "Actual": round(float(val), 2),
                            "Normal_Avg": round(median_val, 2),
                            "Severity": "High",
                            "Note": f"Sales dropped to {_fmt_money(val)} (normal day ~{_fmt_money(median_val)})",
                        }
                    )
                elif float(val) > q3 + 2.0 * iqr or z > 2.5:
                    spike_dates.append(dt)
                    anomalies.append(
                        {
                            "Type": "Unusual Sales Spike",
                            "Date": dt.strftime("%Y-%m-%d"),
                            "Item": "Daily Total",
                            "Actual": round(float(val), 2),
                            "Normal_Avg": round(median_val, 2),
                            "Severity": "Medium",
                            "Note": f"Sales surged to {_fmt_money(val)} (normal day ~{_fmt_money(median_val)})",
                        }
                    )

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
            if drop_dates:
                fig.add_trace(
                    go.Scatter(
                        x=drop_dates,
                        y=[daily[d] for d in drop_dates],
                        mode="markers",
                        name="Unusual Drop",
                        marker=dict(color="#ef4444", size=10, symbol="triangle-down"),
                    )
                )
            if spike_dates:
                fig.add_trace(
                    go.Scatter(
                        x=spike_dates,
                        y=[daily[d] for d in spike_dates],
                        mode="markers",
                        name="Unusual Spike",
                        marker=dict(color="#f59e0b", size=10, symbol="star"),
                    )
                )
            fig.update_layout(title="Daily Sales Anomaly Detection", xaxis_title="Date", yaxis_title=sales_col)

    # B) Abnormal heavy-loss transactions
    if profit_col:
        losses = df[df[profit_col] < 0].copy()
        if not losses.empty:
            loss_threshold = float(losses[profit_col].quantile(0.10))
            extreme_losses = losses[losses[profit_col] <= loss_threshold].sort_values(profit_col).head(5)
            for _, row in extreme_losses.iterrows():
                dt_str = (
                    pd.to_datetime(row[date_col]).strftime("%Y-%m-%d")
                    if date_col and pd.notna(row.get(date_col))
                    else "-"
                )
                item_str = str(row[prod_col]) if prod_col and pd.notna(row.get(prod_col)) else "Order"
                anomalies.append(
                    {
                        "Type": "Abnormal Loss Transaction",
                        "Date": dt_str,
                        "Item": item_str[:40],
                        "Actual": round(float(row[profit_col]), 2),
                        "Normal_Avg": 0.0,
                        "Severity": "High",
                        "Note": f"Heavy loss of {_fmt_money(abs(float(row[profit_col])))} on {item_str[:30]}",
                    }
                )

    # C) Unexpected high expenses
    if expense_col:
        exp_series = df[expense_col].dropna()
        if len(exp_series) >= 5:
            q1_e, q3_e = float(exp_series.quantile(0.25)), float(exp_series.quantile(0.75))
            iqr_e = max(q3_e - q1_e, 1e-6)
            upper_e = q3_e + 2.0 * iqr_e
            high_exp = df[df[expense_col] > upper_e].sort_values(expense_col, ascending=False).head(5)
            med_e = float(exp_series.median())
            for _, row in high_exp.iterrows():
                dt_str = (
                    pd.to_datetime(row[date_col]).strftime("%Y-%m-%d")
                    if date_col and pd.notna(row.get(date_col))
                    else "-"
                )
                item_str = str(row[prod_col]) if prod_col and pd.notna(row.get(prod_col)) else expense_col
                anomalies.append(
                    {
                        "Type": "Unexpected High Expense",
                        "Date": dt_str,
                        "Item": item_str[:40],
                        "Actual": round(float(row[expense_col]), 2),
                        "Normal_Avg": round(med_e, 2),
                        "Severity": "High",
                        "Note": f"Expense {_fmt_money(float(row[expense_col]))} is much higher than normal ({_fmt_money(med_e)})",
                    }
                )

    anomalies_df = pd.DataFrame(anomalies)
    n_drops = sum(1 for a in anomalies if a["Type"] == "Unusual Sales Drop")
    n_losses = sum(1 for a in anomalies if a["Type"] == "Abnormal Loss Transaction")
    n_exp = sum(1 for a in anomalies if a["Type"] == "Unexpected High Expense")

    if not anomalies:
        explanation = (
            "No abnormal sales drops, unexpected expenses, or extreme loss transactions were detected."
            if lang == "en"
            else "Aapke data mein koi ghair-mamooli sales girawat ya achanak bara kharcha nazar nahi aaya."
        )
    elif lang == "en":
        explanation = (
            f"Detected {len(anomalies)} unusual events: {n_drops} sudden sales drop(s), "
            f"{n_losses} heavy-loss transaction(s), and {n_exp} unexpected high expense(s)."
        )
    else:
        explanation = (
            f"Data mein kul {len(anomalies)} ghair-mamooli waqiat mile hain: "
            f"{n_drops} baar sales mein achanak kami, {n_losses} bare nuqsan wale orders, "
            f"aur {n_exp} ghair-mamooli zyada kharchay."
        )

    return {
        "supported": True,
        "count": len(anomalies),
        "anomalies": anomalies,
        "anomalies_df": anomalies_df,
        "figure": fig,
        "explanation": explanation,
    }


# ---------------------------------------------------------------------------
# 3. PROFIT MARGIN ANALYZER
# ---------------------------------------------------------------------------

def analyze_profit_margins(df: pd.DataFrame, lang: str = "roman_ur") -> dict[str, Any]:
    """Calculate product-wise, category-wise, and region-wise profit margins from actual columns."""
    fin = _detect_financial_cols(df)
    sales_col = fin["sales"]
    profit_col = fin["profit"]
    expense_col = fin["expense"]

    if not sales_col:
        return {
            "supported": False,
            "reason": "Profit margin ke liye Sales/Revenue column hona zaroori hai.",
        }

    work = df.copy()
    if profit_col:
        effective_profit_col = profit_col
    elif expense_col:
        effective_profit_col = "_Computed_Profit"
        work[effective_profit_col] = work[sales_col] - work[expense_col]
    else:
        return {
            "supported": False,
            "reason": (
                "Profit margin calculate karne ke liye Profit ya Cost/Expense column mojood nahi hai."
                if lang != "en"
                else "Neither a Profit nor a Cost/Expense column was found to compute margins."
            ),
        }

    total_sales = float(work[sales_col].sum())
    total_profit = float(work[effective_profit_col].sum())
    overall_margin = (total_profit / total_sales * 100.0) if total_sales != 0 else 0.0

    dim_candidates = {
        "Product": _find_col(work, ("Product Name", "Product", "Item", "Sub-Category"), ("product", "item")),
        "Category": _find_col(work, ("Category", "Department"), ("category",)),
        "Region": _find_col(work, ("Region", "City", "State", "Area", "Zone"), ("region", "city", "area")),
    }

    breakdowns: dict[str, pd.DataFrame] = {}
    figures: dict[str, go.Figure] = {}
    highlights: list[str] = []

    for label, col in dim_candidates.items():
        if not col or col not in work.columns:
            continue
        grp = (
            work.groupby(col, dropna=False)[[sales_col, effective_profit_col]]
            .sum()
            .reset_index()
        )
        grp["Profit Margin (%)"] = grp.apply(
            lambda r: round((float(r[effective_profit_col]) / float(r[sales_col]) * 100.0), 2)
            if float(r[sales_col]) != 0
            else 0.0,
            axis=1,
        )
        grp = grp.rename(columns={col: label, sales_col: "Sales", effective_profit_col: "Profit"})
        grp = grp.sort_values("Profit Margin (%)", ascending=False).reset_index(drop=True)
        breakdowns[label] = grp

        plot_df = grp.head(12) if len(grp) > 12 else grp
        colors = ["#34d399" if m >= 0 else "#ef4444" for m in plot_df["Profit Margin (%)"]]
        fig = go.Figure(
            go.Bar(
                x=plot_df[label].astype(str),
                y=plot_df["Profit Margin (%)"],
                marker_color=colors,
                text=[f"{m:.1f}%" for m in plot_df["Profit Margin (%)"]],
                textposition="outside",
            )
        )
        fig.update_layout(title=f"{label}-wise Profit Margin (%)", xaxis_title=label, yaxis_title="Margin (%)")
        figures[label] = fig

        if not grp.empty:
            best = grp.iloc[0]
            worst = grp.iloc[-1]
            if lang == "en":
                highlights.append(
                    f"{label}: highest margin is {best[label]} ({best['Profit Margin (%)']:.1f}%), "
                    f"lowest is {worst[label]} ({worst['Profit Margin (%)']:.1f}%)."
                )
            else:
                highlights.append(
                    f"{label}: sab se zyada margin {best[label]} ({best['Profit Margin (%)']:.1f}%) ka hai, "
                    f"aur sab se kam {worst[label]} ({worst['Profit Margin (%)']:.1f}%) ka hai."
                )

    if lang == "en":
        explanation = f"Overall profit margin is {overall_margin:.1f}% (Total Profit {_fmt_money(total_profit)} on Sales of {_fmt_money(total_sales)}).\n" + "\n".join(highlights)
    else:
        explanation = f"Kul profit margin {overall_margin:.1f}% hai (Total Sales {_fmt_money(total_sales)} par {_fmt_money(total_profit)} munafa).\n" + "\n".join(highlights)

    return {
        "supported": True,
        "overall_margin_pct": round(overall_margin, 2),
        "total_sales": round(total_sales, 2),
        "total_profit": round(total_profit, 2),
        "breakdowns": breakdowns,
        "figures": figures,
        "explanation": explanation.strip(),
    }


# ---------------------------------------------------------------------------
# 4. CUSTOMER INTELLIGENCE
# ---------------------------------------------------------------------------

def analyze_customers(df: pd.DataFrame, lang: str = "roman_ur") -> dict[str, Any]:
    """Identify repeat customers, high-value customers, and low-performing segments."""
    cust_col = _find_col(
        df,
        ("Customer ID", "Customer Name", "Customer", "Client", "Buyer"),
        ("customer", "client"),
    )
    if not cust_col:
        return {
            "supported": False,
            "reason": (
                "Customer Intelligence ke liye dataset mein Customer ID ya Customer Name column hona zaroori hai."
                if lang != "en"
                else "Customer Intelligence requires a Customer ID or Customer Name column in the dataset."
            ),
        }

    fin = _detect_financial_cols(df)
    sales_col = fin["sales"]
    profit_col = fin["profit"]
    order_col = _find_col(
        df,
        ("Order ID", "Transaction_ID", "Transaction ID", "Invoice ID", "Order"),
        ("order_id", "transaction_id", "invoice"),
    )
    seg_col = _find_col(df, ("Segment", "Customer Segment", "Tier"), ("segment",))

    agg_dict: dict[str, Any] = {}
    if order_col and order_col != cust_col:
        agg_dict["Orders"] = (order_col, "nunique")
    else:
        agg_dict["Orders"] = (cust_col, "count")

    if sales_col:
        agg_dict["Total_Sales"] = (sales_col, "sum")
    if profit_col:
        agg_dict["Total_Profit"] = (profit_col, "sum")

    cust_df = df.groupby(cust_col, dropna=True).agg(**agg_dict).reset_index()
    total_customers = len(cust_df)
    repeat_customers = int((cust_df["Orders"] > 1).sum())
    repeat_rate = (repeat_customers / total_customers * 100.0) if total_customers > 0 else 0.0

    sort_col = "Total_Sales" if "Total_Sales" in cust_df.columns else "Orders"
    top_customers_df = cust_df.sort_values(sort_col, ascending=False).head(10).reset_index(drop=True)
    low_customers_df = cust_df.sort_values(sort_col, ascending=True).head(10).reset_index(drop=True)

    segment_df = pd.DataFrame()
    if seg_col and seg_col in df.columns:
        seg_cols = [c for c in (sales_col, profit_col) if c]
        if seg_cols:
            segment_df = df.groupby(seg_col, dropna=False)[seg_cols].sum().reset_index()
            segment_df["Customers"] = df.groupby(seg_col, dropna=False)[cust_col].nunique().values

    fig = px.bar(
        top_customers_df,
        x=cust_col,
        y=sort_col,
        title=f"Top High-Value Customers (by {sort_col})",
        color=sort_col,
        color_continuous_scale="Blues",
    )

    avg_val = float(cust_df[sort_col].mean()) if not cust_df.empty else 0.0
    top_name = str(top_customers_df.iloc[0][cust_col]) if not top_customers_df.empty else "-"

    if lang == "en":
        explanation = (
            f"Out of {total_customers:,} unique customers, {repeat_customers:,} ({repeat_rate:.1f}%) are repeat buyers. "
            f"Top customer is {top_name} (avg value per customer: {_fmt_money(avg_val)})."
        )
    else:
        explanation = (
            f"Kul {total_customers:,} customers mein se {repeat_customers:,} ({repeat_rate:.1f}%) baar-baar kharidari karne wale (repeat) customers hain. "
            f"Sab se bare customer {top_name} hain."
        )

    return {
        "supported": True,
        "cust_col": cust_col,
        "total_customers": total_customers,
        "repeat_customers": repeat_customers,
        "repeat_rate_pct": round(repeat_rate, 1),
        "avg_customer_value": round(avg_val, 2),
        "top_customers_df": top_customers_df,
        "low_customers_df": low_customers_df,
        "segment_df": segment_df,
        "figure": fig,
        "explanation": explanation,
    }


# ---------------------------------------------------------------------------
# 5. SMART INVENTORY ALERTS
# ---------------------------------------------------------------------------

def check_inventory_alerts(
    df: pd.DataFrame,
    low_stock_threshold: int = 10,
    lang: str = "roman_ur",
) -> dict[str, Any]:
    """Identify low-stock products and high-demand products from actual inventory/quantity columns."""
    prod_col = _find_col(df, ("Product Name", "Product", "Item", "SKU", "Sub-Category"), ("product", "item", "sku"))
    fin = _detect_financial_cols(df)
    stock_col = fin["stock"]
    qty_col = fin["quantity"]

    if not prod_col or (not stock_col and not qty_col):
        return {
            "supported": False,
            "reason": (
                "Inventory alerts ke liye Product aur Stock/Quantity column hona zaroori hai."
                if lang != "en"
                else "Smart Inventory Alerts require a Product column and a Stock or Quantity column."
            ),
        }

    low_stock_df = pd.DataFrame()
    high_demand_df = pd.DataFrame()

    if stock_col:
        # Take latest stock level per product (or mean if multiple rows)
        stock_summary = (
            df.groupby(prod_col, dropna=True)[stock_col]
            .min()
            .reset_index()
            .rename(columns={stock_col: "Current_Stock"})
        )
        low_stock_df = (
            stock_summary[stock_summary["Current_Stock"] <= low_stock_threshold]
            .sort_values("Current_Stock", ascending=True)
            .head(15)
            .reset_index(drop=True)
        )

    if qty_col:
        demand_summary = (
            df.groupby(prod_col, dropna=True)[qty_col]
            .sum()
            .reset_index()
            .rename(columns={qty_col: "Units_Sold"})
            .sort_values("Units_Sold", ascending=False)
        )
        high_demand_df = demand_summary.head(10).reset_index(drop=True)

    fig: go.Figure | None = None
    if not low_stock_df.empty:
        fig = go.Figure(
            go.Bar(
                x=low_stock_df["Current_Stock"],
                y=low_stock_df[prod_col].astype(str),
                orientation="h",
                marker_color="#ef4444",
                name="Low Stock",
            )
        )
        fig.update_layout(title="Low-Stock Product Alerts", xaxis_title="Remaining Stock", yaxis_title=prod_col)
    elif not high_demand_df.empty:
        fig = go.Figure(
            go.Bar(
                x=high_demand_df["Units_Sold"],
                y=high_demand_df[prod_col].astype(str),
                orientation="h",
                marker_color="#38bdf8",
                name="Units Sold",
            )
        )
        fig.update_layout(title="Top High-Demand Products", xaxis_title="Total Units Sold", yaxis_title=prod_col)

    top_demand_name = str(high_demand_df.iloc[0][prod_col]) if not high_demand_df.empty else "-"
    n_low = len(low_stock_df)

    if lang == "en":
        parts = []
        if stock_col:
            parts.append(f"{n_low} product(s) are at or below {low_stock_threshold} units in stock.")
        if not high_demand_df.empty:
            parts.append(f"Highest-demand product is {top_demand_name} ({_fmt_money(float(high_demand_df.iloc[0]['Units_Sold']))} units).")
        explanation = " ".join(parts)
    else:
        parts = []
        if stock_col:
            parts.append(f"{n_low} products ka stock kam hai ({low_stock_threshold} units ya us se kam).")
        if not high_demand_df.empty:
            parts.append(f"Sab se zyada demand {top_demand_name} ki hai ({_fmt_money(float(high_demand_df.iloc[0]['Units_Sold']))} units bik chuke hain).")
        explanation = " ".join(parts)

    return {
        "supported": True,
        "has_stock_col": stock_col is not None,
        "has_qty_col": qty_col is not None,
        "low_stock_df": low_stock_df,
        "high_demand_df": high_demand_df,
        "figure": fig,
        "explanation": explanation,
    }


# ---------------------------------------------------------------------------
# 6. AUTOMATIC PDF BUSINESS REPORTS (DAILY, WEEKLY, MONTHLY)
# ---------------------------------------------------------------------------

def generate_business_pdf_report(
    df: pd.DataFrame,
    dataset_name: str = "dataset.csv",
    period: str = "monthly",
    date_columns: list[str] | None = None,
    lang: str = "roman_ur",
) -> tuple[bytes, Path]:
    """Generate a professional daily, weekly, or monthly PDF business report."""
    period_clean = period.lower().strip()
    if period_clean not in ("daily", "weekly", "monthly"):
        period_clean = "monthly"

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = REPORTS_DIR / f"InsightIQ_{period_clean}_report_{ts}.pdf"

    from src.report_builder import build_report_pdf

    period_map = {"daily": "7d", "weekly": "7d", "monthly": "monthly"}
    pdf_bytes = build_report_pdf(
        df,
        dataset_name=dataset_name,
        date_columns=date_columns,
        period=period_map.get(period_clean, "30d"),
        lang=lang,
    )
    out_path.write_bytes(pdf_bytes)
    return pdf_bytes, out_path
