"""Feature 2: Period-over-Period KPI Cards module for InsightIQ.

Computes Revenue, Profit, Profit Margin (%), Orders, and Average Order Value (AOV)
with up/down arrows and percentage change versus the previous equal period.
All arithmetic is performed strictly in pandas/numpy (no LLM math).
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.analytics import _detect_date_col, _detect_financial_cols, _find_col


def _pct_delta(current: float, previous: float) -> tuple[float | None, str]:
    """Return (percent_change, arrow) comparing current period to previous period."""
    if previous == 0:
        return (None, "—")
    pct = ((current - previous) / abs(previous)) * 100.0
    arrow = "▲" if pct > 0 else ("▼" if pct < 0 else "—")
    return round(pct, 2), arrow


def _compute_period_metrics(
    df: pd.DataFrame,
    *,
    sales_col: str | None,
    profit_col: str | None,
    order_col: str | None,
) -> dict[str, float]:
    """Compute core financial KPIs for a single DataFrame slice using pandas."""
    revenue = float(pd.to_numeric(df[sales_col], errors="coerce").fillna(0.0).sum()) if sales_col else 0.0
    profit = float(pd.to_numeric(df[profit_col], errors="coerce").fillna(0.0).sum()) if profit_col else 0.0
    margin_pct = (profit / revenue * 100.0) if (sales_col and profit_col and revenue != 0.0) else 0.0
    orders = int(df[order_col].nunique()) if order_col else int(len(df))
    aov = (revenue / orders) if (sales_col and orders > 0) else 0.0
    return {
        "revenue": round(revenue, 2),
        "profit": round(profit, 2),
        "margin_pct": round(margin_pct, 2),
        "orders": orders,
        "aov": round(aov, 2),
    }


def compute_period_kpi_cards(
    df: pd.DataFrame,
    *,
    date_columns: list[str] | None = None,
    period: str = "30d",
    lang: str = "en",
) -> dict[str, Any]:
    """Compute KPI cards (Revenue, Profit, Margin, Orders, AOV) vs previous period.

    Supported `period` values:
    - "7d": last 7 days vs preceding 7 days
    - "14d": last 14 days vs preceding 14 days
    - "30d": last 30 days vs preceding 30 days (or half-split if < 60 days)
    - "90d": last 90 days vs preceding 90 days
    - "monthly": latest calendar month vs previous calendar month
    - "all": full dataset (no previous period comparison)
    """
    if df.empty:
        return {
            "supported": False,
            "reason": "Dataset is empty." if lang == "en" else "Dataset khali hai.",
        }

    fin = _detect_financial_cols(df)
    sales_col = fin["sales"]
    profit_col = fin["profit"]
    order_col = _find_col(
        df,
        ("Order ID", "Transaction_ID", "Transaction ID", "Invoice ID", "Order"),
        ("order_id", "transaction_id", "invoice"),
    )
    date_col = _detect_date_col(df, date_columns)

    if not sales_col and not profit_col:
        return {
            "supported": False,
            "reason": (
                "No numeric Sales or Profit column found in dataset."
                if lang == "en"
                else "Dataset mein Sales ya Profit ka numeric column nahi mila."
            ),
        }

    period_key = (period or "30d").strip().lower()
    curr_df = df
    prev_df = pd.DataFrame(columns=df.columns)
    current_label = "Full Dataset"
    previous_label = "No prior period"

    if date_col and period_key != "all":
        work = df.copy()
        work[date_col] = pd.to_datetime(work[date_col], errors="coerce")
        work = work.dropna(subset=[date_col])

        if not work.empty:
            max_dt = work[date_col].max()
            min_dt = work[date_col].min()

            if period_key == "monthly":
                months = sorted(work[date_col].dt.to_period("M").unique())
                if len(months) >= 2:
                    curr_m, prev_m = months[-1], months[-2]
                    curr_df = work[work[date_col].dt.to_period("M") == curr_m]
                    prev_df = work[work[date_col].dt.to_period("M") == prev_m]
                    current_label = str(curr_m)
                    previous_label = str(prev_m)
                else:
                    # Single month available: split month into second half vs first half
                    mid_dt = min_dt + (max_dt - min_dt) / 2
                    curr_df = work[work[date_col] > mid_dt]
                    prev_df = work[work[date_col] <= mid_dt]
                    current_label = f"{mid_dt.strftime('%Y-%m-%d')} to {max_dt.strftime('%Y-%m-%d')}"
                    previous_label = f"{min_dt.strftime('%Y-%m-%d')} to {mid_dt.strftime('%Y-%m-%d')}"
            else:
                days_map = {"7d": 7, "14d": 14, "30d": 30, "90d": 90}
                window_days = days_map.get(period_key, 30)
                total_span_days = max((max_dt - min_dt).days + 1, 1)

                # If the dataset spans fewer days than 2 * window_days, adaptively split in half
                if total_span_days < window_days * 2 and total_span_days >= 2:
                    half_days = max(total_span_days // 2, 1)
                    cutoff = max_dt - pd.Timedelta(days=half_days - 1)
                    prev_start = cutoff - pd.Timedelta(days=half_days)
                else:
                    cutoff = max_dt - pd.Timedelta(days=window_days - 1)
                    prev_start = cutoff - pd.Timedelta(days=window_days)

                curr_df = work[work[date_col] >= cutoff]
                prev_df = work[(work[date_col] >= prev_start) & (work[date_col] < cutoff)]
                current_label = f"{cutoff.strftime('%Y-%m-%d')} to {max_dt.strftime('%Y-%m-%d')}"
                previous_label = (
                    f"{prev_start.strftime('%Y-%m-%d')} to {(cutoff - pd.Timedelta(days=1)).strftime('%Y-%m-%d')}"
                )

    curr_metrics = _compute_period_metrics(curr_df, sales_col=sales_col, profit_col=profit_col, order_col=order_col)
    has_prev = not prev_df.empty
    prev_metrics = (
        _compute_period_metrics(prev_df, sales_col=sales_col, profit_col=profit_col, order_col=order_col)
        if has_prev
        else {"revenue": 0.0, "profit": 0.0, "margin_pct": 0.0, "orders": 0, "aov": 0.0}
    )

    specs = [
        ("revenue", "Revenue", "Kul Sales", sales_col is not None, "currency"),
        ("profit", "Profit", "Kul Munafa", profit_col is not None, "currency"),
        ("margin_pct", "Profit Margin", "Munafa Margin", bool(sales_col and profit_col), "percent"),
        ("orders", "Orders", "Kul Orders", True, "int"),
        ("aov", "Avg Order Value", "Ausat Order Value", sales_col is not None, "currency"),
    ]

    cards: list[dict[str, Any]] = []
    for key, label_en, label_ur, available, fmt in specs:
        val = curr_metrics[key]
        prev_val = prev_metrics[key] if has_prev else None
        if has_prev and available and prev_val is not None:
            if key == "margin_pct":
                # Margin change in percentage points, plus relative arrow
                diff = round(float(val) - float(prev_val), 2)
                arrow = "▲" if diff > 0 else ("▼" if diff < 0 else "—")
                pct_change: float | None = diff
            else:
                pct_change, arrow = _pct_delta(float(val), float(prev_val))
        else:
            pct_change, arrow = None, "—"

        cards.append(
            {
                "key": key,
                "label": label_en if lang == "en" else label_ur,
                "value": val,
                "previous_value": prev_val,
                "pct_change": pct_change,
                "arrow": arrow,
                "format": fmt,
                "available": available,
                "is_percentage_points": key == "margin_pct",
            }
        )

    if lang == "en":
        summary = (
            f"Period ({current_label}) vs ({previous_label}): "
            f"Revenue {curr_metrics['revenue']:,.2f}, Profit {curr_metrics['profit']:,.2f}, "
            f"Margin {curr_metrics['margin_pct']:.1f}%, Orders {curr_metrics['orders']:,}, "
            f"AOV {curr_metrics['aov']:,.2f}."
        )
    else:
        summary = (
            f"Muddat ({current_label}) banam ({previous_label}): "
            f"Sales {curr_metrics['revenue']:,.2f}, Munafa {curr_metrics['profit']:,.2f}, "
            f"Margin {curr_metrics['margin_pct']:.1f}%, Orders {curr_metrics['orders']:,}, "
            f"AOV {curr_metrics['aov']:,.2f}."
        )

    return {
        "supported": True,
        "period": period_key,
        "current_period_label": current_label,
        "previous_period_label": previous_label,
        "has_previous_period": has_prev,
        "sales_col": sales_col,
        "profit_col": profit_col,
        "order_col": order_col,
        "date_col": date_col,
        "cards": cards,
        "summary": summary,
    }
