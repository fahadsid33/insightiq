"""Feature 1 (Batch 3A): What-If Simulator for InsightIQ.

Fits simple linear regressions on the uploaded dataset (quantity vs discount,
per-unit profit vs discount) and simulates the effect of moving discounts,
prices, and volumes. All arithmetic is done in pandas/numpy/scikit-learn; the
module never calls an LLM and never sends data anywhere.

Every result is labelled as an estimate and carries the model R-squared so the
UI can warn when a fit is too weak to trust.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy import stats

from src.analytics import _detect_financial_cols, _find_col

_R2_WEAK_THRESHOLD = 0.1


class _LinearFit:
    """Lightweight linear fit container (y = slope * x + intercept)."""

    def __init__(self, slope: float, intercept: float) -> None:
        self.slope = float(slope)
        self.intercept = float(intercept)

    def predict_scalar(self, x_val: float) -> float:
        return self.slope * float(x_val) + self.intercept


def _detect_discount_col(df: pd.DataFrame) -> str | None:
    numeric_cols = {c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])}
    col = _find_col(df, ("Discount", "Discount_Pct", "Discount %", "Disc"), ("discount",))
    return col if col in numeric_cols else None


def _detect_price_col(df: pd.DataFrame, sales_col: str | None, qty_col: str | None) -> str | None:
    numeric_cols = {c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])}
    col = _find_col(
        df,
        ("Unit_Price_EUR", "Unit Price", "Price", "UnitPrice", "Sales_Price", "Sale Price"),
        ("unit_price", "price"),
    )
    if col in numeric_cols:
        return col
    # Derive an effective unit price from sales / quantity when possible.
    if sales_col and qty_col and sales_col != qty_col:
        derived = df[sales_col] / df[qty_col].replace(0, np.nan)
        if derived.notna().sum() >= 10:
            return f"__derived_price__:{sales_col}:{qty_col}"
    return None


def _fit_linear(x: pd.Series, y: pd.Series) -> tuple[_LinearFit | None, float]:
    """Fit y ~ x on rows where both are valid; return (model, r_squared)."""
    mask = x.notna() & y.notna()
    if int(mask.sum()) < 10:
        return None, 0.0
    x_vals = x[mask].to_numpy(dtype=float)
    y_vals = y[mask].to_numpy(dtype=float)
    if float(np.std(x_vals)) == 0.0 or float(np.std(y_vals)) == 0.0:
        return None, 0.0
    try:
        from sklearn.linear_model import LinearRegression

        sk_model = LinearRegression().fit(x_vals.reshape(-1, 1), y_vals)
        r2 = float(sk_model.score(x_vals.reshape(-1, 1), y_vals))
        return _LinearFit(float(sk_model.coef_[0]), float(sk_model.intercept_)), r2
    except Exception:
        res = stats.linregress(x_vals, y_vals)
        r2 = float(res.rvalue ** 2) if not np.isnan(res.rvalue) else 0.0
        return _LinearFit(float(res.slope), float(res.intercept)), r2


def simulate_what_if(
    df: pd.DataFrame,
    *,
    discount_delta_pct: float = 0.0,
    price_delta_pct: float = 0.0,
    volume_delta_pct: float = 0.0,
    lang: str = "en",
) -> dict[str, Any]:
    """Simulate baseline vs scenario revenue/profit using fitted linear models.

    `discount_delta_pct`, `price_delta_pct` and `volume_delta_pct` are percent
    changes in the -50..+50 range (values outside are clamped).
    """
    if df.empty or df.shape[1] < 2:
        return {
            "supported": False,
            "reason": (
                "Dataset is too small or empty for the What-If Simulator."
                if lang == "en"
                else "What-If Simulator ke liye dataset mein kaafi rows nahi hain."
            ),
        }

    fin = _detect_financial_cols(df)
    sales_col = fin["sales"]
    profit_col = fin["profit"]
    qty_col = fin["quantity"]
    discount_col = _detect_discount_col(df)
    price_col = _detect_price_col(df, sales_col, qty_col)

    if not sales_col and not profit_col:
        return {
            "supported": False,
            "reason": (
                "What-If Simulator needs a sales/revenue or profit column, which was not found in this dataset."
                if lang == "en"
                else "What-If Simulator ko sales ya profit column chahiye, jo is dataset mein nahi mila."
            ),
        }

    discount_delta_pct = float(np.clip(discount_delta_pct, -50.0, 50.0))
    price_delta_pct = float(np.clip(price_delta_pct, -50.0, 50.0))
    volume_delta_pct = float(np.clip(volume_delta_pct, -50.0, 50.0))

    work = df.copy()
    if sales_col:
        work[sales_col] = pd.to_numeric(work[sales_col], errors="coerce")
    if profit_col:
        work[profit_col] = pd.to_numeric(work[profit_col], errors="coerce")
    if qty_col:
        work[qty_col] = pd.to_numeric(work[qty_col], errors="coerce")

    # --- Build modelling frame ---
    rows = pd.DataFrame(index=work.index)
    if sales_col:
        rows["sales"] = work[sales_col]
    if profit_col:
        rows["profit"] = work[profit_col]
    if qty_col:
        rows["qty"] = work[qty_col]
    if discount_col:
        rows["discount"] = pd.to_numeric(work[discount_col], errors="coerce")
    else:
        rows["discount"] = np.nan
    if price_col and price_col.startswith("__derived_price__:"):
        _, s_c, q_c = price_col.split(":")
        rows["price"] = (pd.to_numeric(work[s_c], errors="coerce") / pd.to_numeric(work[q_c], errors="coerce").replace(0, np.nan))
    elif price_col:
        rows["price"] = pd.to_numeric(work[price_col], errors="coerce")
    else:
        rows["price"] = np.nan

    # Per-unit views used by the regressions.
    rows["unit_profit"] = rows["profit"] / rows["qty"].replace(0, np.nan) if "profit" in rows and "qty" in rows else np.nan
    if rows["unit_profit"].isna().all() and "profit" in rows:
        rows["unit_profit"] = rows["profit"]

    fit_df = rows.dropna(subset=["discount"])
    qty_model, qty_r2 = (None, 0.0)
    margin_model, margin_r2 = (None, 0.0)
    if not fit_df.empty:
        if "qty" in rows:
            qty_model, qty_r2 = _fit_linear(fit_df["discount"], fit_df["qty"])
        margin_model, margin_r2 = _fit_linear(fit_df["discount"], fit_df["unit_profit"])

    # --- Baseline totals (pandas only) ---
    baseline_revenue = float(rows["sales"].sum()) if "sales" in rows else 0.0
    baseline_profit = float(rows["profit"].sum()) if "profit" in rows else 0.0
    baseline_qty = float(rows["qty"].sum()) if "qty" in rows else 0.0

    # --- Scenario ---
    has_discount = bool(discount_col and rows["discount"].notna().any())
    base_discount = float(rows["discount"].mean()) if has_discount else 0.0
    max_discount = float(rows["discount"].max()) if has_discount else 0.0
    is_fraction_disc = max_discount <= 1.0
    if base_discount > 0.0:
        new_discount = base_discount * (1.0 + discount_delta_pct / 100.0)
    else:
        new_discount = (discount_delta_pct / 100.0) if is_fraction_disc else discount_delta_pct
    new_discount = float(np.clip(new_discount, 0.0, 1.0 if is_fraction_disc else 100.0))

    # Quantity response: model-predicted ratio, scaled by the manual volume slider.
    qty_ratio = 1.0 + volume_delta_pct / 100.0
    qty_model_used = False
    if qty_model is not None and discount_delta_pct != 0.0:
        pred_old = qty_model.predict_scalar(base_discount)
        pred_new = qty_model.predict_scalar(new_discount)
        if abs(pred_old) > 1e-9:
            qty_ratio = qty_ratio * max(pred_new / pred_old, 0.0)
            qty_model_used = True
    qty_ratio = max(qty_ratio, 0.0)

    price_ratio = 1.0 + price_delta_pct / 100.0

    has_qty = "qty" in rows and rows["qty"].notna().any()
    base_qty_series = rows["qty"].fillna(1.0) if has_qty else pd.Series(1.0, index=rows.index)
    sim_qty = base_qty_series * qty_ratio

    has_price = "price" in rows and rows["price"].notna().any()
    if has_price:
        unit_price = rows["price"].fillna(rows["price"].median())
    elif "sales" in rows and has_qty:
        unit_price = (rows["sales"] / rows["qty"].replace(0, np.nan)).fillna(0.0)
    else:
        unit_price = pd.Series(1.0, index=rows.index)
    sim_unit_price = unit_price * price_ratio

    if "sales" in rows:
        sim_revenue = float((rows["sales"].fillna(0.0) * qty_ratio * price_ratio).sum())
    else:
        sim_revenue = float((sim_qty * sim_unit_price).sum())

    # Profit response: adjust baseline per-unit profit by fitted discount effect + price delta.
    if "profit" in rows:
        base_unit_profit = rows["profit"].fillna(0.0) / base_qty_series.replace(0, 1.0)
        margin_delta = 0.0
        if margin_model is not None and discount_delta_pct != 0.0:
            margin_delta = margin_model.predict_scalar(new_discount) - margin_model.predict_scalar(base_discount)
        if has_price or ("sales" in rows and has_qty):
            price_profit_delta = sim_unit_price - unit_price
            sim_unit_profit = base_unit_profit + margin_delta + price_profit_delta
            sim_profit = float((sim_qty * sim_unit_profit).sum())
        elif "sales" in rows:
            price_rev_delta = rows["sales"].fillna(0.0) * (price_ratio - 1.0)
            sim_profit = float(((rows["profit"].fillna(0.0) + margin_delta) * qty_ratio + price_rev_delta * qty_ratio).sum())
        else:
            sim_profit = float(((base_unit_profit + margin_delta) * sim_qty).sum())
    else:
        sim_profit = 0.0

    revenue_diff = sim_revenue - baseline_revenue
    profit_diff = sim_profit - baseline_profit
    revenue_diff_pct = (revenue_diff / abs(baseline_revenue) * 100.0) if baseline_revenue else 0.0
    profit_diff_pct = (profit_diff / abs(baseline_profit) * 100.0) if baseline_profit else 0.0

    weak_models = []
    if discount_col and qty_model is not None and qty_r2 < _R2_WEAK_THRESHOLD:
        weak_models.append({"model": "quantity_vs_discount", "r2": round(qty_r2, 4)})
    if discount_col and margin_model is not None and margin_r2 < _R2_WEAK_THRESHOLD:
        weak_models.append({"model": "unit_profit_vs_discount", "r2": round(margin_r2, 4)})

    weak_warning = None
    if weak_models:
        weak_warning = (
            "Warning: The linear model R² is low (< 0.1), so the discount relationship in this data is weak and this estimate has high uncertainty."
            if lang == "en"
            else "Khabardar: Linear model ka R² kam (< 0.1) hai, is liye discount ka asar is data mein kamzor hai aur yeh andaaza gair-yaqeeni ho sakta hai."
        )

    if lang == "en":
        assumptions = [
            "This is an ESTIMATE based on a linear fit; it assumes other factors stay the same.",
            (
                f"Quantity responds to discount via the fitted model (R² = {qty_r2:.3f})."
                if qty_model_used
                else "Quantity change comes only from the manual volume slider (no reliable discount model)."
            ),
            f"Prices are scaled by {price_delta_pct:+.1f}%; per-unit profit follows the fitted margin model (R² = {margin_r2:.3f}).",
            "Seasonality, stock limits and competitor reactions are not included.",
        ]
    else:
        assumptions = [
            "Yeh sirf andaazan (ESTIMATE) hai jo linear fit par mabni hai; baqi cheezein isi tarah rehti hain.",
            (
                f"Discount ke asar se quantity fitted model (R² = {qty_r2:.3f}) se aayi hai."
                if qty_model_used
                else "Quantity ki tabdili sirf manual volume slider se aayi hai."
            ),
            f"Prices {price_delta_pct:+.1f}% se badle gaye hain; unit profit fitted margin model (R² = {margin_r2:.3f}) se aaya hai.",
            "Seasonality, stock ki had aur muqabil (competitor) ka radd-e-amal shamil nahi hai.",
        ]

    fig = go.Figure(
        data=[
            go.Bar(name="Baseline", x=["Revenue", "Profit"], y=[baseline_revenue, baseline_profit], marker_color="#94a3b8"),
            go.Bar(
                name="Simulated (Est.)",
                x=["Revenue", "Profit"],
                y=[sim_revenue, sim_profit],
                marker_color="#38bdf8",
            ),
        ]
    )
    fig.update_layout(title="Baseline vs Simulated (Estimate)", barmode="group", yaxis_title="Amount")

    return {
        "supported": True,
        "is_estimate": True,
        "columns": {
            "sales": sales_col,
            "profit": profit_col,
            "discount": discount_col,
            "quantity": qty_col,
            "price": None if (price_col and price_col.startswith("__derived__")) else price_col,
            "price_derived": bool(price_col and price_col.startswith("__derived_price__:")),
        },
        "r2": {"quantity_vs_discount": round(qty_r2, 4), "unit_profit_vs_discount": round(margin_r2, 4)},
        "weak_models": weak_models,
        "weak_warning": weak_warning,
        "assumptions": assumptions,
        "baseline": {
            "revenue": round(baseline_revenue, 2),
            "profit": round(baseline_profit, 2),
            "quantity": round(baseline_qty, 2),
            "avg_discount": round(base_discount, 4),
        },
        "simulated": {
            "revenue": round(sim_revenue, 2),
            "profit": round(sim_profit, 2),
            "quantity": round(float(sim_qty.sum()), 2),
            "avg_discount": round(new_discount, 4),
            "discount_delta_pct": discount_delta_pct,
            "price_delta_pct": price_delta_pct,
            "volume_delta_pct": volume_delta_pct,
        },
        "delta": {
            "revenue": round(revenue_diff, 2),
            "revenue_pct": round(revenue_diff_pct, 2),
            "profit": round(profit_diff, 2),
            "profit_pct": round(profit_diff_pct, 2),
        },
        "figure": fig,
    }
