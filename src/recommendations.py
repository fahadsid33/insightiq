"""Batch 3A: Data-Driven Recommended Actions module for InsightIQ.

Generates concrete "what to do next" recommendations with estimated money
impact computed strictly by pandas. Every impact is explicitly labeled as an
estimate with stated assumptions.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.analytics import _detect_financial_cols, _find_col


def generate_recommendations(
    df: pd.DataFrame,
    *,
    lang: str = "en",
) -> dict[str, Any]:
    """Compute actionable business recommendations with pandas-estimated money impact."""
    if df.empty:
        return {
            "supported": False,
            "reason": "Dataset is empty." if lang == "en" else "Dataset khali hai.",
            "recommendations": [],
        }

    fin = _detect_financial_cols(df)
    sales_col = fin["sales"]
    profit_col = fin["profit"]
    disc_col = _find_col(df, ("Discount_Rate", "Discount", "Discount_Pct", "Discount %"), ("discount",))
    prod_col = _find_col(df, ("Product", "Product Name", "Item", "Sub-Category"), ("product", "item"))
    reg_col = _find_col(df, ("Region", "City", "Area", "Zone", "Market"), ("region", "city", "area"))

    if not sales_col and not profit_col:
        return {
            "supported": False,
            "reason": (
                "Need numeric Sales or Profit columns to estimate recommendations."
                if lang == "en"
                else "Sifarishat ke liye Sales ya Profit numeric column zaroori hai."
            ),
            "recommendations": [],
        }

    work = df.copy()
    if sales_col:
        work[sales_col] = pd.to_numeric(work[sales_col], errors="coerce").fillna(0.0)
    if profit_col:
        work[profit_col] = pd.to_numeric(work[profit_col], errors="coerce").fillna(0.0)

    recommendations: list[dict[str, Any]] = []

    # 1. High discounts on loss-making orders
    if disc_col and profit_col:
        disc_vals = pd.to_numeric(work[disc_col], errors="coerce").fillna(0.0)
        threshold = 0.30 if (not disc_vals.empty and float(disc_vals.max()) <= 1.0) else 30.0
        high_disc_loss = work[(disc_vals >= threshold) & (work[profit_col] < 0)]
        if not high_disc_loss.empty:
            saved = round(float(abs(high_disc_loss[profit_col].sum())), 2)
            recommendations.append(
                {
                    "title": "Cap High Discounts on Loss Orders" if lang == "en" else "Zyada Discount Par Had Lagayein",
                    "action": (
                        f"Cap or remove discounts >= 30% on {len(high_disc_loss):,} loss-making order(s)."
                        if lang == "en"
                        else f"{len(high_disc_loss):,} nuksan wale orders par 30% ya us se zyada discount kam/khatam karein."
                    ),
                    "estimated_impact": saved,
                    "impact_label": f"+{saved:,.2f} profit [Estimate]",
                    "is_estimate": True,
                    "assumption": (
                        "Assumes removing >=30% discounts eliminates those recorded losses without losing order volume."
                        if lang == "en"
                        else "Farz kiya gaya hai ke >=30% discount hatane se yeh nuksan khatam ho jayega aur sales barqarar rahengi."
                    ),
                }
            )

    # 2. Top loss-making product pricing/cost review
    if prod_col and profit_col:
        by_prod = work.groupby(prod_col)[profit_col].sum().sort_values()
        if not by_prod.empty and float(by_prod.iloc[0]) < 0:
            worst_prod = str(by_prod.index[0])
            prod_loss = float(abs(by_prod.iloc[0]))
            est_recovery = round(prod_loss * 0.5, 2)
            recommendations.append(
                {
                    "title": f"Review Pricing: {worst_prod}" if lang == "en" else f"Qeemat Review Karein: {worst_prod}",
                    "action": (
                        f"Audit unit cost and pricing for '{worst_prod}' (currently losing {prod_loss:,.2f})."
                        if lang == "en"
                        else f"'{worst_prod}' ki lagat aur qeemat check karein (mojooda nuksan {prod_loss:,.2f})."
                    ),
                    "estimated_impact": est_recovery,
                    "impact_label": f"+{est_recovery:,.2f} profit [Estimate]",
                    "is_estimate": True,
                    "assumption": (
                        "Assumes recovering 50% of the product's net loss via repricing or supplier cost reduction."
                        if lang == "en"
                        else "Farz kiya gaya hai ke qeemat ya lagat theek karne se 50% nuksan wapas aa jayega."
                    ),
                }
            )

    # 3. Weakest region uplift
    if reg_col and sales_col:
        by_reg = work.groupby(reg_col)[sales_col].sum().sort_values()
        if len(by_reg) >= 2:
            weak_reg = str(by_reg.index[0])
            weak_sales = float(by_reg.iloc[0])
            uplift = round(weak_sales * 0.10, 2)
            recommendations.append(
                {
                    "title": f"Grow Weakest Region: {weak_reg}" if lang == "en" else f"Kamzor Region Barhayein: {weak_reg}",
                    "action": (
                        f"Run targeted promotions in '{weak_reg}' (lowest revenue region at {weak_sales:,.2f})."
                        if lang == "en"
                        else f"'{weak_reg}' mein khas marketing karein (sab se kam sales {weak_sales:,.2f})."
                    ),
                    "estimated_impact": uplift,
                    "impact_label": f"+{uplift:,.2f} revenue [Estimate]",
                    "is_estimate": True,
                    "assumption": (
                        "Assumes a conservative 10% revenue uplift in the lowest-performing region."
                        if lang == "en"
                        else "Farz kiya gaya hai ke sab se kamzor region mein sales 10% barhengi."
                    ),
                }
            )

    # 4. General Class-A top-product push
    if sales_col and prod_col and len(recommendations) < 3:
        by_prod_s = work.groupby(prod_col)[sales_col].sum().sort_values(ascending=False)
        if not by_prod_s.empty:
            top_p = str(by_prod_s.index[0])
            top_s = float(by_prod_s.iloc[0])
            uplift_p = round(top_s * 0.05, 2)
            recommendations.append(
                {
                    "title": f"Protect Top Seller: {top_p}" if lang == "en" else f"Top Product Stock Rakhein: {top_p}",
                    "action": (
                        f"Keep '{top_p}' fully stocked and featured (current revenue {top_s:,.2f})."
                        if lang == "en"
                        else f"'{top_p}' ka stock hamesha poora rakhein (mojooda sales {top_s:,.2f})."
                    ),
                    "estimated_impact": uplift_p,
                    "impact_label": f"+{uplift_p:,.2f} revenue [Estimate]",
                    "is_estimate": True,
                    "assumption": (
                        "Assumes a 5% sales lift from preventing stockouts and featuring the top product."
                        if lang == "en"
                        else "Farz kiya gaya hai ke stockout na hone se 5% izafi sales hongi."
                    ),
                }
            )

    return {
        "supported": True,
        "is_estimate": True,
        "count": len(recommendations),
        "recommendations": recommendations,
    }
