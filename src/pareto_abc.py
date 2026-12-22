"""Feature 9: Pareto (80/20) and ABC Analysis module for InsightIQ.

Identifies which products or customers generate 80% of total revenue, assigns
A / B / C inventory-revenue classes, and builds the classic Pareto dual-axis chart.
All calculations are performed in pandas.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.analytics import _detect_financial_cols, _find_col


def compute_pareto_abc(
    df: pd.DataFrame,
    *,
    entity: str = "auto",
    lang: str = "en",
) -> dict[str, Any]:
    """Run Pareto (80/20) and ABC classification by product or customer."""
    if df.empty:
        return {
            "supported": False,
            "reason": "Dataset is empty." if lang == "en" else "Dataset khali hai.",
        }

    fin = _detect_financial_cols(df)
    sales_col = fin["sales"]
    if not sales_col:
        return {
            "supported": False,
            "reason": (
                "Pareto & ABC analysis requires a numeric Sales/Revenue column."
                if lang == "en"
                else "Pareto & ABC analysis ke liye Sales ya Revenue column hona zaroori hai."
            ),
        }

    prod_col = _find_col(df, ("Product", "Product Name", "Item", "Sub-Category", "SKU"), ("product", "item", "sub_category"))
    cust_col = _find_col(df, ("Customer Name", "Customer_Name", "Customer_ID", "Customer ID", "Customer"), ("customer", "client"))

    entity_key = (entity or "auto").strip().lower()
    if entity_key == "customer":
        group_col = cust_col or prod_col
        entity_label = "Customer"
    elif entity_key == "product":
        group_col = prod_col or cust_col
        entity_label = "Product"
    else:
        if prod_col:
            group_col = prod_col
            entity_label = "Product"
        else:
            group_col = cust_col
            entity_label = "Customer"

    if not group_col:
        return {
            "supported": False,
            "reason": (
                "No Product or Customer column found for Pareto analysis."
                if lang == "en"
                else "Pareto analysis ke liye Product ya Customer column nahi mila."
            ),
        }

    work = df[[group_col, sales_col]].copy()
    work[sales_col] = pd.to_numeric(work[sales_col], errors="coerce").fillna(0.0)
    grouped = (
        work.groupby(group_col, dropna=False)[sales_col]
        .sum()
        .reset_index()
        .rename(columns={group_col: entity_label, sales_col: "Revenue"})
    )
    grouped = grouped[grouped["Revenue"] > 0].sort_values("Revenue", ascending=False).reset_index(drop=True)

    if grouped.empty:
        return {
            "supported": False,
            "reason": (
                "No positive revenue records found for Pareto analysis."
                if lang == "en"
                else "Pareto analysis ke liye positive sales records nahi mile."
            ),
        }

    total_rev = float(grouped["Revenue"].sum())
    grouped["Revenue_Share_Pct"] = (grouped["Revenue"] / total_rev * 100.0).round(2)
    grouped["Cumulative_Pct"] = (grouped["Revenue"].cumsum() / total_rev * 100.0).round(2)

    # Assign ABC classes: A = top 80% cumulative revenue (at least 1st item), B = 80-95%, C = >95%
    classes: list[str] = []
    for idx, cum_pct in enumerate(grouped["Cumulative_Pct"]):
        if idx == 0 or cum_pct <= 80.0:
            classes.append("A")
        elif cum_pct <= 95.0:
            classes.append("B")
        else:
            classes.append("C")
    grouped["ABC_Class"] = classes

    total_items = len(grouped)
    a_df = grouped[grouped["ABC_Class"] == "A"]
    b_df = grouped[grouped["ABC_Class"] == "B"]
    c_df = grouped[grouped["ABC_Class"] == "C"]

    a_share_items = round(len(a_df) / total_items * 100.0, 1)
    a_share_rev = round(float(a_df["Revenue"].sum()) / total_rev * 100.0, 1)

    # Plot top 25 items so chart stays readable
    plot_df = grouped.head(25)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            x=plot_df[entity_label].astype(str),
            y=plot_df["Revenue"],
            name="Revenue",
            marker_color=[
                "#38bdf8" if cls == "A" else ("#a78bfa" if cls == "B" else "#64748b")
                for cls in plot_df["ABC_Class"]
            ],
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=plot_df[entity_label].astype(str),
            y=plot_df["Cumulative_Pct"],
            name="Cumulative %",
            mode="lines+markers",
            line=dict(color="#f59e0b", width=3),
        ),
        secondary_y=True,
    )
    fig.add_hline(y=80, line_dash="dash", line_color="#ef4444", secondary_y=True)
    fig.update_layout(
        title=f"Pareto (80/20) & ABC Analysis by {entity_label}",
        xaxis_title=entity_label,
    )
    fig.update_yaxes(title_text="Revenue", secondary_y=False)
    fig.update_yaxes(title_text="Cumulative %", range=[0, 105], secondary_y=True)

    if lang == "en":
        explanation = (
            f"Class A ({len(a_df)} of {total_items} {entity_label.lower()}s, {a_share_items}% of items) "
            f"generates {a_share_rev}% of total revenue ({float(a_df['Revenue'].sum()):,.2f}). "
            f"Class B: {len(b_df)} items | Class C: {len(c_df)} items."
        )
    else:
        explanation = (
            f"Class A ({total_items} mein se sirf {len(a_df)} {entity_label.lower()}s, yani {a_share_items}% items) "
            f"kul sales ka {a_share_rev}% ({float(a_df['Revenue'].sum()):,.2f}) generate karte hain. "
            f"Class B: {len(b_df)} items | Class C: {len(c_df)} items."
        )

    return {
        "supported": True,
        "entity": entity_label,
        "group_col": group_col,
        "total_items": total_items,
        "total_revenue": round(total_rev, 2),
        "class_counts": {"A": len(a_df), "B": len(b_df), "C": len(c_df)},
        "a_items_pct": a_share_items,
        "a_revenue_pct": a_share_rev,
        "pareto_df": grouped,
        "figure": fig,
        "explanation": explanation,
    }
