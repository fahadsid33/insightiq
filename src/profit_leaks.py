"""Feature 4: Profit Leak Finder module for InsightIQ.

Scans loss-making products, regions, customer segments, and discount levels
using pandas, quantifies total money lost, ranks the biggest leaks, and builds
a ranked Plotly chart.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go

from src.analytics import _detect_financial_cols, _find_col


def _bucket_discounts(series: pd.Series) -> pd.Series:
    """Group numeric discount values into readable percentage buckets."""
    nums = pd.to_numeric(series, errors="coerce").fillna(0.0)
    # Normalize fractional discounts (e.g. 0.15 -> 15%) if max <= 1.0
    if not nums.empty and nums.max() <= 1.0:
        nums = nums * 100.0
    bins = [-0.01, 0.01, 10.0, 20.0, 30.0, 1000.0]
    labels = ["0% (No Discount)", "1–10%", "11–20%", "21–30%", ">30%"]
    return pd.cut(nums, bins=bins, labels=labels).astype(str)


def find_profit_leaks(
    df: pd.DataFrame,
    *,
    top_n: int = 10,
    lang: str = "en",
) -> dict[str, Any]:
    """Identify and rank profit leaks across products, regions, segments, and discounts."""
    if df.empty:
        return {
            "supported": False,
            "reason": "Dataset is empty." if lang == "en" else "Dataset khali hai.",
        }

    fin = _detect_financial_cols(df)
    profit_col = fin["profit"]
    sales_col = fin["sales"]

    if not profit_col:
        return {
            "supported": False,
            "reason": (
                "Profit Leak Finder requires a numeric Profit column in the dataset."
                if lang == "en"
                else "Profit Leak Finder ke liye dataset mein Profit column hona zaroori hai."
            ),
        }

    work = df.copy()
    work[profit_col] = pd.to_numeric(work[profit_col], errors="coerce")
    work = work.dropna(subset=[profit_col])
    if work.empty:
        return {
            "supported": False,
            "reason": "No valid numeric profit values found." if lang == "en" else "Profit ke valid numbers nahi mile.",
        }

    if sales_col:
        work[sales_col] = pd.to_numeric(work[sales_col], errors="coerce").fillna(0.0)

    # Total money lost across all loss-making rows
    loss_rows = work[work[profit_col] < 0]
    total_money_lost = round(float(abs(loss_rows[profit_col].sum())), 2)
    loss_order_count = int(len(loss_rows))

    prod_col = _find_col(work, ("Product", "Product Name", "Item", "Sub-Category", "SKU"), ("product", "item", "sub_category"))
    reg_col = _find_col(work, ("Region", "Area", "City", "Zone", "Country", "Market"), ("region", "city", "area", "zone"))
    seg_col = _find_col(work, ("Customer_Segment", "Segment", "Customer Segment", "Loyalty_Tier", "Tier"), ("segment", "tier"))
    disc_col = _find_col(work, ("Discount_Rate", "Discount", "Discount_Pct", "Discount %"), ("discount",))

    dimensions: list[tuple[str, str]] = []
    if prod_col:
        dimensions.append(("Product", prod_col))
    if reg_col:
        dimensions.append(("Region", reg_col))
    if seg_col:
        dimensions.append(("Segment", seg_col))
    if disc_col:
        work["_Discount_Level"] = _bucket_discounts(work[disc_col])
        dimensions.append(("Discount Level", "_Discount_Level"))

    leak_rows: list[dict[str, Any]] = []
    breakdown_tables: dict[str, pd.DataFrame] = {}

    for dim_label, col_name in dimensions:
        # Aggregate both net profit and gross loss (sum of negative-profit rows) per group
        grouped = work.groupby(col_name, dropna=False).agg(
            Net_Profit=(profit_col, "sum"),
            Total_Loss=(profit_col, lambda s: float(abs(s[s < 0].sum()))),
            Loss_Orders=(profit_col, lambda s: int((s < 0).sum())),
            Total_Orders=(profit_col, "count"),
            Sales=(sales_col, "sum") if sales_col else (profit_col, "count"),
        ).reset_index()

        # Focus on groups with actual losses (either net negative OR negative-profit orders)
        leaking = grouped[(grouped["Net_Profit"] < 0) | (grouped["Total_Loss"] > 0)].copy()
        leaking["Leak_Amount"] = leaking.apply(
            lambda r: round(float(abs(r["Net_Profit"])) if r["Net_Profit"] < 0 else float(r["Total_Loss"]), 2),
            axis=1,
        )
        leaking = leaking[leaking["Leak_Amount"] > 0].sort_values("Leak_Amount", ascending=False)
        breakdown_tables[dim_label] = leaking.rename(columns={col_name: dim_label}).reset_index(drop=True)

        for _, row in leaking.head(top_n).iterrows():
            leak_rows.append(
                {
                    "Dimension": dim_label,
                    "Name": str(row[col_name]),
                    "Leak_Amount": round(float(row["Leak_Amount"]), 2),
                    "Net_Profit": round(float(row["Net_Profit"]), 2),
                    "Loss_Orders": int(row["Loss_Orders"]),
                    "Total_Orders": int(row["Total_Orders"]),
                    "Sales": round(float(row["Sales"]), 2) if sales_col else None,
                }
            )

    ranked_df = (
        pd.DataFrame(leak_rows)
        .sort_values("Leak_Amount", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
        if leak_rows
        else pd.DataFrame(columns=["Dimension", "Name", "Leak_Amount", "Net_Profit", "Loss_Orders", "Total_Orders", "Sales"])
    )

    fig = None
    if not ranked_df.empty:
        plot_df = ranked_df.iloc[::-1]
        labels = [f"{r['Dimension']}: {r['Name']}" for _, r in plot_df.iterrows()]
        fig = go.Figure(
            go.Bar(
                x=plot_df["Leak_Amount"],
                y=labels,
                orientation="h",
                marker_color="#ef4444",
                text=[f"-{v:,.2f}" for v in plot_df["Leak_Amount"]],
                textposition="outside",
            )
        )
        fig.update_layout(
            title="Top Profit Leaks Ranked by Loss Amount",
            xaxis_title="Money Lost",
            yaxis_title="Leak Source",
        )

    if ranked_df.empty and total_money_lost == 0:
        explanation = (
            "Great news! No loss-making transactions or profit leaks were found in this dataset."
            if lang == "en"
            else "Khushkhabri! Is dataset mein koi nuksan ya profit leak nahi mila."
        )
    else:
        top_row = ranked_df.iloc[0] if not ranked_df.empty else None
        if lang == "en":
            explanation = (
                f"Total money lost across {loss_order_count:,} loss-making orders: {total_money_lost:,.2f}."
            )
            if top_row is not None:
                explanation += (
                    f" Biggest leak: {top_row['Dimension']} '{top_row['Name']}' "
                    f"with {top_row['Leak_Amount']:,.2f} in losses ({top_row['Loss_Orders']:,} loss orders)."
                )
        else:
            explanation = (
                f"{loss_order_count:,} nuksan wale orders mein kul {total_money_lost:,.2f} ka nuksan hua hai."
            )
            if top_row is not None:
                explanation += (
                    f" Sab se bara leak {top_row['Dimension']} '{top_row['Name']}' hai "
                    f"jahan {top_row['Leak_Amount']:,.2f} ka nuksan hua ({top_row['Loss_Orders']:,} loss orders)."
                )

    return {
        "supported": True,
        "profit_col": profit_col,
        "total_money_lost": total_money_lost,
        "loss_order_count": loss_order_count,
        "ranked_leaks_df": ranked_df,
        "breakdowns": breakdown_tables,
        "figure": fig,
        "explanation": explanation,
    }
