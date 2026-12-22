"""30 curated Superstore evaluation questions with deterministic pandas ground truth."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import pandas as pd


@dataclass(frozen=True)
class EvalCase:
    """Single evaluation benchmark case."""

    id: int
    category: str
    question: str
    ground_truth_fn: Callable[[pd.DataFrame], Any]
    answer_type: str = "number"  # number | string | table | root_cause


def build_eval_cases() -> list[EvalCase]:
    """Return 30 evaluation questions grounded in the Superstore CSV schema."""
    return [
        # --- Scalar aggregations (1-8) ---
        EvalCase(1, "scalar", "What are the total sales across the entire dataset?", lambda df: float(df["Sales"].sum())),
        EvalCase(2, "scalar", "What is the total profit across all orders?", lambda df: float(df["Profit"].sum())),
        EvalCase(3, "scalar", "How many total rows/line items are in the dataset?", lambda df: int(len(df))),
        EvalCase(4, "scalar", "How many unique orders are in the dataset?", lambda df: int(df["Order ID"].nunique())),
        EvalCase(5, "scalar", "How many unique customers are in the dataset?", lambda df: int(df["Customer ID"].nunique())),
        EvalCase(6, "scalar", "What is the total quantity of units sold?", lambda df: int(df["Quantity"].sum())),
        EvalCase(7, "scalar", "What is the average discount across all line items?", lambda df: float(df["Discount"].mean())),
        EvalCase(
            8,
            "scalar",
            "What is the overall profit margin percentage (total profit divided by total sales times 100)?",
            lambda df: float(df["Profit"].sum() / df["Sales"].sum() * 100.0),
        ),
        # --- Filtered aggregations (9-15) ---
        EvalCase(
            9,
            "filtered",
            "What are the total sales in the West region?",
            lambda df: float(df.loc[df["Region"] == "West", "Sales"].sum()),
        ),
        EvalCase(
            10,
            "filtered",
            "What is the total profit for the Technology category?",
            lambda df: float(df.loc[df["Category"] == "Technology", "Profit"].sum()),
        ),
        EvalCase(
            11,
            "filtered",
            "What are the total sales in the Consumer segment?",
            lambda df: float(df.loc[df["Segment"] == "Consumer", "Sales"].sum()),
        ),
        EvalCase(
            12,
            "filtered",
            "What are the total sales in California?",
            lambda df: float(df.loc[df["State"] == "California", "Sales"].sum()),
        ),
        EvalCase(
            13,
            "filtered",
            "How many orders were shipped using Same Day ship mode?",
            lambda df: int(df.loc[df["Ship Mode"] == "Same Day", "Order ID"].nunique()),
        ),
        EvalCase(
            14,
            "filtered",
            "What is the total profit in the Furniture category?",
            lambda df: float(df.loc[df["Category"] == "Furniture", "Profit"].sum()),
        ),
        EvalCase(
            15,
            "filtered",
            "How many line items had a discount greater than 0.2?",
            lambda df: int((df["Discount"] > 0.2).sum()),
        ),
        # --- Groupby & Top-K rankings (16-23) ---
        EvalCase(
            16,
            "groupby",
            "Which region has the highest total sales?",
            lambda df: str(df.groupby("Region")["Sales"].sum().idxmax()),
            answer_type="string",
        ),
        EvalCase(
            17,
            "groupby",
            "Which category has the highest total profit?",
            lambda df: str(df.groupby("Category")["Profit"].sum().idxmax()),
            answer_type="string",
        ),
        EvalCase(
            18,
            "groupby",
            "Which sub-category has the lowest (worst) total profit?",
            lambda df: str(df.groupby("Sub-Category")["Profit"].sum().idxmin()),
            answer_type="string",
        ),
        EvalCase(
            19,
            "groupby",
            "Which state has the highest total sales?",
            lambda df: str(df.groupby("State")["Sales"].sum().idxmax()),
            answer_type="string",
        ),
        EvalCase(
            20,
            "groupby",
            "Which city has the highest total sales?",
            lambda df: str(df.groupby("City")["Sales"].sum().idxmax()),
            answer_type="string",
        ),
        EvalCase(
            21,
            "groupby",
            "Which customer segment generates the highest total sales?",
            lambda df: str(df.groupby("Segment")["Sales"].sum().idxmax()),
            answer_type="string",
        ),
        EvalCase(
            22,
            "groupby",
            "Which ship mode is used for the most unique orders?",
            lambda df: str(df.groupby("Ship Mode")["Order ID"].nunique().idxmax()),
            answer_type="string",
        ),
        EvalCase(
            23,
            "groupby",
            "Which sub-category has the highest total sales?",
            lambda df: str(df.groupby("Sub-Category")["Sales"].sum().idxmax()),
            answer_type="string",
        ),
        # --- Time-series questions (24-26) ---
        EvalCase(
            24,
            "timeseries",
            "Which year had the highest total sales?",
            lambda df: int(df.groupby(df["Order Date"].dt.year)["Sales"].sum().idxmax()),
        ),
        EvalCase(
            25,
            "timeseries",
            "Which year had the highest total profit?",
            lambda df: int(df.groupby(df["Order Date"].dt.year)["Profit"].sum().idxmax()),
        ),
        EvalCase(
            26,
            "timeseries",
            "What are the total sales in the latest year in the dataset?",
            lambda df: float(df.loc[df["Order Date"].dt.year == df["Order Date"].dt.year.max(), "Sales"].sum()),
        ),
        # --- Roman Urdu questions (27-28) ---
        EvalCase(
            27,
            "roman_urdu",
            "Sab se zyada sales kis region mein hui?",
            lambda df: str(df.groupby("Region")["Sales"].sum().idxmax()),
            answer_type="string",
        ),
        EvalCase(
            28,
            "roman_urdu",
            "Office Supplies category ki total sales kitni hai?",
            lambda df: float(df.loc[df["Category"] == "Office Supplies", "Sales"].sum()),
        ),
        # --- Root-cause deterministic questions (29-30) ---
        EvalCase(
            29,
            "root_cause",
            "Why did sales change in the latest month compared to the previous month?",
            lambda df: _latest_month_pct_change(df, "Sales"),
            answer_type="root_cause",
        ),
        EvalCase(
            30,
            "root_cause",
            "Why did profit change in the latest month compared to the previous month?",
            lambda df: _latest_month_pct_change(df, "Profit"),
            answer_type="root_cause",
        ),
        # --- Batch 2: Forecast questions (31-32) ---
        EvalCase(
            31,
            "forecast",
            "What is the average monthly sales total across the dataset?",
            lambda df: float(df.set_index("Order Date")["Sales"].resample("ME").sum().mean()),
        ),
        EvalCase(
            32,
            "forecast",
            "What are the total sales in the last 6 months of the dataset?",
            lambda df: float(df.set_index("Order Date")["Sales"].resample("ME").sum().iloc[-6:].sum()),
        ),
        # --- Batch 2: Segmentation questions (33-34) ---
        EvalCase(
            33,
            "segmentation",
            "What is the total sales of the single highest-spending customer?",
            lambda df: float(df.groupby("Customer ID")["Sales"].sum().max()),
        ),
        EvalCase(
            34,
            "segmentation",
            "How many customers have total sales above the average customer total sales?",
            lambda df: int((df.groupby("Customer ID")["Sales"].sum() > df.groupby("Customer ID")["Sales"].sum().mean()).sum()),
        ),
        # --- Batch 2: Auto Insights questions (35-36) ---
        EvalCase(
            35,
            "auto_insights",
            "Which month of the year (by month number) has the highest total sales?",
            lambda df: int(df.groupby(df["Order Date"].dt.month)["Sales"].sum().idxmax()),
        ),
        EvalCase(
            36,
            "auto_insights",
            "What is the percentage gap between the best and worst region by total sales?",
            lambda df: float(
                (df.groupby("Region")["Sales"].sum().max() - df.groupby("Region")["Sales"].sum().min())
                / df.groupby("Region")["Sales"].sum().min()
                * 100.0
            ),
        ),
        # --- Batch 2: Trust layer questions (37-38) ---
        EvalCase(
            37,
            "trust",
            "What is the average sales per line item?",
            lambda df: float(df["Sales"].mean()),
        ),
        EvalCase(
            38,
            "trust",
            "What is the average profit per line item?",
            lambda df: float(df["Profit"].mean()),
        ),
    ]


def _latest_month_pct_change(df: pd.DataFrame, metric_col: str) -> float:
    periods = sorted(df["Order Date"].dropna().dt.to_period("M").astype(str).unique().tolist())
    p_prev, p_curr = periods[-2], periods[-1]
    s_prev = float(df.loc[df["Order Date"].dt.to_period("M").astype(str) == p_prev, metric_col].sum())
    s_curr = float(df.loc[df["Order Date"].dt.to_period("M").astype(str) == p_curr, metric_col].sum())
    return ((s_curr - s_prev) / s_prev * 100.0) if s_prev != 0 else 0.0
