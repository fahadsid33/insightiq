"""Feature 5 (Batch 2): Trust Layer for InsightIQ.

Provides three safeguards for the AI codegen path:
1. Missing-concept detection: refuses to guess when a question asks for a column/concept
   not present in the dataset, suggesting the closest available columns instead.
2. Independent second-method verification: recomputes key scalar totals/averages via an
   alternative pandas/numpy method and warns if the two methods disagree by > 1%.
3. Confidence badge (High / Medium / Low) based on first-try success, retries, and
   verification agreement.
"""

from __future__ import annotations

import difflib
import re
from typing import Any

import numpy as np
import pandas as pd

# Domain concepts that users often ask about even when absent from a retail/sales CSV
_CONCEPT_SYNONYMS: dict[str, tuple[str, ...]] = {
    "salary": ("salary", "payroll", "wage", "compensation"),
    "attendance": ("attendance", "absent", "present", "timesheet"),
    "weather": ("weather", "temperature", "rain", "humidity"),
    "traffic": ("website traffic", "pageviews", "sessions", "clicks", "impressions", "ctr"),
    "churn": ("churn", "attrition", "unsubscribe"),
    "budget": ("budget", "planned_spend", "allocated"),
    "tax": ("tax", "vat", "gst"),
    "rating": ("rating", "review_score", "stars", "nps", "satisfaction"),
    "inventory": ("stock", "inventory", "on_hand", "reorder"),
    "shipping": ("shipping", "freight", "delivery_cost", "ship_cost"),
}


def check_missing_concept(question: str, df: pd.DataFrame, lang: str = "en") -> dict[str, Any]:
    """Detect if `question` asks for a domain concept absent from `df.columns`."""
    q_lower = question.lower()
    cols_lower = {c.lower(): c for c in df.columns}
    all_col_text = " ".join(cols_lower.keys())

    for concept, keywords in _CONCEPT_SYNONYMS.items():
        matched_kw = next(
            (kw for kw in keywords if re.search(rf"\b{re.escape(kw)}\b", q_lower)),
            None,
        )
        if not matched_kw:
            continue

        # Check if any column in the dataset represents this concept
        has_col = any(kw.replace("_", " ") in all_col_text.replace("_", " ") for kw in keywords)
        if has_col:
            continue

        # Suggest closest available columns using difflib + numeric/categorical fallback
        close = difflib.get_close_matches(matched_kw, list(df.columns), n=3, cutoff=0.35)
        if not close:
            close = list(df.columns[:4])

        alt_str = ", ".join(close)
        if lang == "en":
            msg = (
                f"Cannot answer from this data: the dataset has no '{matched_kw}' column or metric. "
                f"Closest available columns: {alt_str}."
            )
        else:
            msg = (
                f"Is data se jawab nahi diya ja sakta kyunki '{matched_kw}' ka column maujood nahi hai. "
                f"Qareebi columns yeh hain: {alt_str}."
            )
        return {
            "missing": True,
            "concept": matched_kw,
            "closest_alternatives": close,
            "message": msg,
        }

    return {"missing": False}


def verify_numeric_result(
    question: str,
    raw_result: Any,
    df: pd.DataFrame,
    *,
    generated_code: str = "",
) -> dict[str, Any]:
    """Recompute simple scalar totals/means via an independent method and compare."""
    if not isinstance(raw_result, (int, float, np.number)) or isinstance(raw_result, bool):
        return {"status": "not_applicable", "agreed": True, "diff_pct": 0.0, "warning": None}

    val1 = float(raw_result)
    code_lower = generated_code or ""
    # Skip verification when code uses filtering/slicing (`[`, `query`, `head`, `iloc`, `loc`)
    # other than simple column selection `df['col'].sum()`
    referenced_cols = [c for c in df.columns if f"'{c}'" in code_lower or f'"{c}"' in code_lower]
    if len(referenced_cols) != 1:
        return {"status": "not_applicable", "agreed": True, "diff_pct": 0.0, "warning": None}

    col = referenced_cols[0]
    if not pd.api.types.is_numeric_dtype(df[col]):
        return {"status": "not_applicable", "agreed": True, "diff_pct": 0.0, "warning": None}

    # Only verify unconditional full-column aggregations
    if any(tok in code_lower for tok in ("==", "!=", ">", "<", ".isin(", ".query(", ".groupby(")):
        return {"status": "not_applicable", "agreed": True, "diff_pct": 0.0, "warning": None}

    series = pd.to_numeric(df[col], errors="coerce").dropna()
    val2: float | None = None
    method_name = ""

    if ".sum()" in code_lower:
        cat_cols = [c for c in df.columns if c != col and not pd.api.types.is_numeric_dtype(df[c]) and 2 <= df[c].nunique() <= 50]
        if cat_cols:
            val2 = float(df.groupby(cat_cols[0], dropna=False)[col].sum().sum())
            method_name = f"groupby('{cat_cols[0]}').sum().sum()"
        else:
            val2 = float(np.nansum(series.to_numpy(dtype=float)))
            method_name = "numpy.nansum"
    elif ".mean()" in code_lower:
        val2 = float(series.sum() / len(series)) if len(series) > 0 else 0.0
        method_name = "sum / count"

    if val2 is None:
        return {"status": "not_applicable", "agreed": True, "diff_pct": 0.0, "warning": None}

    denom = max(abs(val1), 1e-9)
    diff_pct = abs(val1 - val2) / denom * 100.0
    agreed = diff_pct <= 1.0
    warning = (
        None
        if agreed
        else f"Verification warning: primary result ({val1:,.2f}) and {method_name} ({val2:,.2f}) differ by {diff_pct:.2f}%."
    )
    return {
        "status": "verified" if agreed else "warning",
        "method": method_name,
        "recomputed_value": round(val2, 4),
        "diff_pct": round(diff_pct, 4),
        "agreed": agreed,
        "warning": warning,
    }


def compute_confidence_badge(
    *,
    success: bool,
    attempts: int,
    verification: dict[str, Any] | None = None,
) -> str:
    """Return 'High', 'Medium', or 'Low' confidence badge."""
    ver = verification or {}
    if not success or ver.get("status") == "warning" or ver.get("status") == "missing_data":
        return "Low"
    if attempts == 1 and ver.get("agreed", True):
        return "High"
    return "Medium"
