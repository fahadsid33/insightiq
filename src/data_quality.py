"""Batch 3A: Data Quality Report & Safe One-Click Cleaning for InsightIQ.

Reports duplicates, missing values per column, IQR outliers (reported only,
never deleted), wrong data types (numbers or dates stored as text), and
inconsistent categorical text (case/whitespace variants like "west" vs "West ").
All calculations are performed strictly in pandas/numpy.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd


def _detect_wrong_types(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Detect object/string columns that look like numbers or dates stored as text."""
    issues: list[dict[str, Any]] = []
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]) or pd.api.types.is_datetime64_any_dtype(df[col]):
            continue
        sample = df[col].dropna().astype(str).str.strip()
        if sample.empty or len(sample) < 3:
            continue
        sample = sample.head(200)

        # Check numbers stored as text (allow commas and currency symbols)
        cleaned_num = sample.str.replace(r"[,$€£]", "", regex=True)
        num_parsed = pd.to_numeric(cleaned_num, errors="coerce")
        num_ratio = float(num_parsed.notna().mean())
        if num_ratio >= 0.85:
            issues.append(
                {
                    "column": col,
                    "issue": "numbers_stored_as_text",
                    "confidence_pct": round(num_ratio * 100.0, 1),
                    "suggestion": f"Convert '{col}' to numeric type.",
                }
            )
            continue

        # Check dates stored as text
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dt_parsed = pd.to_datetime(sample, errors="coerce")
        dt_ratio = float(dt_parsed.notna().mean())
        if dt_ratio >= 0.85:
            issues.append(
                {
                    "column": col,
                    "issue": "dates_stored_as_text",
                    "confidence_pct": round(dt_ratio * 100.0, 1),
                    "suggestion": f"Parse '{col}' as datetime.",
                }
            )
    return issues


def _detect_inconsistent_categories(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Find text columns with case or leading/trailing whitespace variants."""
    issues: list[dict[str, Any]] = []
    for col in df.columns:
        if not (pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col])):
            continue
        vals = df[col].dropna().astype(str)
        if vals.empty:
            continue
        uniq_raw = vals.unique()
        if len(uniq_raw) < 2 or len(uniq_raw) > 200:
            continue
        norm_map: dict[str, list[str]] = {}
        for v in uniq_raw:
            key = " ".join(v.strip().lower().split())
            norm_map.setdefault(key, []).append(v)
        variants = {k: vs for k, vs in norm_map.items() if len(vs) > 1}
        whitespace_only = int((vals != vals.str.strip()).sum())
        if variants or whitespace_only > 0:
            examples = [vs for vs in list(variants.values())[:3]]
            issues.append(
                {
                    "column": col,
                    "variant_groups": len(variants),
                    "whitespace_rows": whitespace_only,
                    "examples": examples,
                    "suggestion": f"Trim whitespace and unify casing in '{col}'.",
                }
            )
    return issues


def _detect_iqr_outliers(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Report numeric outliers via IQR rule (never drops or modifies rows)."""
    issues: list[dict[str, Any]] = []
    for col in df.select_dtypes(include=[np.number]).columns:
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(series) < 8:
            continue
        q1, q3 = float(series.quantile(0.25)), float(series.quantile(0.75))
        iqr = q3 - q1
        if iqr <= 0:
            continue
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        count = int(((series < low) | (series > high)).sum())
        if count > 0:
            issues.append(
                {
                    "column": col,
                    "outlier_count": count,
                    "outlier_pct": round(count / len(series) * 100.0, 2),
                    "lower_bound": round(low, 2),
                    "upper_bound": round(high, 2),
                    "note": "Reported only — never auto-deleted.",
                }
            )
    return issues


def analyze_data_quality(
    df: pd.DataFrame,
    *,
    date_columns: list[str] | None = None,
    lang: str = "en",
) -> dict[str, Any]:
    """Produce a comprehensive data quality report and score out of 100."""
    if df.empty:
        return {
            "supported": False,
            "reason": "Dataset is empty." if lang == "en" else "Dataset khali hai.",
        }

    total_rows = int(len(df))
    total_cols = int(df.shape[1])
    total_cells = max(total_rows * total_cols, 1)

    duplicates = int(df.duplicated().sum())
    dup_pct = round(duplicates / total_rows * 100.0, 2)

    missing_list: list[dict[str, Any]] = []
    total_missing = 0
    for col in df.columns:
        miss = int(df[col].isna().sum())
        total_missing += miss
        if miss > 0:
            missing_list.append(
                {
                    "column": col,
                    "missing_count": miss,
                    "missing_pct": round(miss / total_rows * 100.0, 2),
                }
            )
    missing_pct = round(total_missing / total_cells * 100.0, 2)

    outliers = _detect_iqr_outliers(df)
    wrong_types = _detect_wrong_types(df)
    inconsistent_cats = _detect_inconsistent_categories(df)

    # Quality score out of 100 with transparent deductions
    score = 100.0
    score -= min(dup_pct * 1.5, 25.0)
    score -= min(missing_pct * 2.0, 35.0)
    score -= min(len(wrong_types) * 6.0, 20.0)
    score -= min(len(inconsistent_cats) * 5.0, 20.0)
    score = round(max(0.0, min(100.0, score)), 1)

    suggested_fixes: list[str] = []
    if duplicates > 0:
        suggested_fixes.append(
            f"Drop {duplicates} exact duplicate row(s)."
            if lang == "en"
            else f"{duplicates} duplicate rows ko hata dein."
        )
    if missing_list:
        cols_txt = ", ".join(m["column"] for m in missing_list[:5])
        suggested_fixes.append(
            f"Review missing values in: {cols_txt}."
            if lang == "en"
            else f"In columns mein khali values (missing) check karein: {cols_txt}."
        )
    for wt in wrong_types:
        suggested_fixes.append(wt["suggestion"])
    for ic in inconsistent_cats:
        suggested_fixes.append(ic["suggestion"])
    if outliers:
        suggested_fixes.append(
            "Inspect reported IQR outliers manually (never silently deleted)."
            if lang == "en"
            else "Report kiye gaye outliers ko khud check karein (yeh auto-delete nahi hote)."
        )
    if not suggested_fixes:
        suggested_fixes.append(
            "Dataset looks clean — no urgent fixes needed."
            if lang == "en"
            else "Dataset bilkul saaf lag raha hai — koi fori tabdeeli zaroori nahi."
        )

    summary = (
        f"Data quality score: {score:.1f}/100 ({duplicates} duplicates, {total_missing} missing cells, "
        f"{len(outliers)} column(s) with IQR outliers, {len(wrong_types)} type issue(s), "
        f"{len(inconsistent_cats)} inconsistent category column(s))."
        if lang == "en"
        else f"Data quality score: {score:.1f}/100 ({duplicates} duplicate rows, {total_missing} khali cells, "
        f"{len(outliers)} columns mein outliers, {len(wrong_types)} type masle, "
        f"{len(inconsistent_cats)} gair-yaksaan category columns)."
    )

    return {
        "supported": True,
        "score": score,
        "total_rows": total_rows,
        "total_cols": total_cols,
        "duplicate_rows": duplicates,
        "duplicate_pct": dup_pct,
        "total_missing_cells": total_missing,
        "missing_pct": missing_pct,
        "missing_values": missing_list,
        "outliers": outliers,
        "wrong_types": wrong_types,
        "inconsistent_categories": inconsistent_cats,
        "suggested_fixes": suggested_fixes,
        "summary": summary,
    }


def clean_dataset(
    df: pd.DataFrame,
    *,
    date_columns: list[str] | None = None,
    lang: str = "en",
) -> dict[str, Any]:
    """Apply safe cleaning (trim, unify case, drop exact duplicates, parse dates).

    Outliers are NEVER deleted or modified.
    """
    if df.empty:
        return {
            "supported": False,
            "reason": "Dataset is empty." if lang == "en" else "Dataset khali hai.",
        }

    before = analyze_data_quality(df, date_columns=date_columns, lang=lang)
    cleaned = df.copy()
    actions_taken: list[str] = []

    # 1. Trim whitespace and unify category casing (pick most frequent canonical form)
    for col in cleaned.columns:
        if pd.api.types.is_object_dtype(cleaned[col]) or pd.api.types.is_string_dtype(cleaned[col]):
            non_null = cleaned[col].dropna()
            if non_null.empty:
                continue
            as_str = non_null.astype(str)
            trimmed = as_str.str.strip().str.replace(r"\s+", " ", regex=True)
            ws_changed = int((as_str != trimmed).sum())
            if ws_changed > 0:
                cleaned.loc[non_null.index, col] = trimmed
                actions_taken.append(f"Trimmed whitespace in '{col}' ({ws_changed} cell(s)).")

            # Unify case variants only when column is categorical-like (<= 200 unique)
            if trimmed.nunique() <= 200:
                lower_key = trimmed.str.lower()
                canonical: dict[str, str] = {}
                for key, grp in trimmed.groupby(lower_key):
                    canonical[str(key)] = str(grp.value_counts().index[0])
                mapped = lower_key.map(canonical)
                case_changed = int((trimmed != mapped).sum())
                if case_changed > 0:
                    cleaned.loc[non_null.index, col] = mapped
                    actions_taken.append(f"Unified case variants in '{col}' ({case_changed} cell(s)).")

    # 2. Parse text columns that look like dates
    for wt in before.get("wrong_types", []):
        if wt["issue"] == "dates_stored_as_text":
            col = wt["column"]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                parsed = pd.to_datetime(cleaned[col], errors="coerce")
            if float(parsed.notna().mean()) >= 0.85:
                cleaned[col] = parsed
                actions_taken.append(f"Parsed text dates in '{col}' to datetime.")

    # 3. Drop exact duplicates
    dup_before = int(cleaned.duplicated().sum())
    if dup_before > 0:
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)
        actions_taken.append(f"Dropped {dup_before} exact duplicate row(s).")

    after = analyze_data_quality(cleaned, date_columns=date_columns, lang=lang)
    summary = (
        f"Cleaned dataset: score improved from {before['score']:.1f} to {after['score']:.1f}/100 "
        f"({before['total_rows']} -> {after['total_rows']} rows). Outliers were preserved."
        if lang == "en"
        else f"Dataset saaf ho gaya: score {before['score']:.1f} se {after['score']:.1f}/100 ho gaya "
        f"({before['total_rows']} -> {after['total_rows']} rows). Outliers delete nahi kiye gaye."
    )

    return {
        "supported": True,
        "cleaned_df": cleaned,
        "before": {
            "score": before["score"],
            "rows": before["total_rows"],
            "duplicates": before["duplicate_rows"],
            "missing_cells": before["total_missing_cells"],
            "inconsistent_categories": len(before["inconsistent_categories"]),
        },
        "after": {
            "score": after["score"],
            "rows": after["total_rows"],
            "duplicates": after["duplicate_rows"],
            "missing_cells": after["total_missing_cells"],
            "inconsistent_categories": len(after["inconsistent_categories"]),
        },
        "actions_taken": actions_taken or ["No changes were necessary."],
        "summary": summary,
    }
