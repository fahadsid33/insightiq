"""Deterministic pandas-based root-cause analyzer for InsightIQ.

All mathematical aggregations, period deltas, percentage changes, and driver rankings
are computed strictly in pandas. The LLM is only used to narrate the verified numbers.
"""

from __future__ import annotations

import calendar
import re
from typing import Any

import pandas as pd

DEFAULT_DIMENSIONS_PRIORITY = (
    "Region",
    "Category",
    "Sub-Category",
    "Segment",
    "State",
    "Product Name",
    "City",
)

MONTH_NAME_TO_NUM: dict[str, int] = {}
for _m in range(1, 13):
    MONTH_NAME_TO_NUM[calendar.month_name[_m].lower()] = _m
    MONTH_NAME_TO_NUM[calendar.month_abbr[_m].lower()] = _m

MONTH_NAME_TO_NUM.update(
    {
        "جنوری": 1,
        "فروری": 2,
        "مارچ": 3,
        "اپریل": 4,
        "مئی": 5,
        "جون": 6,
        "جولائی": 7,
        "اگست": 8,
        "ستمبر": 9,
        "اکتوبر": 10,
        "نومبر": 11,
        "دسمبر": 12,
    }
)

ROOT_CAUSE_KEYWORDS = (
    "why",
    "kyun",
    "kyu",
    "wajah",
    "reason",
    "root cause",
    "root-cause",
    "driver",
    "drivers",
    "drop",
    "dropped",
    "decline",
    "declined",
    "decrease",
    "decreased",
    "fell",
    "giri",
    "gira",
    "kam hui",
    "kam hua",
    "surge",
    "spike",
    "barhi",
    "badhi",
    "what caused",
    "kis wajah",
    "کیوں",
    "وجہ",
    "کم ہوئی",
    "کم ہوا",
    "بڑھی",
    "بڑھا",
    "کمی",
    "اضافہ",
)


def is_root_cause_question(question: str) -> bool:
    """Return True if the user's question asks for drivers/reasons behind a change."""
    q = question.lower()
    return any(kw in q for kw in ROOT_CAUSE_KEYWORDS)


def detect_root_cause_columns(
    df: pd.DataFrame,
    date_columns: list[str] | None = None,
) -> tuple[str | None, str | None, list[str]]:
    """Infer default date column, numeric metric column, and breakdown dimensions."""
    if date_columns is None:
        date_columns = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]

    date_col: str | None = None
    for preferred in ("Order Date", "Date", "order_date", "date"):
        if preferred in date_columns:
            date_col = preferred
            break
    if date_col is None and date_columns:
        date_col = date_columns[0]

    numeric_cols = [
        c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c not in date_columns
    ]
    metric_col: str | None = None
    for preferred in ("Sales", "Revenue", "Profit", "Amount", "sales", "revenue", "profit"):
        if preferred in numeric_cols:
            metric_col = preferred
            break
    if metric_col is None and numeric_cols:
        metric_col = numeric_cols[0]

    dimensions: list[str] = [c for c in DEFAULT_DIMENSIONS_PRIORITY if c in df.columns]
    if not dimensions:
        for col in df.columns:
            if col == date_col or col in numeric_cols:
                continue
            if 1 < df[col].nunique(dropna=True) <= 500:
                dimensions.append(col)
            if len(dimensions) >= 4:
                break

    return date_col, metric_col, dimensions[:4]


def list_available_periods(df: pd.DataFrame, date_col: str, freq: str = "M") -> list[str]:
    """Return sorted period strings (e.g., YYYY-MM) present in the dataset."""
    valid = df[date_col].dropna()
    if valid.empty:
        return []
    periods = valid.dt.to_period(freq).astype(str).unique().tolist()
    return sorted(periods)


def extract_periods_from_question(
    question: str,
    available_periods: list[str],
) -> tuple[str, str] | None:
    """Resolve two comparison periods `(baseline_period, target_period)` from text.

    Examples:
        - "Why did sales drop in March 2017?" -> ("2017-02", "2017-03")
        - "Compare March vs February" -> latest matching Feb vs Mar in available_periods
        - Fallback: last two available periods.
    """
    if len(available_periods) < 2:
        return None

    q = question.lower()

    # 1. Explicit YYYY-MM patterns
    ym_matches = re.findall(r"\b(20\d{2}|19\d{2})[-/](0?[1-9]|1[0-2])\b", q)
    explicit_periods: list[str] = []
    for year_s, month_s in ym_matches:
        p = f"{year_s}-{int(month_s):02d}"
        if p in available_periods and p not in explicit_periods:
            explicit_periods.append(p)

    if len(explicit_periods) >= 2:
        return explicit_periods[0], explicit_periods[1]
    if len(explicit_periods) == 1:
        idx = available_periods.index(explicit_periods[0])
        if idx > 0:
            return available_periods[idx - 1], available_periods[idx]
        return available_periods[0], available_periods[1]

    # 2. Month names (optionally paired with a year)
    years_in_q = re.findall(r"\b(20\d{2}|19\d{2})\b", q)
    month_pattern = r"\b(" + "|".join(sorted(MONTH_NAME_TO_NUM.keys(), key=len, reverse=True)) + r")\b"
    month_matches = [MONTH_NAME_TO_NUM[m] for m in re.findall(month_pattern, q)]
    # Deduplicate preserving order
    unique_months: list[int] = []
    for m in month_matches:
        if m not in unique_months:
            unique_months.append(m)

    if len(unique_months) >= 2:
        target_year = years_in_q[-1] if years_in_q else None
        resolved: list[str] = []
        for m in unique_months[:2]:
            suffix = f"-{m:02d}"
            candidates = [
                p
                for p in available_periods
                if p.endswith(suffix) and (target_year is None or p.startswith(target_year))
            ]
            if candidates:
                resolved.append(candidates[-1])
        if len(resolved) == 2 and resolved[0] != resolved[1]:
            # Interpret "March vs February" as baseline=earlier, target=later if same year
            if "vs" in q or "versus" in q:
                return (resolved[1], resolved[0]) if resolved[0] > resolved[1] else (resolved[0], resolved[1])
            return resolved[0], resolved[1]

    if len(unique_months) == 1:
        m = unique_months[0]
        target_year = years_in_q[-1] if years_in_q else None
        suffix = f"-{m:02d}"
        candidates = [
            p
            for p in available_periods
            if p.endswith(suffix) and (target_year is None or p.startswith(target_year))
        ]
        if candidates:
            target = candidates[-1]
            idx = available_periods.index(target)
            if idx > 0:
                return available_periods[idx - 1], target

    # 3. Fallback: latest two periods
    return available_periods[-2], available_periods[-1]


def _infer_period_freq(period_label: str) -> str:
    if re.fullmatch(r"\d{4}", period_label):
        return "Y"
    if re.fullmatch(r"\d{4}-Q[1-4]", period_label, flags=re.IGNORECASE):
        return "Q"
    return "M"


def compute_root_cause(
    df: pd.DataFrame,
    date_col: str,
    metric_col: str,
    period_a: str,
    period_b: str,
    dimensions: list[str] | None = None,
    top_n: int = 5,
) -> dict[str, Any]:
    """Compute period-over-period change and rank top contributing dimensions."""
    if date_col not in df.columns:
        raise ValueError(f"Date column '{date_col}' not found in dataset.")
    if metric_col not in df.columns:
        raise ValueError(f"Metric column '{metric_col}' not found in dataset.")

    freq = _infer_period_freq(period_a)
    working = df.dropna(subset=[date_col]).copy()
    working["_period"] = working[date_col].dt.to_period(freq).astype(str)

    df_a = working[working["_period"] == period_a]
    df_b = working[working["_period"] == period_b]

    if df_a.empty:
        raise ValueError(f"No rows found for baseline period '{period_a}'.")
    if df_b.empty:
        raise ValueError(f"No rows found for comparison period '{period_b}'.")

    total_a = float(df_a[metric_col].sum())
    total_b = float(df_b[metric_col].sum())
    abs_change = total_b - total_a
    pct_change = ((abs_change / total_a) * 100.0) if total_a != 0 else 0.0

    if abs_change < 0:
        direction = "decrease"
    elif abs_change > 0:
        direction = "increase"
    else:
        direction = "flat"

    if not dimensions:
        _, _, dimensions = detect_root_cause_columns(df, [date_col])

    dimension_results: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for dim in dimensions:
        if dim not in working.columns or dim in (date_col, metric_col):
            continue

        grp_a = df_a.groupby(dim, dropna=False)[metric_col].sum().rename("period_a")
        grp_b = df_b.groupby(dim, dropna=False)[metric_col].sum().rename("period_b")
        merged = pd.concat([grp_a, grp_b], axis=1).fillna(0.0)
        merged["delta"] = merged["period_b"] - merged["period_a"]
        merged["pct_change"] = merged.apply(
            lambda r: (r["delta"] / r["period_a"] * 100.0) if r["period_a"] != 0 else 0.0,
            axis=1,
        )
        merged["contribution_pct"] = merged.apply(
            lambda r: (r["delta"] / abs_change * 100.0) if abs_change != 0 else 0.0,
            axis=1,
        )

        # Sort by primary movement direction
        ascending_primary = abs_change < 0
        sorted_primary = merged.sort_values("delta", ascending=ascending_primary)
        sorted_offsets = merged.sort_values("delta", ascending=not ascending_primary)

        def _format_rows(frame: pd.DataFrame) -> list[dict[str, Any]]:
            rows: list[dict[str, Any]] = []
            for key, row in frame.head(top_n).iterrows():
                rows.append(
                    {
                        "segment": "(Missing)" if pd.isna(key) else str(key),
                        "period_a": round(float(row["period_a"]), 2),
                        "period_b": round(float(row["period_b"]), 2),
                        "delta": round(float(row["delta"]), 2),
                        "pct_change": round(float(row["pct_change"]), 2),
                        "contribution_pct": round(float(row["contribution_pct"]), 2),
                    }
                )
            return rows

        primary_filter = sorted_primary[sorted_primary["delta"] < 0] if abs_change < 0 else sorted_primary[sorted_primary["delta"] > 0]
        offset_filter = sorted_offsets[sorted_offsets["delta"] > 0] if abs_change < 0 else sorted_offsets[sorted_offsets["delta"] < 0]

        dimension_results[dim] = {
            "top_drivers": _format_rows(primary_filter if not primary_filter.empty else sorted_primary),
            "top_offsets": _format_rows(offset_filter),
        }

    report: dict[str, Any] = {
        "date_col": date_col,
        "metric_col": metric_col,
        "period_a": period_a,
        "period_b": period_b,
        "total_a": round(total_a, 2),
        "total_b": round(total_b, 2),
        "abs_change": round(abs_change, 2),
        "pct_change": round(pct_change, 2),
        "direction": direction,
        "dimensions": dimension_results,
    }
    report["summary_text"] = format_root_cause_numbers(report)
    return report


def format_root_cause_numbers(report: dict[str, Any]) -> str:
    """Render deterministic root-cause numbers as structured text for LLM narration or fallback."""
    lines = [
        f"Metric: {report['metric_col']} | Comparison: {report['period_a']} -> {report['period_b']}",
        (
            f"Overall: {report['total_a']:,.2f} -> {report['total_b']:,.2f} "
            f"(Change: {report['abs_change']:+,.2f}, {report['pct_change']:+.2f}%)"
        ),
        "",
    ]

    for dim, buckets in report["dimensions"].items():
        lines.append(f"Dimension: {dim}")
        for item in buckets["top_drivers"][:3]:
            lines.append(
                f"  - Driver: {item['segment']} | {item['period_a']:,.2f} -> {item['period_b']:,.2f} "
                f"(Delta: {item['delta']:+,.2f}, {item['pct_change']:+.2f}%, "
                f"Share of change: {item['contribution_pct']:.1f}%)"
            )
        for item in buckets["top_offsets"][:2]:
            lines.append(
                f"  - Offset: {item['segment']} | {item['period_a']:,.2f} -> {item['period_b']:,.2f} "
                f"(Delta: {item['delta']:+,.2f}, {item['pct_change']:+.2f}%)"
            )
        lines.append("")

    return "\n".join(lines).strip()


_ROMAN_URDU_MARKERS = {
    "kyun",
    "kyu",
    "wajah",
    "kitna",
    "kitni",
    "kitne",
    "kam",
    "barh",
    "badh",
    "giri",
    "gira",
    "mahine",
    "pichle",
    "aapki",
    "mera",
    "meri",
    "mere",
    "mein",
    "aur",
    "hai",
    "hain",
    "hua",
    "hui",
    "tha",
    "thi",
    "the",
    "se",
    "par",
    "sab",
    "zyada",
    "muqable",
    "batao",
    "batayein",
    "kya",
    "kaise",
}


def detect_question_language(question: str) -> str:
    """Return 'ur' (Urdu script), 'roman_ur' (Roman Urdu), or 'en' (English)."""
    q = (question or "").strip()
    if not q:
        return "roman_ur"
    if re.search(r"[\u0600-\u06FF]", q):
        return "ur"
    tokens = set(re.findall(r"[a-zA-Z]+", q.lower()))
    if tokens & _ROMAN_URDU_MARKERS:
        return "roman_ur"
    return "en"


def _human_period_label(period_str: str) -> str:
    """Convert '2017-05' -> 'May 2017' when possible."""
    m = re.fullmatch(r"(\d{4})-(\d{2})", str(period_str).strip())
    if m:
        year, month = int(m.group(1)), int(m.group(2))
        if 1 <= month <= 12:
            return f"{calendar.month_name[month]} {year}"
    return str(period_str)


def _fmt_num(val: float) -> str:
    """Format numbers cleanly without unnecessary trailing .00."""
    if abs(val - round(val)) < 1e-6:
        return f"{int(round(val)):,}"
    return f"{val:,.2f}"


def format_human_root_cause(report: dict[str, Any], question: str = "") -> str:
    """Format deterministic root-cause numbers into natural Urdu, Roman Urdu, or English."""
    lang = detect_question_language(question)
    metric = str(report.get("metric_col", "Sales")).lower()
    p_a = _human_period_label(str(report.get("period_a", "")))
    p_b = _human_period_label(str(report.get("period_b", "")))
    val_a = _fmt_num(float(report.get("total_a", 0.0)))
    val_b = _fmt_num(float(report.get("total_b", 0.0)))
    pct = abs(float(report.get("pct_change", 0.0)))
    direction = report.get("direction", "flat")

    paragraphs: list[str] = []

    # 1. Overall result
    if lang == "en":
        if direction == "increase":
            paragraphs.append(
                f"In {p_b}, your total {metric} increased by {pct:.1f}% compared to {p_a}, "
                f"rising from {val_a} to {val_b}."
            )
        elif direction == "decrease":
            paragraphs.append(
                f"In {p_b}, your total {metric} decreased by {pct:.1f}% compared to {p_a}, "
                f"dropping from {val_a} to {val_b}."
            )
        else:
            paragraphs.append(
                f"In {p_b}, your total {metric} remained unchanged compared to {p_a} at {val_b}."
            )
    elif lang == "ur":
        if direction == "increase":
            paragraphs.append(
                f"{p_b} میں آپ کی کل {metric} {p_a} کے مقابلے میں {pct:.1f}% بڑھ گئی ہے۔ "
                f"{p_a} میں {val_a} تھی اور {p_b} میں {val_b} ہو گئی۔"
            )
        elif direction == "decrease":
            paragraphs.append(
                f"{p_b} میں آپ کی کل {metric} {p_a} کے مقابلے میں {pct:.1f}% کم ہو گئی ہے۔ "
                f"{p_a} میں {val_a} تھی اور {p_b} میں {val_b} رہ گئی۔"
            )
        else:
            paragraphs.append(
                f"{p_b} میں آپ کی کل {metric} {p_a} کے برابر ({val_b}) رہی۔"
            )
    else:
        if direction == "increase":
            paragraphs.append(
                f"{p_b} mein aapki total {metric} {p_a} ke muqable mein {pct:.1f}% barh gayi hai. "
                f"{p_a} mein {val_a} thi aur {p_b} mein {val_b} ho gayi."
            )
        elif direction == "decrease":
            paragraphs.append(
                f"{p_b} mein aapki total {metric} {p_a} ke muqable mein {pct:.1f}% kam ho gayi hai. "
                f"{p_a} mein {val_a} thi aur {p_b} mein {val_b} reh gayi."
            )
        else:
            paragraphs.append(
                f"{p_b} mein aapki total {metric} {p_a} ke barabar ({val_b}) rahi."
            )

    # 2. Dimension breakdowns (improved & declined)
    main_reasons: list[str] = []
    attention_areas: list[str] = []
    improved_areas: list[str] = []

    dimensions: dict[str, Any] = report.get("dimensions", {})
    for dim, buckets in dimensions.items():
        all_items: list[dict[str, Any]] = []
        seen_segments: set[str] = set()
        for item in buckets.get("top_drivers", []) + buckets.get("top_offsets", []):
            seg = str(item.get("segment", ""))
            if seg and seg not in seen_segments:
                seen_segments.add(seg)
                all_items.append(item)

        improved = sorted(
            [x for x in all_items if float(x.get("delta", 0.0)) > 0],
            key=lambda x: float(x["delta"]),
            reverse=True,
        )
        declined = sorted(
            [x for x in all_items if float(x.get("delta", 0.0)) < 0],
            key=lambda x: float(x["delta"]),
        )

        if not improved and not declined:
            continue

        if direction == "increase" and improved and len(main_reasons) < 2:
            top = improved[0]
            main_reasons.append(f"{top['segment']} ({dim})")
        elif direction == "decrease" and declined and len(main_reasons) < 2:
            top = declined[0]
            main_reasons.append(f"{top['segment']} ({dim})")

        if declined and len(attention_areas) < 3:
            attention_areas.append(declined[0]["segment"])
        if improved and len(improved_areas) < 3:
            improved_areas.append(improved[0]["segment"])

        dim_sentences: list[str] = []
        if lang == "en":
            if improved:
                top_up = improved[0]
                dim_sentences.append(
                    f"By {dim}, {top_up['segment']} saw the biggest growth "
                    f"({_fmt_num(top_up['period_a'])} to {_fmt_num(top_up['period_b'])}, "
                    f"+{abs(top_up['pct_change']):.1f}%)"
                )
            if declined:
                top_dn = declined[0]
                verb = "while" if improved else f"By {dim},"
                dim_sentences.append(
                    f"{verb} {top_dn['segment']} declined from {_fmt_num(top_dn['period_a'])} "
                    f"to {_fmt_num(top_dn['period_b'])} (-{abs(top_dn['pct_change']):.1f}%)"
                )
            for extra in improved[1:2]:
                dim_sentences.append(
                    f"{extra['segment']} also grew from {_fmt_num(extra['period_a'])} to {_fmt_num(extra['period_b'])}"
                )
            for extra in declined[1:2]:
                dim_sentences.append(
                    f"{extra['segment']} slipped from {_fmt_num(extra['period_a'])} to {_fmt_num(extra['period_b'])}"
                )
            paragraphs.append(". ".join(dim_sentences) + ".")
        elif lang == "ur":
            if improved:
                top_up = improved[0]
                dim_sentences.append(
                    f"{dim} کے لحاظ سے {top_up['segment']} میں سب سے زیادہ اضافہ ہوا "
                    f"({_fmt_num(top_up['period_a'])} سے بڑھ کر {_fmt_num(top_up['period_b'])})"
                )
            if declined:
                top_dn = declined[0]
                prefix = "جبکہ " if improved else f"{dim} کے لحاظ سے "
                dim_sentences.append(
                    f"{prefix}{top_dn['segment']} میں کمی آئی "
                    f"({_fmt_num(top_dn['period_a'])} سے کم ہو کر {_fmt_num(top_dn['period_b'])} رہ گئی)"
                )
            paragraphs.append("، ".join(dim_sentences) + "۔")
        else:
            if improved:
                top_up = improved[0]
                dim_sentences.append(
                    f"{dim} ke hisab se {top_up['segment']} mein sab se zyada izafa hua "
                    f"({_fmt_num(top_up['period_a'])} se barh kar {_fmt_num(top_up['period_b'])})"
                )
            if declined:
                top_dn = declined[0]
                prefix = "jabke " if improved else f"{dim} ke hisab se "
                dim_sentences.append(
                    f"{prefix}{top_dn['segment']} ki {metric} kam hui "
                    f"({_fmt_num(top_dn['period_a'])} se {_fmt_num(top_dn['period_b'])} reh gayi)"
                )
            for extra in improved[1:2]:
                dim_sentences.append(
                    f"{extra['segment']} mein bhi izafa hua ({_fmt_num(extra['period_a'])} se {_fmt_num(extra['period_b'])})"
                )
            for extra in declined[1:2]:
                dim_sentences.append(
                    f"{extra['segment']} ki {metric} {_fmt_num(extra['period_a'])} se {_fmt_num(extra['period_b'])} reh gayi"
                )
            paragraphs.append(", ".join(dim_sentences) + ".")

    # 3. Main reason & overall takeaway
    reason_str = " aur ".join(main_reasons) if lang != "en" else " and ".join(main_reasons)
    focus_str = " aur ".join(attention_areas[:2]) if lang != "en" else " and ".join(attention_areas[:2])

    if lang == "en":
        if direction == "increase":
            msg = f"The main reason for this growth was {reason_str}. Overall performance improved" if reason_str else "Overall performance improved"
            if focus_str:
                msg += f", though {focus_str} need attention."
            else:
                msg += "."
            paragraphs.append(msg)
        elif direction == "decrease":
            msg = f"The main reason for this decline was {reason_str}." if reason_str else "Overall performance declined."
            if focus_str:
                msg += f" {focus_str} need immediate attention."
            paragraphs.append(msg)
    elif lang == "ur":
        if direction == "increase":
            msg = f"اس اضافے کی سب سے بڑی وجہ {reason_str} رہی۔ مجموعی کارکردگی بہتر ہوئی ہے" if reason_str else "مجموعی کارکردگی بہتر ہوئی ہے"
            if focus_str:
                msg += f"، لیکن {focus_str} پر توجہ دینے کی ضرورت ہے۔"
            else:
                msg += "۔"
            paragraphs.append(msg)
        elif direction == "decrease":
            msg = f"کمی کی سب سے بڑی وجہ {reason_str} رہی۔" if reason_str else "مجموعی کارکردگی میں کمی آئی ہے۔"
            if focus_str:
                msg += f" {focus_str} پر خاص توجہ دینے کی ضرورت ہے۔"
            paragraphs.append(msg)
    else:
        if direction == "increase":
            msg = (
                f"Iski sab se bari wajah {reason_str} rahi. Overall performance behtar hui hai"
                if reason_str
                else "Overall performance behtar hui hai"
            )
            if focus_str:
                msg += f", lekin {focus_str} par tawajjo dene ki zaroorat hai."
            else:
                msg += "."
            paragraphs.append(msg)
        elif direction == "decrease":
            msg = (
                f"Kami ki sab se bari wajah {reason_str} rahi."
                if reason_str
                else "Overall performance mein kami aayi hai."
            )
            if focus_str:
                msg += f" {focus_str} par tawajjo dene ki zaroorat hai."
            paragraphs.append(msg)

    return "\n\n".join(paragraphs)
