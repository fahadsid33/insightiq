"""CSV loading and dataset profiling utilities for InsightIQ."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, BinaryIO

import pandas as pd

COMMON_ENCODINGS = ("utf-8", "utf-8-sig", "cp1252", "latin-1")


def _score_excel_sheet(sheet_name: str, df: pd.DataFrame) -> float:
    """Score an Excel sheet by analytical richness so transaction data beats summary sheets."""
    if df.empty or df.shape[1] == 0:
        return -1.0

    rows, cols = df.shape
    lower_name = sheet_name.strip().lower()
    lower_cols = [str(c).strip().lower() for c in df.columns]

    score = float(rows * min(cols, 20))
    if cols <= 2:
        score *= 0.1
    if any(k in lower_name for k in ("summary", "dictionary", "readme", "info", "notes", "meta")):
        score *= 0.1
    if set(lower_cols[:2]) <= {"metric", "value", "topic", "description", "key"}:
        score *= 0.05

    analytical_keywords = (
        "date",
        "sales",
        "revenue",
        "profit",
        "customer",
        "product",
        "order",
        "transaction",
        "quantity",
        "region",
        "category",
    )
    keyword_hits = sum(1 for col in lower_cols if any(kw in col for kw in analytical_keywords))
    score += keyword_hits * 500.0
    if cols >= 4:
        score += 1000.0
    return score


def _read_best_excel_sheet(raw_bytes: bytes) -> pd.DataFrame:
    """Read the primary analytical sheet from a single- or multi-sheet Excel workbook."""
    xls = pd.ExcelFile(io.BytesIO(raw_bytes))
    if len(xls.sheet_names) <= 1:
        return pd.read_excel(xls, sheet_name=xls.sheet_names[0]) if xls.sheet_names else pd.DataFrame()

    best_df: pd.DataFrame | None = None
    best_score = -2.0
    for name in xls.sheet_names:
        try:
            sheet_df = pd.read_excel(xls, sheet_name=name)
        except Exception:
            continue
        score = _score_excel_sheet(str(name), sheet_df)
        if score > best_score:
            best_score = score
            best_df = sheet_df

    return best_df if best_df is not None else pd.read_excel(xls, sheet_name=xls.sheet_names[0])


def load_tabular_file(
    source: str | Path | BinaryIO, filename: str | None = None
) -> tuple[pd.DataFrame, list[str]]:
    """Load a CSV or Excel (.xlsx/.xls) file/stream and parse likely date columns."""
    raw_bytes: bytes
    inferred_name = filename or ""
    if isinstance(source, (str, Path)):
        path = Path(source)
        inferred_name = inferred_name or path.name
        raw_bytes = path.read_bytes()
    else:
        inferred_name = inferred_name or str(getattr(source, "name", "") or "")
        pos = source.tell() if hasattr(source, "tell") else None
        raw_bytes = source.read()
        if pos is not None and hasattr(source, "seek"):
            source.seek(pos)

    lower_name = inferred_name.lower()
    is_excel = lower_name.endswith((".xlsx", ".xls")) or raw_bytes[:4] == b"PK\x03\x04"

    df: pd.DataFrame | None = None
    if is_excel:
        df = _read_best_excel_sheet(raw_bytes)
    else:
        last_error: Exception | None = None
        for encoding in COMMON_ENCODINGS:
            try:
                df = pd.read_csv(io.BytesIO(raw_bytes), encoding=encoding)
                break
            except UnicodeDecodeError as exc:
                last_error = exc
        if df is None:
            raise ValueError(f"Could not decode CSV with supported encodings: {last_error}")

    df.columns = [str(col).strip() for col in df.columns]
    date_columns = detect_and_parse_dates(df)
    return df, date_columns


def load_csv(source: str | Path | BinaryIO) -> tuple[pd.DataFrame, list[str]]:
    """Load a CSV (or Excel) file/stream and parse likely date columns."""
    return load_tabular_file(source)


def detect_and_parse_dates(df: pd.DataFrame) -> list[str]:
    """Detect datetime or date-like string columns and parse them in-place."""
    date_columns: list[str] = []

    for col in df.columns:
        series = df[col]
        if pd.api.types.is_datetime64_any_dtype(series):
            date_columns.append(col)
            continue

        if not (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
            continue

        non_null = series.dropna().astype(str).str.strip()
        if non_null.empty:
            continue

        # Only attempt full parse when column name hints at date or sample values parse cleanly
        sample = non_null.head(50)
        parsed_sample = pd.to_datetime(sample, errors="coerce", format="mixed")
        success_ratio = float(parsed_sample.notna().mean())
        name_hints_date = any(tok in col.lower() for tok in ("date", "time", "month", "day"))

        if success_ratio >= 0.85 or (name_hints_date and success_ratio >= 0.6):
            parsed_full = pd.to_datetime(series, errors="coerce", format="mixed")
            if float(parsed_full.notna().mean()) >= 0.6:
                df[col] = parsed_full
                date_columns.append(col)

    return date_columns


def _serialize_value(val: Any) -> Any:
    """Convert pandas/numpy scalar values into JSON-safe Python primitives."""
    if pd.isna(val):
        return None
    if isinstance(val, pd.Timestamp):
        return val.strftime("%Y-%m-%d")
    if hasattr(val, "item"):
        return val.item()
    return val


def profile_dataframe(
    df: pd.DataFrame,
    date_columns: list[str] | None = None,
    sample_rows: int = 3,
) -> dict[str, Any]:
    """Generate a structured profile of a DataFrame for the UI and LLM prompt."""
    if date_columns is None:
        date_columns = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]

    numeric_columns = [
        c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c not in date_columns
    ]
    categorical_columns = [
        c for c in df.columns if c not in date_columns and c not in numeric_columns
    ]

    column_details: list[dict[str, Any]] = []
    for col in df.columns:
        series = df[col]
        missing_count = int(series.isna().sum())
        missing_pct = round((missing_count / len(df) * 100), 2) if len(df) > 0 else 0.0
        unique_count = int(series.nunique(dropna=True))

        info: dict[str, Any] = {
            "name": col,
            "dtype": str(series.dtype),
            "missing_count": missing_count,
            "missing_pct": missing_pct,
            "unique_count": unique_count,
            "sample_values": [_serialize_value(v) for v in series.dropna().head(3).tolist()],
        }

        if col in date_columns:
            valid = series.dropna()
            if not valid.empty:
                info["min"] = valid.min().strftime("%Y-%m-%d")
                info["max"] = valid.max().strftime("%Y-%m-%d")
        elif col in numeric_columns:
            valid = series.dropna()
            if not valid.empty:
                info["min"] = round(float(valid.min()), 4)
                info["max"] = round(float(valid.max()), 4)
                info["mean"] = round(float(valid.mean()), 4)
        elif unique_count <= 15:
            info["top_values"] = [
                _serialize_value(v) for v in series.dropna().value_counts().head(10).index.tolist()
            ]

        column_details.append(info)

    sample_records = [
        {k: _serialize_value(v) for k, v in row.items()}
        for row in df.head(sample_rows).to_dict(orient="records")
    ]

    date_ranges: dict[str, dict[str, str]] = {}
    for dcol in date_columns:
        valid = df[dcol].dropna()
        if not valid.empty:
            date_ranges[dcol] = {
                "min": valid.min().strftime("%Y-%m-%d"),
                "max": valid.max().strftime("%Y-%m-%d"),
            }

    return {
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "date_columns": date_columns,
        "date_ranges": date_ranges,
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "columns": column_details,
        "sample_rows": sample_records,
    }


def format_schema_for_llm(profile: dict[str, Any]) -> str:
    """Render a compact, accurate schema summary string for LLM prompts."""
    lines = [
        f"Dataset Shape: {profile['row_count']} rows x {profile['column_count']} columns",
        f"Date Columns (already parsed as datetime64): {profile['date_columns']}",
        f"Numeric Columns: {profile['numeric_columns']}",
        f"Categorical/Text Columns: {profile['categorical_columns']}",
        "",
        "Column Details:",
    ]

    for col in profile["columns"]:
        parts = [
            f"- `{col['name']}` ({col['dtype']})",
            f"missing={col['missing_count']} ({col['missing_pct']}%)",
            f"unique={col['unique_count']}",
        ]
        if "min" in col and "max" in col:
            parts.append(f"range=[{col['min']} .. {col['max']}]")
        if "top_values" in col:
            parts.append(f"values={col['top_values']}")
        else:
            parts.append(f"samples={col['sample_values']}")
        lines.append(" | ".join(parts))

    lines.append("")
    lines.append("Sample Rows (first 3):")
    for idx, row in enumerate(profile["sample_rows"][:3], start=1):
        lines.append(f"Row {idx}: {row}")

    return "\n".join(lines)


_ID_LIKE_TOKENS = ("id", "postal", "zip", "code", "phone", "mobile", "cnic", "number", "no")


def _pick_business_metrics(df: pd.DataFrame, numeric_cols: list[str]) -> list[str]:
    """Select meaningful business metric columns, skipping ID/postal/discount-code columns."""
    preferred_order = ("sales", "revenue", "amount", "total", "profit", "income", "cost", "expense", "quantity", "qty", "units", "price")
    non_id = [
        c for c in numeric_cols
        if not any(tok == c.lower() or f" {tok}" in c.lower() or f"_{tok}" in c.lower() for tok in _ID_LIKE_TOKENS)
    ]
    pool = non_id or numeric_cols

    ranked: list[str] = []
    for pref in preferred_order:
        for col in pool:
            if pref in col.lower() and col not in ranked:
                ranked.append(col)
    for col in pool:
        if col not in ranked:
            ranked.append(col)
    return ranked[:3]


def _pick_business_dimension(df: pd.DataFrame, categorical_cols: list[str]) -> str | None:
    """Select the cleanest high-signal grouping column for a quick summary."""
    preferred = ("category", "sub-category", "region", "city", "branch", "segment", "product")
    candidates = [c for c in categorical_cols if 1 < df[c].nunique(dropna=True) <= 100]
    for pref in preferred:
        for col in candidates:
            if pref in col.lower():
                return col
    return candidates[0] if candidates else None


def generate_quick_summary(
    df: pd.DataFrame,
    date_columns: list[str] | None = None,
    dataset_name: str = "Dataset",
) -> dict[str, Any]:
    """Generate a concise, shopkeeper-friendly plain-number summary of the active dataset."""
    profile = profile_dataframe(df, date_columns=date_columns)
    metrics = _pick_business_metrics(df, profile["numeric_columns"])
    dim = _pick_business_dimension(df, profile["categorical_columns"])

    bullets: list[str] = []
    highlights: list[dict[str, str]] = []

    date_span = ""
    if profile["date_columns"]:
        dcol = profile["date_columns"][0]
        dr = profile["date_ranges"].get(dcol)
        if dr:
            date_span = f"{dr['min']} se {dr['max']}"
            bullets.append(f"📅 Record muddat ({dcol}): {dr['min']} se {dr['max']} ({profile['row_count']:,} entries)")

    if not date_span:
        bullets.append(f"📄 Kul entries (rows): {profile['row_count']:,}")

    for col in metrics:
        series = df[col].dropna()
        if series.empty:
            continue
        if "discount" in col.lower() or "rate" in col.lower() or "pct" in col.lower():
            avg_val = float(series.mean())
            bullets.append(f"• Ausat (Average) {col}: {avg_val:,.2f}")
            highlights.append({"label": f"Avg {col}", "value": f"{avg_val:,.2f}"})
        else:
            total_val = float(series.sum())
            bullets.append(f"• Kul (Total) {col}: {total_val:,.0f}")
            highlights.append({"label": f"Total {col}", "value": f"{total_val:,.0f}"})

    primary_metric = metrics[0] if metrics else None
    if primary_metric and dim:
        grouped = df.groupby(dim, dropna=False)[primary_metric].sum().sort_values(ascending=False)
        if not grouped.empty:
            top_name = str(grouped.index[0])
            top_val = float(grouped.iloc[0])
            bullets.append(f"🏆 Sab se zyada {primary_metric} ({dim}): {top_name} ({top_val:,.0f})")
            highlights.append({"label": f"Top {dim}", "value": f"{top_name} ({top_val:,.0f})"})

    if primary_metric and profile["date_columns"]:
        dcol = profile["date_columns"][0]
        valid = df.dropna(subset=[dcol]).copy()
        if not valid.empty:
            valid["_m"] = valid[dcol].dt.to_period("M").astype(str)
            monthly = valid.groupby("_m")[primary_metric].sum().sort_index()
            if len(monthly) >= 2:
                prev_m, curr_m = monthly.index[-2], monthly.index[-1]
                prev_v, curr_v = float(monthly.iloc[-2]), float(monthly.iloc[-1])
                if prev_v != 0:
                    pct = (curr_v - prev_v) / prev_v * 100.0
                    trend_word = "barhi" if pct >= 0 else "kam hui"
                    bullets.append(
                        f"📈 Pichle mahine ({prev_m}: {prev_v:,.0f}) ke muqable {curr_m} mein "
                        f"{primary_metric} {abs(pct):.1f}% {trend_word} ({curr_v:,.0f})"
                    )

    headline = f"{dataset_name} — Chhota Khulasa (Quick Summary)"
    summary_text = "\n".join([headline, *bullets])
    return {
        "headline": headline,
        "bullets": bullets,
        "highlights": highlights[:4],
        "summary_text": summary_text,
    }


def _find_matching_col(columns: list[str], candidates: tuple[str, ...]) -> str | None:
    for cand in candidates:
        for col in columns:
            if col.lower() == cand:
                return col
    for cand in candidates:
        for col in columns:
            if cand in col.lower():
                return col
    return None


def compute_dashboard_kpis(
    df: pd.DataFrame, date_columns: list[str] | None = None
) -> dict[str, Any]:
    """Compute Dashboard KPIs (Sales, Profit, Loss, Orders) and monthly trend tables."""
    if date_columns is None:
        date_columns = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]

    numeric_cols = [
        c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c not in date_columns
    ]
    sales_col = _find_matching_col(
        numeric_cols, ("net_sales", "sales", "revenue", "gross_sales", "amount", "total", "income")
    )
    if sales_col is None:
        metrics = _pick_business_metrics(df, numeric_cols)
        sales_col = metrics[0] if metrics else None

    profit_col = _find_matching_col(numeric_cols, ("profit", "margin", "net_income", "earning"))
    loss_col = _find_matching_col(numeric_cols, ("loss",))
    order_col = _find_matching_col(
        list(df.columns), ("order id", "order_id", "transaction_id", "transaction id", "invoice", "receipt")
    )

    total_sales = float(df[sales_col].sum()) if sales_col else 0.0
    total_profit = float(df[profit_col].sum()) if profit_col else 0.0

    if loss_col:
        total_loss = abs(float(df[loss_col].sum()))
    elif profit_col:
        neg = df.loc[df[profit_col] < 0, profit_col]
        total_loss = abs(float(neg.sum())) if not neg.empty else 0.0
    else:
        total_loss = 0.0

    total_orders = int(df[order_col].nunique(dropna=True)) if order_col else int(len(df))
    avg_order_value = (total_sales / total_orders) if total_orders > 0 else 0.0

    trend_df = pd.DataFrame()
    monthly_sales_change_pct: float | None = None
    monthly_profit_change_pct: float | None = None
    latest_month: str | None = None
    prev_month: str | None = None

    if date_columns:
        dcol = "Order Date" if "Order Date" in date_columns else date_columns[0]
        valid = df.dropna(subset=[dcol]).copy()
        if not valid.empty:
            valid["Month"] = valid[dcol].dt.to_period("M").astype(str)
            agg_cols: dict[str, str] = {}
            if sales_col:
                agg_cols[sales_col] = "sum"
            if profit_col and profit_col != sales_col:
                agg_cols[profit_col] = "sum"
            if agg_cols:
                trend_df = valid.groupby("Month", as_index=False).agg(agg_cols).sort_values("Month")
                if len(trend_df) >= 2:
                    prev_month = str(trend_df.iloc[-2]["Month"])
                    latest_month = str(trend_df.iloc[-1]["Month"])
                    if sales_col and sales_col in trend_df.columns:
                        s_prev = float(trend_df.iloc[-2][sales_col])
                        s_curr = float(trend_df.iloc[-1][sales_col])
                        if s_prev != 0:
                            monthly_sales_change_pct = round((s_curr - s_prev) / s_prev * 100.0, 2)
                    if profit_col and profit_col in trend_df.columns:
                        p_prev = float(trend_df.iloc[-2][profit_col])
                        p_curr = float(trend_df.iloc[-1][profit_col])
                        if p_prev != 0:
                            monthly_profit_change_pct = round((p_curr - p_prev) / abs(p_prev) * 100.0, 2)

    return {
        "sales_col": sales_col,
        "profit_col": profit_col,
        "total_sales": round(total_sales, 2),
        "total_profit": round(total_profit, 2),
        "total_loss": round(total_loss, 2),
        "total_orders": total_orders,
        "avg_order_value": round(avg_order_value, 2),
        "monthly_sales_change_pct": monthly_sales_change_pct,
        "monthly_profit_change_pct": monthly_profit_change_pct,
        "latest_month": latest_month,
        "prev_month": prev_month,
        "trend_df": trend_df,
    }


def compute_loss_contributors(
    df: pd.DataFrame, profit_col: str | None = None, top_n: int = 8
) -> pd.DataFrame:
    """Identify products/sub-categories/categories causing the biggest losses."""
    if profit_col is None:
        numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        profit_col = _find_matching_col(numeric_cols, ("profit", "margin", "net_income", "earning"))
    if not profit_col or profit_col not in df.columns:
        return pd.DataFrame()

    dim = _find_matching_col(
        list(df.columns), ("product name", "sub-category", "product", "item", "category", "city")
    )
    if not dim:
        return pd.DataFrame()

    grouped = (
        df.groupby(dim, dropna=False)[profit_col]
        .sum()
        .sort_values(ascending=True)
        .head(top_n)
        .reset_index()
    )
    losing = grouped[grouped[profit_col] < 0].copy()
    if losing.empty:
        return pd.DataFrame()
    losing[profit_col] = losing[profit_col].round(2)
    losing.columns = [dim, "Net Loss / Profit"]
    return losing


def generate_dukandaar_insights(
    df: pd.DataFrame, date_columns: list[str] | None = None
) -> dict[str, Any]:
    """Produce plain-language Roman Urdu business highlights and problem alerts for shopkeepers."""
    kpis = compute_dashboard_kpis(df, date_columns=date_columns)
    alerts: list[str] = []
    wins: list[str] = []

    if kpis["monthly_sales_change_pct"] is not None:
        pct = kpis["monthly_sales_change_pct"]
        if pct < 0:
            alerts.append(
                f"📉 Aapki sales pichle mahine ({kpis['prev_month']}) ke muqable mein "
                f"{abs(pct):.1f}% kam hui hain ({kpis['latest_month']})."
            )
        else:
            wins.append(
                f"📈 Aapki sales pichle mahine ({kpis['prev_month']}) ke muqable mein "
                f"{pct:.1f}% barh gayi hain ({kpis['latest_month']})."
            )

    if kpis["monthly_profit_change_pct"] is not None:
        p_pct = kpis["monthly_profit_change_pct"]
        if p_pct < 0:
            alerts.append(
                f"⚠️ Munafa (Profit) pichle mahine ke muqable mein {abs(p_pct):.1f}% kam hua hai."
            )
        else:
            wins.append(
                f"✅ Munafa (Profit) pichle mahine ke muqable mein {p_pct:.1f}% barha hai."
            )

    if kpis["total_loss"] > 0:
        alerts.append(
            f"💸 Nuqsan wale orders par kul {kpis['total_loss']:,.0f} ka loss hua hai."
        )

    losing_df = compute_loss_contributors(df, profit_col=kpis["profit_col"], top_n=3)
    if not losing_df.empty:
        dim_col = losing_df.columns[0]
        top_loss_name = str(losing_df.iloc[0][dim_col])
        top_loss_val = abs(float(losing_df.iloc[0]["Net Loss / Profit"]))
        alerts.append(
            f"🚨 Sab se zyada nuqsan '{top_loss_name}' par ho raha hai ({top_loss_val:,.0f} loss)."
        )

    cat_col = _find_matching_col(list(df.columns), ("category", "sub-category", "region", "city"))
    if cat_col and kpis["sales_col"]:
        top_cat = df.groupby(cat_col, dropna=False)[kpis["sales_col"]].sum().idxmax()
        top_val = float(df.groupby(cat_col, dropna=False)[kpis["sales_col"]].sum().max())
        wins.append(f"🏆 Sab se zyada bikri '{top_cat}' se aa rahi hai ({top_val:,.0f}).")

    return {
        "kpis": kpis,
        "wins": wins,
        "alerts": alerts,
        "losing_items": losing_df,
    }
