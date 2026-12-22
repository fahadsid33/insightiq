"""Unit tests for CSV profiler and AST-restricted sandbox executor."""

from __future__ import annotations

import pandas as pd

from src.executor import execute_analysis_code
from src.profiler import format_schema_for_llm, load_csv, profile_dataframe


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Order Date": ["1/5/2017", "2/10/2017", "3/15/2017"],
            "Region": ["West", "East", "West"],
            "Category": ["Technology", "Furniture", "Office Supplies"],
            "Sales": [500.0, 300.0, 200.0],
            "Profit": [120.0, -30.0, 40.0],
        }
    )


def test_load_csv_and_profile(tmp_path) -> None:
    csv_file = tmp_path / "sample.csv"
    _sample_df().to_csv(csv_file, index=False)

    df, date_cols = load_csv(csv_file)
    assert "Order Date" in date_cols
    assert pd.api.types.is_datetime64_any_dtype(df["Order Date"])

    profile = profile_dataframe(df, date_columns=date_cols)
    assert profile["row_count"] == 3
    assert profile["column_count"] == 5
    assert "Sales" in profile["numeric_columns"]
    assert "Region" in profile["categorical_columns"]

    schema_text = format_schema_for_llm(profile)
    assert "Order Date" in schema_text
    assert "Sales" in schema_text


def test_executor_allows_safe_pandas_and_plotly() -> None:
    df = _sample_df()
    code = """```python
agg = df.groupby('Region', as_index=False)['Sales'].sum()
result = agg
fig = px.bar(agg, x='Region', y='Sales', title='Sales by Region')
```"""
    res = execute_analysis_code(code, df)
    assert res.success is True
    assert isinstance(res.result, pd.DataFrame)
    assert res.fig is not None


def test_executor_blocks_unsafe_operations() -> None:
    df = _sample_df()
    unsafe_snippets = [
        "import os\nresult = os.listdir('.')",
        "from pathlib import Path\nresult = Path('.').resolve()",
        "result = open('secret.txt').read()",
        "result = eval('1 + 1')",
        "result = exec('x = 1')",
        "result = df.__class__.__mro__",
        "result = __import__('os').getcwd()",
    ]
    for snippet in unsafe_snippets:
        res = execute_analysis_code(snippet, df)
        assert res.success is False
        assert res.error is not None
        assert "SecurityViolationError" in res.error


def test_executor_reports_runtime_errors_and_missing_result() -> None:
    df = _sample_df()
    res_missing = execute_analysis_code("x = df['Sales'].sum()", df)
    assert res_missing.success is False
    assert "result" in (res_missing.error or "")

    res_key = execute_analysis_code("result = df['MissingColumn'].sum()", df)
    assert res_key.success is False
    assert "KeyError" in (res_key.error or "")


def test_executor_timeout_on_infinite_loop() -> None:
    df = _sample_df()
    res = execute_analysis_code("while True:\n    pass\nresult = 1", df, timeout_seconds=0.4)
    assert res.success is False
    assert res.error is not None
    assert "timed out" in res.error.lower()
