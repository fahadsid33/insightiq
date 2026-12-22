"""Verify app.py renders twice with superstore.csv loaded without duplicate element IDs."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.profiler import load_tabular_file

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "superstore.csv"


def test_no_duplicate_ids_on_rerun() -> None:
    df, date_cols = load_tabular_file(DATA_PATH)
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30)
    at.session_state["df"] = df
    at.session_state["date_columns"] = date_cols
    at.session_state["dataset_name"] = "superstore.csv"

    at.run()
    assert len(at.exception) == 0, f"First run raised: {at.exception}"

    # Second run simulates user rerun / interaction
    at.run()
    assert len(at.exception) == 0, f"Rerun raised: {at.exception}"
