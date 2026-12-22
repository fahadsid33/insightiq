"""Unit tests for root-cause analyzer, conversation memory, and self-correcting agent."""

from __future__ import annotations

import pandas as pd

from src.llm_agent import InsightIQAgent
from src.logger import QueryLogger
from src.memory import ConversationMemory
from src.root_cause import compute_root_cause, extract_periods_from_question


def _monthly_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Order Date": pd.to_datetime(
                [
                    "2017-02-05",
                    "2017-02-12",
                    "2017-02-20",
                    "2017-03-04",
                    "2017-03-14",
                    "2017-03-22",
                ]
            ),
            "Region": ["West", "East", "South", "West", "East", "South"],
            "Category": [
                "Technology",
                "Furniture",
                "Office Supplies",
                "Technology",
                "Furniture",
                "Office Supplies",
            ],
            "Sales": [1000.0, 500.0, 500.0, 400.0, 400.0, 600.0],
        }
    )


def test_root_cause_math_and_ranking() -> None:
    df = _monthly_df()
    report = compute_root_cause(
        df=df,
        date_col="Order Date",
        metric_col="Sales",
        period_a="2017-02",
        period_b="2017-03",
        dimensions=["Region", "Category"],
    )
    assert report["total_a"] == 2000.0
    assert report["total_b"] == 1400.0
    assert report["abs_change"] == -600.0
    assert report["pct_change"] == -30.0
    assert report["direction"] == "decrease"

    top_region_driver = report["dimensions"]["Region"]["top_drivers"][0]
    assert top_region_driver["segment"] == "West"
    assert top_region_driver["delta"] == -600.0
    assert top_region_driver["contribution_pct"] == 100.0


def test_extract_periods_from_question() -> None:
    periods = ["2017-01", "2017-02", "2017-03"]
    assert extract_periods_from_question("Why did sales drop in March 2017?", periods) == (
        "2017-02",
        "2017-03",
    )
    assert extract_periods_from_question("Compare March vs February", periods) == (
        "2017-02",
        "2017-03",
    )
    assert extract_periods_from_question("Why did sales drop?", periods) == ("2017-02", "2017-03")


def test_conversation_memory_sliding_window() -> None:
    mem = ConversationMemory(max_turns=5)
    for i in range(7):
        mem.add_turn("s1", f"Q{i}", f"A{i}")
    turns = mem.get_turns("s1")
    assert len(turns) == 5
    assert turns[0].question == "Q2"
    assert turns[-1].question == "Q6"


class _MockSelfCorrectingLLM:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        self.calls.append(user_prompt)
        if "Summarize the answer" in system_prompt or "Verified Python/pandas output" in user_prompt or "Summarize the answer" in user_prompt:
            return "Total sales are 3400.00."
        if "Verified Pandas Root-Cause Numbers" in user_prompt:
            return "Sales dropped 30.0% from 2017-02 to 2017-03, led by West (-600)."
        if len(self.calls) == 1:
            return "result = df['WrongColumn'].sum()"
        return "result = float(df['Sales'].sum())"


def test_agent_self_correction_and_root_cause_routing(tmp_path) -> None:
    df = _monthly_df()
    mock_llm = _MockSelfCorrectingLLM()
    agent = InsightIQAgent(
        llm_client=mock_llm,
        logger=QueryLogger(tmp_path / "queries.jsonl"),
    )

    resp = agent.ask("What are total sales?", df=df, session_id="test_sess", date_columns=["Order Date"])
    assert resp.success is True
    assert resp.mode == "codegen"
    assert resp.attempts == 2
    assert resp.raw_result == 3400.0

    rc_resp = agent.ask(
        "Why did sales drop in March 2017?",
        df=df,
        session_id="test_sess",
        date_columns=["Order Date"],
    )
    assert rc_resp.success is True
    assert rc_resp.mode == "root_cause"
    assert rc_resp.root_cause_report is not None
    assert rc_resp.root_cause_report["pct_change"] == -30.0
    assert rc_resp.fig_json is not None
