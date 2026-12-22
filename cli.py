"""Interactive terminal CLI for InsightIQ (Day 1 quick verification & Q&A)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv

from src.llm_agent import InsightIQAgent
from src.profiler import format_schema_for_llm, load_csv, profile_dataframe


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="InsightIQ Terminal CLI")
    parser.add_argument(
        "--data",
        default=os.getenv("INSIGHTIQ_DATASET_PATH", "data/superstore.csv"),
        help="Path to CSV dataset",
    )
    parser.add_argument("--question", "-q", help="Run a single question and exit")
    args = parser.parse_args()

    csv_path = Path(args.data)
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    df, date_cols = load_csv(csv_path)
    profile = profile_dataframe(df, date_columns=date_cols)
    print(format_schema_for_llm(profile))
    print("-" * 60)

    agent = InsightIQAgent()

    if args.question:
        resp = agent.ask(args.question, df=df, date_columns=date_cols)
        print(f"Mode: {resp.mode} | Attempts: {resp.attempts} | Latency: {resp.latency_ms} ms")
        print(f"\nCode:\n{resp.code}\n")
        print(f"Answer:\n{resp.answer}")
        return

    print("InsightIQ CLI ready. Type a question (or 'exit' to quit).")
    while True:
        try:
            question = input("\nAsk> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question or question.lower() in {"exit", "quit"}:
            break
        resp = agent.ask(question, df=df, date_columns=date_cols)
        print(f"\n[{resp.mode} | {resp.attempts} try | {resp.latency_ms} ms]")
        print(resp.answer)
        if resp.code:
            print(f"\n--- Code ---\n{resp.code}")


if __name__ == "__main__":
    main()
