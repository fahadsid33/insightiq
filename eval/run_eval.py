"""Evaluation runner for InsightIQ with MLflow experiment logging."""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")  # noqa: E402
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")  # noqa: E402

import mlflow  # noqa: E402
import pandas as pd  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

from eval.questions import EvalCase, build_eval_cases
from src.llm_agent import InsightIQAgent
from src.profiler import load_csv

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _extract_numbers(text: str) -> list[float]:
    cleaned = text.replace(",", "")
    matches = re.findall(r"[-+]?\d*\.?\d+", cleaned)
    nums: list[float] = []
    for m in matches:
        try:
            nums.append(float(m))
        except ValueError:
            pass
    return nums


def is_answer_correct(case: EvalCase, expected: Any, response: Any) -> bool:
    """Compare agent output (raw_result, root_cause_report, or answer text) against ground truth."""
    if not response.success:
        return False

    if case.answer_type == "root_cause":
        report = response.root_cause_report
        if not report:
            return False
        actual = float(report.get("pct_change", 0.0))
        return abs(actual - float(expected)) <= max(0.1, abs(float(expected)) * 0.01)

    if case.answer_type == "string":
        target = str(expected).strip().lower()
        raw_str = str(response.raw_result).strip().lower() if response.raw_result is not None else ""
        ans_str = str(response.answer).strip().lower()
        return target in raw_str or target in ans_str

    # Numeric comparison
    expected_num = float(expected)
    tol = max(0.05, abs(expected_num) * 0.015)

    raw_val = response.raw_result
    if isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool):
        if abs(float(raw_val) - expected_num) <= tol:
            return True
    elif hasattr(raw_val, "item"):
        try:
            if abs(float(raw_val.item()) - expected_num) <= tol:
                return True
        except Exception:
            pass
    elif isinstance(raw_val, (pd.Series, pd.DataFrame)):
        for num in _extract_numbers(raw_val.to_string()):
            if abs(num - expected_num) <= tol:
                return True

    for num in _extract_numbers(response.answer):
        if abs(num - expected_num) <= tol:
            return True
    return False


def run_evaluation(
    dataset_path: Path,
    dry_run: bool = False,
    log_mlflow: bool = True,
    limit: int | None = None,
    delay_seconds: float = 1.5,
) -> dict[str, Any]:
    """Run all evaluation questions and optionally log metrics/artifacts to MLflow."""
    df, date_cols = load_csv(dataset_path)
    cases = build_eval_cases()
    if limit is not None:
        cases = cases[:limit]

    agent = None if dry_run else InsightIQAgent()
    results: list[dict[str, Any]] = []
    latencies: list[float] = []
    first_try_count = 0
    self_corrected_count = 0
    correct_count = 0

    for idx, case in enumerate(cases):
        expected = case.ground_truth_fn(df)
        if dry_run:
            t0 = time.perf_counter()
            if case.category == "root_cause":
                temp_agent = InsightIQAgent()
                resp = temp_agent.ask(case.question, df=df, session_id="eval", date_columns=date_cols)
                passed = is_answer_correct(case, expected, resp)
                attempts = resp.attempts
                error = resp.error
                actual = resp.root_cause_report.get("pct_change") if resp.root_cause_report else resp.answer
            else:
                passed = expected is not None
                attempts = 1
                error = None
                actual = expected
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        else:
            if idx > 0 and delay_seconds > 0:
                time.sleep(delay_seconds)
            assert agent is not None
            resp = agent.ask(case.question, df=df, session_id=f"eval_{case.id}", date_columns=date_cols)
            passed = is_answer_correct(case, expected, resp)
            latency_ms = resp.latency_ms
            attempts = resp.attempts
            error = resp.error
            actual = resp.raw_result if resp.raw_result is not None else resp.answer

        if passed:
            correct_count += 1
            if attempts == 1:
                first_try_count += 1
            else:
                self_corrected_count += 1

        latencies.append(latency_ms)
        results.append(
            {
                "id": case.id,
                "category": case.category,
                "question": case.question,
                "expected": expected,
                "actual": actual,
                "passed": passed,
                "attempts": attempts,
                "latency_ms": latency_ms,
                "error": error,
            }
        )

    total = len(cases)
    accuracy = round(correct_count / total, 4) if total else 0.0
    avg_latency_ms = round(sum(latencies) / total, 2) if total else 0.0
    first_try_rate = round(first_try_count / total, 4) if total else 0.0
    self_correction_rate = round(self_corrected_count / total, 4) if total else 0.0

    summary = {
        "mode": "dry_run" if dry_run else "groq_live",
        "dataset": str(dataset_path),
        "total_questions": total,
        "correct_count": correct_count,
        "accuracy": accuracy,
        "accuracy_pct": round(accuracy * 100, 2),
        "avg_latency_ms": avg_latency_ms,
        "first_try_rate": first_try_rate,
        "self_correction_rate": self_correction_rate,
        "results": results,
    }

    report_filename = "eval_report.json" if dry_run else "eval_report_live.json"
    report_path = PROJECT_ROOT / "eval" / report_filename
    report_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    if log_mlflow:
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
        tracking_uri = os.getenv("MLFLOW_TRACKING_URI") or (PROJECT_ROOT / "mlruns").as_uri()
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment("InsightIQ-Evaluation")
        with mlflow.start_run(run_name=f"eval_{summary['mode']}"):
            mlflow.log_params(
                {
                    "mode": summary["mode"],
                    "dataset": dataset_path.name,
                    "model": os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
                    "total_questions": total,
                }
            )
            mlflow.log_metrics(
                {
                    "accuracy": accuracy,
                    "correct_count": correct_count,
                    "avg_latency_ms": avg_latency_ms,
                    "first_try_rate": first_try_rate,
                    "self_correction_rate": self_correction_rate,
                }
            )
            mlflow.log_artifact(str(report_path))

    return summary


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Run InsightIQ 30-question evaluation")
    parser.add_argument(
        "--data",
        default=str(PROJECT_ROOT / os.getenv("INSIGHTIQ_DATASET_PATH", "data/superstore.csv")),
        help="Path to CSV dataset",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify all 30 ground-truth functions and deterministic root-cause cases without Groq API calls",
    )
    parser.add_argument("--no-mlflow", action="store_true", help="Skip MLflow logging")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of questions")
    parser.add_argument(
        "--delay",
        type=float,
        default=1.5,
        help="Delay in seconds between questions in live mode to avoid Groq rate limits",
    )
    args = parser.parse_args()

    api_key = os.getenv("GROQ_API_KEY", "")
    if not args.dry_run and (not api_key or api_key == "your_groq_api_key_here"):
        raise SystemExit(
            "GROQ_API_KEY is not set in .env! Add your free key from https://console.groq.com/keys "
            "to insightiq/.env, or run with `--dry-run` to test offline."
        )

    summary = run_evaluation(
        dataset_path=Path(args.data),
        dry_run=args.dry_run,
        log_mlflow=not args.no_mlflow,
        limit=args.limit,
        delay_seconds=args.delay,
    )
    print(
        f"Eval [{summary['mode']}]: {summary['correct_count']}/{summary['total_questions']} "
        f"({summary['accuracy_pct']}%) | Avg latency: {summary['avg_latency_ms']} ms | "
        f"First-try rate: {summary['first_try_rate'] * 100:.1f}% | "
        f"Self-correction rate: {summary['self_correction_rate'] * 100:.1f}%"
    )
    failed = [r for r in summary["results"] if not r["passed"]]
    if failed:
        print("\nFailed Questions:")
        for item in failed:
            print(
                f"  - [Q{item['id']}] {item['question']}\n"
                f"    Expected: {item['expected']} | Actual: {item.get('actual')} | Error: {item.get('error')}"
            )
    else:
        print("All evaluation questions passed!")


if __name__ == "__main__":
    main()
