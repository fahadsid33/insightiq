"""Integration tests for FastAPI endpoints and evaluation ground truth."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from api.main import app
from eval.questions import build_eval_cases
from src.profiler import load_csv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "superstore.csv"


def test_fastapi_health_profile_and_root_cause() -> None:
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    profile = client.get("/profile")
    assert profile.status_code == 200
    body = profile.json()
    assert body["profile"]["row_count"] > 1000
    periods = body["root_cause_defaults"]["periods"]
    assert len(periods) >= 2

    rc = client.post(
        "/root-cause",
        json={"period_a": periods[-2], "period_b": periods[-1]},
    )
    assert rc.status_code == 200
    rc_data = rc.json()
    assert rc_data["success"] is True
    assert rc_data["root_cause_report"]["period_a"] == periods[-2]
    assert rc_data["root_cause_report"]["period_b"] == periods[-1]


def test_eval_30_ground_truth_cases_execute_cleanly() -> None:
    df, _ = load_csv(DATA_PATH)
    cases = build_eval_cases()
    assert len(cases) == 38
    for case in cases:
        val = case.ground_truth_fn(df)
        assert val is not None, f"Case {case.id} returned None"


def test_basic_auth_middleware(monkeypatch) -> None:
    monkeypatch.setenv("APP_PASSWORD", "topsecret123")
    client = TestClient(app)

    resp_unauth = client.get("/logs")
    assert resp_unauth.status_code == 401
    assert "www-authenticate" in resp_unauth.headers

    resp_wrong = client.get("/health", auth=("admin", "wrong"))
    assert resp_wrong.status_code == 401

    resp_ok = client.get("/logs", auth=("admin", "topsecret123"))
    assert resp_ok.status_code == 200

    resp_root = client.get("/", auth=("admin", "topsecret123"))
    assert resp_root.status_code == 200
    assert "InsightIQ" in resp_root.text
