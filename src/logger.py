"""Structured JSONL query logger for monitoring latency and success rates."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class QueryLogger:
    """Appends structured query telemetry records to a JSONL file."""

    def __init__(self, log_path: str | Path = "logs/queries.jsonl") -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(
        self,
        *,
        question: str,
        session_id: str,
        mode: str,
        success: bool,
        latency_ms: float,
        attempts: int = 1,
        error: str | None = None,
        timings: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """Write a single query log entry and return it."""
        entry: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "session_id": session_id,
            "question": question,
            "mode": mode,
            "success": success,
            "latency_ms": round(latency_ms, 2),
            "attempts": attempts,
            "error": error,
        }
        if timings:
            entry["timings"] = {k: round(float(v), 2) for k, v in timings.items()}
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry

    def log_feature(
        self,
        *,
        feature: str,
        latency_ms: float,
        success: bool,
        session_id: str = "default",
        error: str | None = None,
        detail: str = "",
    ) -> dict[str, Any]:
        """Log a feature module or API call (feature name, latency, success/fail) for monitoring."""
        return self.log(
            question=detail or f"[feature] {feature}",
            session_id=session_id,
            mode=f"feature:{feature}",
            success=success,
            latency_ms=latency_ms,
            attempts=1,
            error=error,
        )

    def read_recent(self, limit: int = 50) -> list[dict[str, Any]]:
        """Read the most recent `limit` log entries."""
        if not self.log_path.exists():
            return []
        lines = self.log_path.read_text(encoding="utf-8").splitlines()
        records = [json.loads(line) for line in lines[-limit:] if line.strip()]
        return list(reversed(records))


class TelegramActivityLogger:
    """Appends incoming Telegram messages, voice notes, files, and AI replies to JSONL."""

    def __init__(self, log_path: str | Path = "logs/telegram_activity.jsonl") -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log_event(
        self,
        *,
        chat_id: str,
        event_type: str,  # file_upload | text_message | voice_message
        user_label: str = "",
        question: str = "",
        answer: str = "",
        filename: str = "",
        has_voice_reply: bool = False,
        has_chart: bool = False,
    ) -> dict[str, Any]:
        """Record a Telegram interaction event with UTC timestamp."""
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "chat_id": str(chat_id),
            "user_label": user_label or f"User {chat_id}",
            "event_type": event_type,
            "filename": filename,
            "question": question,
            "answer": answer,
            "has_voice_reply": has_voice_reply,
            "has_chart": has_chart,
        }
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry

    def log_feature(
        self,
        *,
        feature: str,
        latency_ms: float,
        success: bool,
        session_id: str = "default",
        error: str | None = None,
        detail: str = "",
    ) -> dict[str, Any]:
        """Log a feature module or API call (feature name, latency, success/fail) for monitoring."""
        return self.log(
            question=detail or f"[feature] {feature}",
            session_id=session_id,
            mode=f"feature:{feature}",
            success=success,
            latency_ms=latency_ms,
            attempts=1,
            error=error,
        )

    def read_recent(self, limit: int = 100) -> list[dict[str, Any]]:
        """Read the most recent `limit` Telegram activity records (newest first)."""
        if not self.log_path.exists():
            return []
        lines = self.log_path.read_text(encoding="utf-8").splitlines()
        records = [json.loads(line) for line in lines[-limit:] if line.strip()]
        return list(reversed(records))

    def list_chat_ids(self, limit: int = 200) -> list[str]:
        """Return unique Telegram chat IDs seen in recent activity (newest first)."""
        seen: set[str] = set()
        chat_ids: list[str] = []
        for rec in self.read_recent(limit=limit):
            cid = str(rec.get("chat_id", "")).strip()
            if cid and cid not in seen:
                seen.add(cid)
                chat_ids.append(cid)
        return chat_ids
