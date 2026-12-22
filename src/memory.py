"""Sliding-window conversation memory for follow-up questions."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass


@dataclass
class ConversationTurn:
    """Single user question and assistant answer stored in memory."""

    question: str
    answer: str
    code: str | None = None


class ConversationMemory:
    """Maintains the last `max_turns` Q&A turns per session_id."""

    def __init__(self, max_turns: int = 5) -> None:
        self.max_turns = max_turns
        self._sessions: dict[str, deque[ConversationTurn]] = defaultdict(
            lambda: deque(maxlen=self.max_turns)
        )

    def add_turn(self, session_id: str, question: str, answer: str, code: str | None = None) -> None:
        """Append a turn to the session buffer."""
        self._sessions[session_id].append(
            ConversationTurn(question=question, answer=answer, code=code)
        )

    def get_turns(self, session_id: str) -> list[ConversationTurn]:
        """Return recent turns in chronological order."""
        return list(self._sessions.get(session_id, ()))

    def clear(self, session_id: str) -> None:
        """Clear memory for a given session."""
        self._sessions.pop(session_id, None)

    def format_for_prompt(self, session_id: str) -> str:
        """Format recent Q&A turns for inclusion in the LLM prompt."""
        turns = self.get_turns(session_id)
        if not turns:
            return "No prior conversation history."

        lines = ["Recent Conversation History (oldest to newest):"]
        for idx, turn in enumerate(turns, start=1):
            lines.append(f"{idx}. User: {turn.question}")
            lines.append(f"   Assistant: {turn.answer[:400]}")
        return "\n".join(lines)
