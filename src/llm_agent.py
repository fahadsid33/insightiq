"""Core InsightIQ agent orchestrating Groq LLM code generation, self-correction, memory, and root-cause narration."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.executor import ExecutionResult, execute_analysis_code
from src.logger import QueryLogger
from src.memory import ConversationMemory
from src.profiler import format_schema_for_llm, profile_dataframe
from src.root_cause import (
    compute_root_cause,
    detect_root_cause_columns,
    extract_periods_from_question,
    format_human_root_cause,
    is_root_cause_question,
    list_available_periods,
)
from src.trust import check_missing_concept, compute_confidence_badge, verify_numeric_result

DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"

RECOMMENDED_GROQ_MODELS = [
    "llama-3.3-70b-versatile",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "groq/compound",
    "llama-3.1-8b-instant",
]

_NON_CHAT_MODEL_TOKENS = ("whisper", "tts", "orpheus", "guard", "safeguard", "playai")


def fetch_available_groq_models(api_key: str) -> list[str]:
    """Query Groq API for chat-capable models accessible by `api_key`."""
    if not api_key or api_key == "your_groq_api_key_here":
        return list(RECOMMENDED_GROQ_MODELS)
    try:
        from groq import Groq

        client = Groq(api_key=api_key)
        response = client.models.list()
        ids = [
            m.id
            for m in getattr(response, "data", [])
            if getattr(m, "id", None)
            and not any(tok in m.id.lower() for tok in _NON_CHAT_MODEL_TOKENS)
        ]
        if not ids:
            return list(RECOMMENDED_GROQ_MODELS)
        # Put recommended active models first, then remaining models alphabetically
        prioritized = [m for m in RECOMMENDED_GROQ_MODELS if m in ids]
        remaining = sorted(m for m in ids if m not in prioritized)
        return prioritized + remaining
    except Exception:
        return list(RECOMMENDED_GROQ_MODELS)


class LLMClientProtocol(Protocol):
    """Minimal chat completion interface so tests can inject a mock client."""

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        """Return the model's text response."""


class LangChainGroqClient:
    """Wrapper around LangChain's ChatGroq for InsightIQ prompts."""

    def __init__(self, api_key: str, model: str = DEFAULT_GROQ_MODEL, temperature: float = 0.0) -> None:
        from langchain_core.messages import HumanMessage, SystemMessage
        from langchain_groq import ChatGroq

        self._system_cls = SystemMessage
        self._human_cls = HumanMessage
        self._llm = ChatGroq(
            api_key=api_key,
            model=model,
            temperature=temperature,
        )

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        response = self._llm.invoke(
            [
                self._system_cls(content=system_prompt),
                self._human_cls(content=user_prompt),
            ]
        )
        content = response.content
        if isinstance(content, list):
            return "\n".join(str(part) for part in content)
        return str(content)


DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"


class GeminiRESTClient:
    """Google Gemini REST API client for InsightIQ primary/backup routing."""

    def __init__(self, api_key: str, model: str = DEFAULT_GEMINI_MODEL) -> None:
        self.api_key = api_key
        self.model = model

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {"temperature": 0.0},
        }
        resp = httpx.post(url, params={"key": self.api_key}, json=payload, timeout=45.0)
        resp.raise_for_status()
        data = resp.json()
        candidates = data.get("candidates", [])
        if not candidates:
            raise RuntimeError("Gemini returned no candidates.")
        parts = candidates[0].get("content", {}).get("parts", [])
        return "\n".join(str(p.get("text", "")) for p in parts).strip()


CODEGEN_SYSTEM_PROMPT = """You are InsightIQ, an expert Python & Pandas business data analyst.
You answer user questions in English by writing clean, safe Python code using a pre-loaded pandas DataFrame named `df`.

STRICT RULES:
1. Output ONLY executable Python code. No prose before or after.
2. Do NOT write any `import` statements. The following are ALREADY loaded: `pd` (pandas), `np` (numpy), `px` (plotly.express), `go` (plotly.graph_objects), and `df` (pandas.DataFrame).
3. Never use `open`, `os`, `sys`, `exec`, `eval`, `getattr`, or any attribute starting with `_`.
4. Use exact column names from the schema provided. Date columns listed in the schema are ALREADY `datetime64`—use `.dt` directly (e.g. `df['Order Date'].dt.month`, `df['Order Date'].dt.to_period('M')`).
5. Always assign your final answer to a variable named `result` (a scalar number, string, Series, or DataFrame).
6. If the user asks for a chart/plot/trend/comparison, OR if `result` is a DataFrame/Series with 2-30 rows that benefits from visualization, also create a Plotly figure in `fig` (using `px` or `go`). Otherwise set `fig = None`.
7. For follow-up questions (e.g., "and for West?", "aur Lahore ka?"), use the Recent Conversation History to resolve context.
"""

EXPLAIN_SYSTEM_PROMPT = """You are InsightIQ, a helpful business data analyst.
Given a user's question and verified Python/pandas output (or verified root-cause numbers), write a concise, clear, accurate business explanation in 2-5 sentences.
Always reply in clear English only.
CRITICAL: Never invent or alter numbers. Quote only the exact figures provided in the verified data."""

SIMPLE_EXPLAIN_SYSTEM_PROMPT = """You are InsightIQ, a friendly business assistant helping an everyday business owner who does NOT read complex charts or technical terms.
RULES:
1. Explain the answer using natural, warm, everyday paragraphs and plain numbers (use commas like 2,297,201 or 185,000).
2. NEVER use technical words like DataFrame, pandas, SQL, variance, correlation, standard deviation, query, Metric, Dimension, Driver, Offset, Delta, Share of change, or Percentage change.
3. NEVER tell the user to "look at the chart" — write every key number directly in text so they understand the full answer just by reading the numbers.
4. For comparisons / root-cause explanations:
   - Start with the overall result (which period compared to which, percentage & actual before/after values).
   - Explain which region or category improved and which declined, with exact numbers.
   - Explain the main reason for the increase or decrease and finish with a short helpful takeaway.
5. Always reply in simple, clear, everyday English only (never use Roman Urdu or Urdu script).
6. CRITICAL: Quote ONLY the exact verified numbers provided. Do not invent reasons unsupported by the data."""


def transcribe_voice_groq(
    audio_bytes: bytes,
    filename: str = "voice.ogg",
    api_key: str | None = None,
    model: str | None = None,
) -> str:
    """Transcribe a Telegram/voice audio clip using Groq Whisper."""
    key = api_key or os.getenv("GROQ_API_KEY", "")
    if not key or key == "your_groq_api_key_here":
        raise ValueError("GROQ_API_KEY is missing. Set it in `.env` to transcribe voice messages.")

    from groq import Groq

    whisper_model = model or os.getenv("GROQ_WHISPER_MODEL", "whisper-large-v3-turbo")
    client = Groq(api_key=key)
    transcription = client.audio.transcriptions.create(
        file=(filename, audio_bytes),
        model=whisper_model,
        response_format="text",
    )
    return str(transcription).strip()


def serialize_result_value(result: Any) -> tuple[str, Any]:
    """Convert a pandas/numpy/python result into `(result_type, json_safe_payload)`."""
    if result is None:
        return "none", None

    if isinstance(result, pd.Series):
        df_out = result.reset_index()
        df_out.columns = [str(c) for c in df_out.columns]
        return "table", df_out.head(100).fillna("").to_dict(orient="records")

    if isinstance(result, pd.DataFrame):
        df_out = result.copy()
        if not isinstance(df_out.index, pd.RangeIndex):
            df_out = df_out.reset_index()
        df_out.columns = [str(c) for c in df_out.columns]
        for col in df_out.columns:
            if pd.api.types.is_datetime64_any_dtype(df_out[col]):
                df_out[col] = df_out[col].dt.strftime("%Y-%m-%d")
        return "table", df_out.head(100).fillna("").to_dict(orient="records")

    if hasattr(result, "item"):
        return "scalar", result.item()

    if isinstance(result, (int, float, str, bool)):
        return "scalar", result

    return "text", str(result)


def format_result_preview(result: Any) -> str:
    """Create a compact text representation of `result` for LLM narration or fallback."""
    if isinstance(result, pd.DataFrame):
        return result.head(15).to_string(index=False)
    if isinstance(result, pd.Series):
        return result.head(15).to_string()
    if isinstance(result, float):
        return f"{result:,.2f}"
    return str(result)


def build_root_cause_figure(report: dict[str, Any]) -> go.Figure | None:
    """Create a horizontal bar chart of the top dimension drivers from a root-cause report."""
    dimensions = report.get("dimensions", {})
    if not dimensions:
        return None

    # Prefer Category or Region or first available dimension
    chosen_dim = next(iter(dimensions.keys()))
    for preferred in ("Category", "Sub-Category", "Region"):
        if preferred in dimensions and dimensions[preferred].get("top_drivers"):
            chosen_dim = preferred
            break

    drivers = dimensions[chosen_dim].get("top_drivers", [])
    offsets = dimensions[chosen_dim].get("top_offsets", [])
    combined = drivers + offsets
    if not combined:
        return None

    chart_df = pd.DataFrame(combined).sort_values("delta")
    chart_df["Impact"] = chart_df["delta"].apply(lambda x: "Negative" if x < 0 else "Positive")
    fig = px.bar(
        chart_df,
        x="delta",
        y="segment",
        orientation="h",
        color="Impact",
        color_discrete_map={"Negative": "#ef4444", "Positive": "#22c55e"},
        title=(
            f"{report['metric_col']} Change Drivers by {chosen_dim} "
            f"({report['period_a']} vs {report['period_b']})"
        ),
        labels={"delta": f"{report['metric_col']} Delta", "segment": chosen_dim},
    )
    fig.update_layout(
        height=380,
        margin=dict(l=20, r=20, t=50, b=20),
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.03)",
    )
    return fig


@dataclass
class AgentResponse:
    """Structured output returned by `InsightIQAgent.ask`."""

    question: str
    answer: str
    mode: str
    success: bool
    code: str = ""
    attempts: int = 1
    result_type: str = "none"
    result_data: Any = None
    fig_json: str | None = None
    root_cause_report: dict[str, Any] | None = None
    latency_ms: float = 0.0
    error: str | None = None
    confidence: str = "High"
    verification: dict[str, Any] | None = None
    timings: dict[str, float] | None = None
    raw_result: Any = field(default=None, repr=False)
    raw_fig: go.Figure | None = field(default=None, repr=False)


class InsightIQAgent:
    """Coordinates profiling, Groq codegen with self-correction, root-cause analysis, and memory."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        max_retries: int = 3,
        llm_client: LLMClientProtocol | None = None,
        memory: ConversationMemory | None = None,
        logger: QueryLogger | None = None,
        gemini_api_key: str | None = None,
        primary_provider: str | None = None,
        backup_provider: str | None = None,
    ) -> None:
        self.api_key = api_key or os.getenv("GROQ_API_KEY", "")
        self.gemini_api_key = gemini_api_key or os.getenv("GEMINI_API_KEY", "")
        self.primary_provider = (primary_provider or os.getenv("PRIMARY_AI_PROVIDER", "groq")).lower()
        self.backup_provider = (backup_provider or os.getenv("BACKUP_AI_PROVIDER", "gemini")).lower()
        self.model = model or os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)
        self.codegen_model = os.getenv("GROQ_CODEGEN_MODEL", "") or self.model
        self.max_retries = max_retries
        self._injected_llm = llm_client is not None
        self._llm_client = llm_client
        self._llm_client_key = self.api_key
        self._llm_client_model = self.model
        self.memory = memory or ConversationMemory(max_turns=5)
        self.logger = logger or QueryLogger()
        self._answer_cache: dict[str, AgentResponse] = {}

    def _build_provider_client(self, provider: str) -> LLMClientProtocol:
        if provider == "gemini":
            g_key = (self.gemini_api_key or "").strip()
            if not g_key or g_key == "your_gemini_api_key_here":
                raise ValueError("GEMINI_API_KEY is missing. Save it in API Management.")
            return GeminiRESTClient(api_key=g_key)

        k = (self.api_key or "").strip()
        if not k or k == "your_groq_api_key_here":
            raise ValueError(
                "GROQ_API_KEY is missing. Set it in `.env` or save it in API Management."
            )
        if (
            self._llm_client is None
            or self._llm_client_key != k
            or self._llm_client_model != self.model
        ):
            self._llm_client = LangChainGroqClient(api_key=k, model=self.model)
            self._llm_client_key = k
            self._llm_client_model = self.model
        return self._llm_client

    def _get_llm(self) -> LLMClientProtocol:
        if self._injected_llm and self._llm_client is not None:
            return self._llm_client
        try:
            return self._build_provider_client(self.primary_provider)
        except ValueError:
            if self.backup_provider in {"groq", "gemini"} and self.backup_provider != self.primary_provider:
                return self._build_provider_client(self.backup_provider)
            raise

    def _complete_with_fallback(
        self,
        system_prompt: str,
        user_prompt: str,
        model_override: str | None = None,
    ) -> str:
        """Call Primary AI provider, auto-falling back across Groq models and Backup AI provider."""
        if self._injected_llm and self._llm_client is not None:
            return self._llm_client.complete(system_prompt, user_prompt)

        saved_model = self.model
        if model_override:
            self.model = model_override

        providers: list[str] = []
        for p in (self.primary_provider, self.backup_provider):
            if p in {"groq", "gemini"} and p not in providers:
                providers.append(p)

        last_exc: Exception | None = None
        try:
            for provider in providers:
                try:
                    client = self._build_provider_client(provider)
                except ValueError as exc:
                    last_exc = exc
                    continue
                try:
                    return client.complete(system_prompt, user_prompt)
                except Exception as exc:
                    last_exc = exc
                    msg = str(exc).lower()
                    is_model_err = provider == "groq" and (
                        "model_decommissioned" in msg or "model_not_found" in msg or "does not exist" in msg
                    )
                    if is_model_err:
                        candidates = [m for m in fetch_available_groq_models(self.api_key) if m != self.model]
                        for fallback_model in candidates[:3]:
                            try:
                                self.model = fallback_model
                                return self._build_provider_client("groq").complete(system_prompt, user_prompt)
                            except Exception as inner_exc:
                                last_exc = inner_exc
                    # Otherwise try backup provider
                    continue
        finally:
            if model_override:
                self.model = saved_model

        if last_exc is not None:
            raise last_exc
        raise ValueError("No AI provider configured.")

    @staticmethod
    def _dataset_cache_key(
        question: str,
        df: pd.DataFrame,
        simple_mode: bool,
        force_mode: str | None,
        last_turn_q: str,
    ) -> str:
        """Build a lightweight cache key without hashing the entire DataFrame."""
        first_vals = tuple(str(v) for v in df.iloc[0].tolist()[:5]) if len(df) > 0 else ()
        last_vals = tuple(str(v) for v in df.iloc[-1].tolist()[:5]) if len(df) > 0 else ()
        sig = (
            question.strip().lower(),
            df.shape,
            tuple(str(c) for c in df.columns),
            first_vals,
            last_vals,
            bool(simple_mode),
            force_mode or "",
            last_turn_q.strip().lower(),
        )
        return repr(sig)

    @staticmethod
    def _template_answer(
        question: str,
        raw_result: Any,
        result_type: str,
        preview: str,
        simple_mode: bool,
    ) -> str | None:
        """Return a fast template sentence for scalars and small tables to skip explanation LLM."""
        if result_type == "scalar":
            if isinstance(raw_result, float) or (hasattr(raw_result, "item") and isinstance(raw_result.item(), float)):
                val = float(raw_result.item() if hasattr(raw_result, "item") else raw_result)
                formatted = f"{val:,.2f}"
            elif isinstance(raw_result, int) and not isinstance(raw_result, bool):
                formatted = f"{raw_result:,}"
            elif hasattr(raw_result, "item") and isinstance(raw_result.item(), int) and not isinstance(raw_result.item(), bool):
                formatted = f"{int(raw_result.item()):,}"
            else:
                formatted = str(raw_result)
            if simple_mode:
                return f"Aapke sawal ka jawab yeh hai: **{formatted}**."
            return f"The result for your question is **{formatted}**."

        if isinstance(raw_result, (pd.Series, pd.DataFrame)):
            rows = len(raw_result)
            cols = 1 if isinstance(raw_result, pd.Series) else len(raw_result.columns)
            if 0 < rows <= 10 and cols <= 6:
                header = "Yahan mutalliq nataij hain:" if simple_mode else "Here are the computed results:"
                return f"{header}\n\n{preview}"
        return None

    def ask(
        self,
        question: str,
        df: pd.DataFrame,
        session_id: str = "default",
        date_columns: list[str] | None = None,
        force_mode: str | None = None,
        simple_mode: bool = True,
    ) -> AgentResponse:
        """Answer a natural-language business question against `df`."""
        start = time.perf_counter()

        turns = self.memory.get_turns(session_id)
        last_turn_q = turns[-1].question if turns else ""
        cache_key = self._dataset_cache_key(question, df, simple_mode, force_mode, last_turn_q)
        if not self._injected_llm and cache_key in self._answer_cache:
            cached = self._answer_cache[cache_key]
            hit_ms = round((time.perf_counter() - start) * 1000.0, 2)
            resp = AgentResponse(
                question=question,
                answer=cached.answer,
                mode=cached.mode,
                success=cached.success,
                code=cached.code,
                attempts=cached.attempts,
                result_type=cached.result_type,
                result_data=cached.result_data,
                fig_json=cached.fig_json,
                root_cause_report=cached.root_cause_report,
                latency_ms=hit_ms,
                error=cached.error,
                confidence=cached.confidence,
                verification=cached.verification,
                timings={"cache_hit": 1.0, "total_ms": hit_ms},
                raw_result=cached.raw_result,
                raw_fig=cached.raw_fig,
            )
            self.logger.log(
                question=question,
                session_id=session_id,
                mode=resp.mode,
                success=resp.success,
                latency_ms=resp.latency_ms,
                attempts=resp.attempts,
                error=resp.error,
                timings=resp.timings,
            )
            return resp

        if force_mode == "root_cause" or (force_mode is None and is_root_cause_question(question)):
            response = self._handle_root_cause(
                question, df, session_id, date_columns, simple_mode=simple_mode
            )
        else:
            response = self._handle_codegen(
                question, df, session_id, date_columns, simple_mode=simple_mode
            )

        response.latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        if response.success:
            self.memory.add_turn(
                session_id=session_id,
                question=question,
                answer=response.answer,
                code=response.code,
            )
            if not self._injected_llm:
                if len(self._answer_cache) >= 64:
                    self._answer_cache.pop(next(iter(self._answer_cache)))
                self._answer_cache[cache_key] = response

        self.logger.log(
            question=question,
            session_id=session_id,
            mode=response.mode,
            success=response.success,
            latency_ms=response.latency_ms,
            attempts=response.attempts,
            error=response.error,
            timings=response.timings,
        )
        return response

    def run_explicit_root_cause(
        self,
        df: pd.DataFrame,
        date_col: str,
        metric_col: str,
        period_a: str,
        period_b: str,
        dimensions: list[str] | None = None,
        question: str | None = None,
        simple_mode: bool = True,
    ) -> AgentResponse:
        """Run deterministic root-cause analysis for explicit periods and narrate with Groq if configured."""
        start = time.perf_counter()
        query_text = question or f"Explain {metric_col} change from {period_a} to {period_b}"
        try:
            report = compute_root_cause(
                df=df,
                date_col=date_col,
                metric_col=metric_col,
                period_a=period_a,
                period_b=period_b,
                dimensions=dimensions,
            )
            fig = build_root_cause_figure(report)
            answer = self._narrate_root_cause(query_text, report, simple_mode=simple_mode)
            latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
            self.logger.log(
                question=query_text,
                session_id="root_cause_tool",
                mode="root_cause",
                success=True,
                latency_ms=latency_ms,
                attempts=1,
            )
            return AgentResponse(
                question=query_text,
                answer=answer,
                mode="root_cause",
                success=True,
                code=f"# Deterministic pandas root-cause analyzer: {metric_col} ({period_a} vs {period_b})",
                attempts=1,
                result_type="root_cause",
                result_data=report,
                fig_json=fig.to_json() if fig is not None else None,
                root_cause_report=report,
                latency_ms=latency_ms,
                raw_result=report,
                raw_fig=fig,
            )
        except Exception as exc:
            latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
            return AgentResponse(
                question=query_text,
                answer=f"Could not complete root-cause analysis: {exc}",
                mode="root_cause",
                success=False,
                latency_ms=latency_ms,
                error=str(exc),
            )

    def _handle_root_cause(
        self,
        question: str,
        df: pd.DataFrame,
        session_id: str,
        date_columns: list[str] | None,
        simple_mode: bool = True,
    ) -> AgentResponse:
        date_col, metric_col, dimensions = detect_root_cause_columns(df, date_columns)
        if not date_col or not metric_col:
            # Fall back to general pandas codegen if dataset lacks date/metric columns
            return self._handle_codegen(
                question, df, session_id, date_columns, simple_mode=simple_mode
            )

        # Allow question to mention Profit/Quantity instead of default Sales
        q_lower = question.lower()
        for col in df.columns:
            if pd.api.types.is_numeric_dtype(df[col]) and col.lower() in q_lower:
                metric_col = col
                break

        periods = list_available_periods(df, date_col, freq="M")
        pair = extract_periods_from_question(question, periods)
        if pair is None:
            return self._handle_codegen(
                question, df, session_id, date_columns, simple_mode=simple_mode
            )

        period_a, period_b = pair
        try:
            report = compute_root_cause(
                df=df,
                date_col=date_col,
                metric_col=metric_col,
                period_a=period_a,
                period_b=period_b,
                dimensions=dimensions,
            )
        except Exception:
            return self._handle_codegen(
                question, df, session_id, date_columns, simple_mode=simple_mode
            )

        fig = build_root_cause_figure(report)
        answer = self._narrate_root_cause(question, report, simple_mode=simple_mode)
        return AgentResponse(
            question=question,
            answer=answer,
            mode="root_cause",
            success=True,
            code=(
                f"# Deterministic pandas root-cause analyzer\n"
                f"# Date: {date_col} | Metric: {metric_col} | Periods: {period_a} -> {period_b}"
            ),
            attempts=1,
            result_type="root_cause",
            result_data=report,
            fig_json=fig.to_json() if fig is not None else None,
            root_cause_report=report,
            raw_result=report,
            raw_fig=fig,
        )

    def _narrate_root_cause(
        self, question: str, report: dict[str, Any], simple_mode: bool = True
    ) -> str:
        human_fallback = format_human_root_cause(report, question)
        sys_prompt = SIMPLE_EXPLAIN_SYSTEM_PROMPT if simple_mode else EXPLAIN_SYSTEM_PROMPT
        try:
            prompt = (
                f"User Question: {question}\n\n"
                f"Verified Pandas Root-Cause Numbers:\n{report['summary_text']}\n\n"
                f"Human-Friendly Baseline Summary:\n{human_fallback}\n\n"
                "Rewrite this in natural, human-friendly English only. Start with the overall result, mention which "
                "region/category improved and which declined with exact numbers and percentages, "
                "state the main reason, and avoid ALL technical terms (no Metric, Dimension, Driver, "
                "Offset, Delta, Share of change). Use ONLY the verified numbers above."
            )
            return self._complete_with_fallback(sys_prompt, prompt).strip()
        except Exception:
            # Deterministic human-friendly fallback if API key is missing or rate-limited
            return human_fallback

    def _handle_codegen(
        self,
        question: str,
        df: pd.DataFrame,
        session_id: str,
        date_columns: list[str] | None,
        simple_mode: bool = True,
    ) -> AgentResponse:
        missing_info = check_missing_concept(question, df, lang="en")
        if missing_info.get("missing"):
            return AgentResponse(
                question=question,
                answer=missing_info["message"],
                mode="trust_refusal",
                success=False,
                confidence="Low",
                verification={"status": "missing_data", **missing_info},
                error=missing_info["message"],
            )

        try:
            self._get_llm()
        except ValueError as exc:
            return AgentResponse(
                question=question,
                answer=str(exc),
                mode="codegen",
                success=False,
                confidence="Low",
                error=str(exc),
            )

        profile = profile_dataframe(df, date_columns=date_columns, sample_rows=3)
        schema_text = format_schema_for_llm(profile)
        memory_text = self.memory.format_for_prompt(session_id)

        base_prompt = (
            f"{schema_text}\n\n"
            f"{memory_text}\n\n"
            f"Current User Question: {question}\n\n"
            "Write Python code now (assign `result`, and optionally `fig`)."
        )

        last_exec: ExecutionResult | None = None
        prompt = base_prompt
        attempts_used = 0
        codegen_llm_ms = 0.0
        execution_ms = 0.0
        codegen_model_id = os.getenv("GROQ_CODEGEN_MODEL", "") or self.codegen_model or self.model

        for attempt in range(1, self.max_retries + 1):
            attempts_used = attempt
            t_cg = time.perf_counter()
            try:
                raw_code = self._complete_with_fallback(
                    CODEGEN_SYSTEM_PROMPT,
                    prompt,
                    model_override=codegen_model_id,
                )
            except Exception as exc:
                codegen_llm_ms += (time.perf_counter() - t_cg) * 1000.0
                return AgentResponse(
                    question=question,
                    answer=f"LLM API error while generating code: {exc}",
                    mode="codegen",
                    success=False,
                    attempts=attempts_used,
                    timings={"codegen_llm_ms": round(codegen_llm_ms, 2)},
                    error=str(exc),
                )
            codegen_llm_ms += (time.perf_counter() - t_cg) * 1000.0

            t_ex = time.perf_counter()
            last_exec = execute_analysis_code(raw_code, df)
            execution_ms += (time.perf_counter() - t_ex) * 1000.0
            if last_exec.success:
                break

            # Self-correction prompt with exact error
            prompt = (
                f"{base_prompt}\n\n"
                f"Your previous code attempt #{attempt} failed:\n"
                f"```python\n{last_exec.code}\n```\n"
                f"Error: {last_exec.error}\n\n"
                "Fix the code carefully using exact column names from the schema and output ONLY corrected Python code."
            )

        if last_exec is None or not last_exec.success:
            err_msg = last_exec.error if last_exec else "Unknown execution failure"
            return AgentResponse(
                question=question,
                answer=f"Analysis failed after {attempts_used} attempts: {err_msg}",
                mode="codegen",
                success=False,
                code=last_exec.code if last_exec else "",
                attempts=attempts_used,
                confidence="Low",
                timings={
                    "codegen_llm_ms": round(codegen_llm_ms, 2),
                    "execution_ms": round(execution_ms, 2),
                },
                error=err_msg,
            )

        t_trust = time.perf_counter()
        verification = verify_numeric_result(
            question,
            last_exec.result,
            df,
            generated_code=last_exec.code,
        )
        confidence = compute_confidence_badge(
            success=True,
            attempts=attempts_used,
            verification=verification,
        )
        trust_check_ms = (time.perf_counter() - t_trust) * 1000.0

        result_type, result_data = serialize_result_value(last_exec.result)
        preview = format_result_preview(last_exec.result)

        # Skip explanation LLM for single scalars and small tables in live runs to stay fast
        explanation_llm_ms = 0.0
        template_ans = (
            None
            if self._injected_llm
            else self._template_answer(question, last_exec.result, result_type, preview, simple_mode)
        )
        if template_ans is not None:
            answer = template_ans
        else:
            explain_prompt = SIMPLE_EXPLAIN_SYSTEM_PROMPT if simple_mode else EXPLAIN_SYSTEM_PROMPT
            t_exp = time.perf_counter()
            try:
                answer = self._complete_with_fallback(
                    explain_prompt,
                    (
                        f"User Question: {question}\n\n"
                        f"Verified Pandas Result:\n{preview}\n\n"
                        "Summarize the answer clearly and concisely."
                    ),
                ).strip()
            except Exception:
                answer = f"Result:\n{preview}"
            explanation_llm_ms = (time.perf_counter() - t_exp) * 1000.0

        if verification.get("warning"):
            answer = f"{answer}\n\n⚠️ {verification['warning']}"

        return AgentResponse(
            question=question,
            answer=answer,
            mode="codegen",
            success=True,
            code=last_exec.code,
            attempts=attempts_used,
            result_type=result_type,
            result_data=result_data,
            fig_json=last_exec.fig.to_json() if last_exec.fig is not None else None,
            confidence=confidence,
            verification=verification,
            timings={
                "codegen_llm_ms": round(codegen_llm_ms, 2),
                "execution_ms": round(execution_ms, 2),
                "trust_check_ms": round(trust_check_ms, 2),
                "explanation_llm_ms": round(explanation_llm_ms, 2),
            },
            raw_result=last_exec.result,
            raw_fig=last_exec.fig,
        )
