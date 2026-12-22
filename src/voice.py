"""Speech-to-Text, Text-to-Speech, and Telegram chart PNG rendering utilities."""

from __future__ import annotations

import io
import os
import re
from typing import Any

import httpx
import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

_ROMAN_URDU_HINTS = frozenset(
    {
        "kul",
        "bikri",
        "munafa",
        "nuqsan",
        "kitna",
        "kitni",
        "kyun",
        "kya",
        "kaise",
        "sab",
        "zyada",
        "kam",
        "mein",
        "aur",
        "mahine",
        "shehar",
        "dukandaar",
        "batao",
        "huwa",
        "hui",
        "hua",
        "hai",
        "hain",
    }
)


def detect_speech_language(text: str) -> str:
    """Return 'ur' for Urdu script or Roman Urdu text, else 'en'."""
    if re.search(r"[\u0600-\u06FF]", text):
        return "ur"
    words = set(re.findall(r"[a-zA-Z]+", text.lower()))
    if len(words & _ROMAN_URDU_HINTS) >= 2:
        return "ur"
    return "en"


def transcribe_audio(
    audio_bytes: bytes,
    filename: str = "voice.ogg",
    api_key: str | None = None,
    model: str | None = None,
) -> str:
    """Transcribe Urdu, Roman Urdu, or English audio using Groq Whisper."""
    key = (api_key or os.getenv("STT_API_KEY") or os.getenv("GROQ_API_KEY") or "").strip()
    if not key or key == "your_groq_api_key_here":
        raise ValueError("Speech-to-Text API key (Groq/STT) is missing.")

    from groq import Groq

    whisper_model = model or os.getenv("GROQ_WHISPER_MODEL", "whisper-large-v3")
    client = Groq(api_key=key)
    transcription = client.audio.transcriptions.create(
        file=(filename, audio_bytes),
        model=whisper_model,
        response_format="text",
        prompt="میری کل سیلز اور منافع کتنا ہے؟ Sales, profit, loss, region, category.",
    )
    return str(transcription).strip()


def synthesize_speech_bytes(
    text: str,
    lang: str = "auto",
    tts_api_key: str | None = None,
) -> bytes:
    """Convert answer text into MP3 audio bytes (OpenAI TTS if configured, else gTTS)."""
    clean_text = re.sub(r"[*_`#📊🔍✅❌🎤📁🤖🏪📈]+", " ", text)
    clean_text = re.sub(r"\s+", " ", clean_text).strip()
    if not clean_text:
        clean_text = "No summary available."
    clean_text = clean_text[:900]

    key = (tts_api_key or os.getenv("TTS_API_KEY") or "").strip()
    if key.startswith("sk-"):
        resp = httpx.post(
            "https://api.openai.com/v1/audio/speech",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json={"model": "tts-1", "input": clean_text, "voice": "alloy"},
            timeout=30.0,
        )
        resp.raise_for_status()
        return resp.content

    from gtts import gTTS

    chosen_lang = detect_speech_language(clean_text) if lang == "auto" else lang
    buf = io.BytesIO()
    tts = gTTS(text=clean_text, lang=chosen_lang, slow=False)
    tts.write_to_fp(buf)
    buf.seek(0)
    return buf.read()


def render_chart_png(
    fig: Any = None,
    report: dict[str, Any] | None = None,
    table_data: list[dict[str, Any]] | None = None,
) -> bytes | None:
    """Render a clean PNG chart image for Telegram using matplotlib."""
    try:
        with plt.style.context("dark_background"):
            fig_mpl, ax = plt.subplots(figsize=(8, 4.5), dpi=150)

            if report and report.get("dimensions"):
                dims = report["dimensions"]
                chosen_dim = next(iter(dims.keys()))
                for pref in ("Category", "Sub-Category", "Region"):
                    if pref in dims and dims[pref].get("top_drivers"):
                        chosen_dim = pref
                        break
                items = dims[chosen_dim].get("top_drivers", []) + dims[chosen_dim].get("top_offsets", [])
                if not items:
                    plt.close(fig_mpl)
                    return None
                df_c = pd.DataFrame(items).sort_values("delta")
                colors = ["#ef4444" if x < 0 else "#22c55e" for x in df_c["delta"]]
                ax.barh(df_c["segment"].astype(str), df_c["delta"], color=colors)
                ax.axvline(0, color="#94a3b8", linewidth=0.8)
                ax.set_title(
                    f"{report['metric_col']} Change by {chosen_dim} ({report['period_a']} vs {report['period_b']})",
                    fontsize=11,
                )
                ax.set_xlabel(f"{report['metric_col']} Change")
            elif fig is not None and getattr(fig, "data", None):
                trace = fig.data[0]
                raw_x = getattr(trace, "x", None)
                raw_y = getattr(trace, "y", None)
                x_vals = list(raw_x) if raw_x is not None else []
                y_vals = list(raw_y) if raw_y is not None else []
                if not x_vals or not y_vals:
                    plt.close(fig_mpl)
                    return None
                trace_type = getattr(trace, "type", "bar")
                if trace_type == "scatter":
                    ax.plot(x_vals[:20], y_vals[:20], marker="o", color="#38bdf8", linewidth=2)
                else:
                    ax.bar([str(v)[:18] for v in x_vals[:12]], y_vals[:12], color="#38bdf8")
                    plt.xticks(rotation=30, ha="right", fontsize=8)
                title = ""
                if getattr(fig, "layout", None) and getattr(fig.layout, "title", None):
                    title = fig.layout.title.text or ""
                ax.set_title(title or "InsightIQ Chart", fontsize=11)
            elif table_data and len(table_data) >= 2:
                df_t = pd.DataFrame(table_data).head(10)
                num_cols = [c for c in df_t.columns if pd.api.types.is_numeric_dtype(df_t[c])]
                non_num = [c for c in df_t.columns if c not in num_cols]
                if not num_cols or not non_num:
                    plt.close(fig_mpl)
                    return None
                ax.bar(df_t[non_num[0]].astype(str).str[:18], df_t[num_cols[0]], color="#38bdf8")
                plt.xticks(rotation=30, ha="right", fontsize=8)
                ax.set_title(f"{num_cols[0]} by {non_num[0]}", fontsize=11)
            else:
                plt.close(fig_mpl)
                return None

            plt.tight_layout()
            buf = io.BytesIO()
            fig_mpl.savefig(buf, format="png", facecolor="#0b1325")
            plt.close(fig_mpl)
            buf.seek(0)
            return buf.read()
    except Exception:
        return None
