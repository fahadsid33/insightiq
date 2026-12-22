"""Unit tests for quick shopkeeper summary and Telegram CSV + voice bot core."""

from __future__ import annotations

from pathlib import Path

from bot.telegram_bot import TelegramBotCore, split_telegram_message
from src.llm_agent import InsightIQAgent
from src.logger import QueryLogger
from src.profiler import generate_quick_summary, load_csv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_CSV = PROJECT_ROOT / "data" / "pakistan_retail_sample.csv"


class _MockShopkeeperLLM:
    def complete(self, system_prompt: str, user_prompt: str) -> str:
        if "Verified Pandas Result:" in user_prompt:
            return "Lahore ki kul sales 531,000 aur profit 90,200 hai."
        if "Verified Pandas Root-Cause Numbers:" in user_prompt:
            return "March 2026 mein sales 54.2% kam hui."
        return "result = df[df['City'] == 'Lahore'][['Sales', 'Profit']].sum()"


def test_generate_quick_summary() -> None:
    df, date_cols = load_csv(SAMPLE_CSV)
    summary = generate_quick_summary(df, date_columns=date_cols, dataset_name="pakistan_retail_sample.csv")
    assert "pakistan_retail_sample.csv" in summary["headline"]
    assert len(summary["bullets"]) >= 3
    assert "2026-01-05" in summary["summary_text"]


def test_telegram_bot_csv_upload_and_voice_flow(tmp_path) -> None:
    agent = InsightIQAgent(
        llm_client=_MockShopkeeperLLM(),
        logger=QueryLogger(tmp_path / "queries.jsonl"),
    )
    core = TelegramBotCore(
        agent=agent,
        transcribe_fn=lambda audio, name: "Lahore ki sales aur profit batao",
        uploads_dir=tmp_path / "tg_uploads",
        default_csv=SAMPLE_CSV,
    )

    upload_reply = core.handle_csv_upload(
        chat_id="12345",
        filename="pakistan_retail_sample.csv",
        raw_bytes=SAMPLE_CSV.read_bytes(),
    )
    assert "load ho gayi hai" in upload_reply
    assert "Kul" in upload_reply

    voice_reply = core.handle_voice_message(
        chat_id="12345",
        audio_bytes=b"fake-ogg-bytes",
        filename="voice.ogg",
    )
    assert "Aap ne poocha" in voice_reply
    assert "Lahore ki kul sales 531,000" in voice_reply


def test_split_telegram_message() -> None:
    text = ("line\n" * 1200).strip()
    chunks = split_telegram_message(text, limit=4000)
    assert len(chunks) >= 2
    assert all(len(c) <= 4000 for c in chunks)
