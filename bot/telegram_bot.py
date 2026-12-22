"""Telegram Bot for InsightIQ: CSV/Excel upload + Voice & Text Q&A + Voice & Chart replies."""

from __future__ import annotations

import io
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pandas as pd
from dotenv import load_dotenv
from telegram import Update
from telegram.constants import ChatAction
from telegram.ext import (
    ApplicationBuilder,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from src.analytics import (
    analyze_customers,
    analyze_profit_margins,
    check_inventory_alerts,
    detect_anomalies,
    forecast_sales,
    generate_business_pdf_report,
)
from src.llm_agent import InsightIQAgent
from src.logger import QueryLogger, TelegramActivityLogger
from src.memory import ConversationMemory
from src.profiler import generate_quick_summary, load_tabular_file
from src.root_cause import detect_question_language
from src.voice import render_chart_png, synthesize_speech_bytes, transcribe_audio

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_PATH = PROJECT_ROOT / os.getenv("INSIGHTIQ_DATASET_PATH", "data/superstore.csv")
TELEGRAM_UPLOADS_DIR = PROJECT_ROOT / "data" / "telegram_uploads"
SUPPORTED_EXTENSIONS = (".csv", ".xlsx", ".xls")


@dataclass
class ChatDataset:
    """Active DataFrame and metadata for a Telegram chat."""

    df: pd.DataFrame
    date_columns: list[str]
    dataset_name: str


@dataclass
class TelegramReplyBundle:
    """Complete multi-modal Telegram reply (text + optional voice + optional chart PNG + optional PDF)."""

    text: str
    voice_bytes: bytes | None = None
    chart_png: bytes | None = None
    pdf_bytes: bytes | None = None
    pdf_filename: str | None = None


class TelegramBotCore:
    """Testable core handler logic for Telegram CSV/Excel uploads, voice notes, and text Q&A."""

    def __init__(
        self,
        agent: InsightIQAgent | None = None,
        transcribe_fn: Callable[[bytes, str], str] | None = None,
        tts_fn: Callable[[str], bytes] | None = None,
        uploads_dir: Path = TELEGRAM_UPLOADS_DIR,
        default_csv: Path = DEFAULT_DATASET_PATH,
        activity_log_path: Path = PROJECT_ROOT / "logs" / "telegram_activity.jsonl",
    ) -> None:
        self.memory = ConversationMemory(max_turns=5)
        self.logger = QueryLogger(PROJECT_ROOT / "logs" / "queries.jsonl")
        self.activity_logger = TelegramActivityLogger(activity_log_path)
        self.agent = agent or InsightIQAgent(memory=self.memory, logger=self.logger)
        self._transcribe_fn = transcribe_fn
        self._tts_fn = tts_fn
        self.uploads_dir = uploads_dir
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.default_csv = default_csv
        self._datasets: dict[str, ChatDataset] = {}

    def get_dataset(self, chat_id: str) -> ChatDataset:
        """Return the chat's uploaded dataset, or load saved/default CSV/Excel."""
        if chat_id in self._datasets:
            return self._datasets[chat_id]

        for ext in SUPPORTED_EXTENSIONS:
            saved_path = self.uploads_dir / f"chat_{chat_id}{ext}"
            if saved_path.exists():
                df, date_cols = load_tabular_file(saved_path, filename=saved_path.name)
                ds = ChatDataset(df=df, date_columns=date_cols, dataset_name=saved_path.name)
                self._datasets[chat_id] = ds
                return ds

        if self.default_csv.exists():
            df, date_cols = load_tabular_file(self.default_csv, filename=self.default_csv.name)
            ds = ChatDataset(df=df, date_columns=date_cols, dataset_name=self.default_csv.name)
            self._datasets[chat_id] = ds
            return ds

        raise FileNotFoundError("Koi CSV ya Excel file mojood nahi hai. Pehle apni file bhejein.")

    def handle_file_upload(
        self, chat_id: str, filename: str, raw_bytes: bytes, user_label: str = ""
    ) -> str:
        """Store uploaded CSV or Excel file for `chat_id` and return a shopkeeper summary."""
        ext = Path(filename).suffix.lower() or ".csv"
        if ext not in SUPPORTED_EXTENSIONS:
            raise ValueError("Baraye meharbani sirf `.csv`, `.xlsx`, ya `.xls` file bhejein.")

        df, date_cols = load_tabular_file(io.BytesIO(raw_bytes), filename=filename)
        for old_ext in SUPPORTED_EXTENSIONS:
            old_file = self.uploads_dir / f"chat_{chat_id}{old_ext}"
            if old_file.exists():
                old_file.unlink()

        dest = self.uploads_dir / f"chat_{chat_id}{ext}"
        dest.write_bytes(raw_bytes)

        self._datasets[chat_id] = ChatDataset(
            df=df,
            date_columns=date_cols,
            dataset_name=filename,
        )
        self.agent.memory.clear(f"tg_{chat_id}")
        summary = generate_quick_summary(df, date_columns=date_cols, dataset_name=filename)
        reply_text = (
            f"✅ File '{filename}' load ho gayi hai!\n\n"
            f"{summary['summary_text']}\n\n"
            "Ab aap text ya voice message mein koi bhi sawal pooch sakte hain "
            "(jaise: 'Meri total sales aur profit kitna hai?' ya 'Pichle mahine sales kyun kam hui?')."
        )
        self.activity_logger.log_event(
            chat_id=chat_id,
            user_label=user_label,
            event_type="file_upload",
            filename=filename,
            answer=summary["summary_text"],
        )
        return reply_text

    def handle_csv_upload(self, chat_id: str, filename: str, raw_bytes: bytes) -> str:
        """Backwards-compatible alias for `handle_file_upload`."""
        return self.handle_file_upload(chat_id, filename, raw_bytes)

    def get_summary_text(self, chat_id: str) -> str:
        """Return plain-number summary of the active dataset."""
        ds = self.get_dataset(chat_id)
        summary = generate_quick_summary(
            ds.df, date_columns=ds.date_columns, dataset_name=ds.dataset_name
        )
        return summary["summary_text"]

    def _sync_api_key(self) -> None:
        if getattr(self.agent, "_injected_llm", False):
            return
        load_dotenv(PROJECT_ROOT / ".env", override=True)
        if os.getenv("GROQ_API_KEY"):
            self.agent.api_key = os.getenv("GROQ_API_KEY", "")
        if os.getenv("GEMINI_API_KEY"):
            self.agent.gemini_api_key = os.getenv("GEMINI_API_KEY", "")
        if os.getenv("PRIMARY_AI_PROVIDER"):
            self.agent.primary_provider = os.getenv("PRIMARY_AI_PROVIDER", "groq").lower()
        if os.getenv("BACKUP_AI_PROVIDER"):
            self.agent.backup_provider = os.getenv("BACKUP_AI_PROVIDER", "gemini").lower()

    def _build_voice_bytes(self, text: str) -> bytes | None:
        try:
            if self._tts_fn is not None:
                return self._tts_fn(text)
            return synthesize_speech_bytes(text, tts_api_key=os.getenv("TTS_API_KEY"))
        except Exception:
            return None

    def generate_pdf_report_bundle(
        self, chat_id: str, period: str = "monthly", user_label: str = ""
    ) -> TelegramReplyBundle:
        """Generate a daily/weekly/monthly PDF report for the chat's active dataset."""
        ds = self.get_dataset(chat_id)
        pdf_bytes, out_path = generate_business_pdf_report(
            ds.df, dataset_name=ds.dataset_name, period=period, date_columns=ds.date_columns
        )
        msg = f"📑 Aapki {period.lower()} PDF business report tayar hai ({ds.dataset_name})."
        self.activity_logger.log_event(
            chat_id=chat_id,
            user_label=user_label,
            event_type="pdf_report",
            filename=ds.dataset_name,
            question=f"/report {period}",
            answer=msg,
        )
        return TelegramReplyBundle(
            text=msg,
            pdf_bytes=pdf_bytes,
            pdf_filename=out_path.name,
        )

    def _try_advanced_analytics(
        self,
        chat_id: str,
        question: str,
        ds: ChatDataset,
        user_label: str,
        event_type: str,
    ) -> TelegramReplyBundle | None:
        """Dispatch forecasting, anomaly, margin, customer, inventory, or PDF queries."""
        q = question.lower()
        lang = detect_question_language(question)

        if any(kw in q for kw in ("pdf report", "send report", "monthly report", "weekly report", "daily report")):
            period = "daily" if "daily" in q else ("weekly" if "weekly" in q else "monthly")
            return self.generate_pdf_report_bundle(chat_id, period=period, user_label=user_label)

        res: dict | None = None
        fig = None

        if any(kw in q for kw in ("forecast", "predict", "prediction", "future sales", "agle ", "aane wale")):
            res = forecast_sales(ds.df, date_columns=ds.date_columns, lang=lang)
            fig = res.get("figure")
        elif any(kw in q for kw in ("anomaly", "anomalies", "unusual", "abnormal", "ghair mamooli", "unexpected expense")):
            res = detect_anomalies(ds.df, date_columns=ds.date_columns, lang=lang)
            fig = res.get("figure")
        elif any(kw in q for kw in ("profit margin", "margins", "margin")):
            res = analyze_profit_margins(ds.df, lang=lang)
            figs = res.get("figures", {})
            fig = next(iter(figs.values()), None) if figs else None
        elif any(kw in q for kw in ("repeat customer", "high-value customer", "top customer", "customer segment", "customer intelligence")):
            res = analyze_customers(ds.df, lang=lang)
            fig = res.get("figure")
        elif any(kw in q for kw in ("low stock", "low-stock", "inventory", "stock alert", "high demand", "stock kam")):
            res = check_inventory_alerts(ds.df, lang=lang)
            fig = res.get("figure")

        if res is None:
            return None

        text = res["explanation"] if res.get("supported") else res.get("reason", "Feature not supported for this dataset.")
        chart_png = render_chart_png(fig=fig) if fig is not None else None
        voice_bytes = self._build_voice_bytes(text)
        self.activity_logger.log_event(
            chat_id=chat_id,
            user_label=user_label,
            event_type=event_type,
            filename=ds.dataset_name,
            question=question,
            answer=text,
            has_voice_reply=voice_bytes is not None,
            has_chart=chart_png is not None,
        )
        return TelegramReplyBundle(text=text, voice_bytes=voice_bytes, chart_png=chart_png)

    def answer_with_artifacts(
        self,
        chat_id: str,
        question: str,
        user_label: str = "",
        event_type: str = "text_message",
    ) -> TelegramReplyBundle:
        """Analyze question and return text, optional voice audio, and optional chart PNG."""
        self._sync_api_key()
        ds = self.get_dataset(chat_id)
        adv = self._try_advanced_analytics(chat_id, question, ds, user_label, event_type)
        if adv is not None:
            return adv
        resp = self.agent.ask(
            question=question,
            df=ds.df,
            session_id=f"tg_{chat_id}",
            date_columns=ds.date_columns,
            simple_mode=True,
        )
        chart_png = render_chart_png(
            fig=resp.raw_fig,
            report=resp.root_cause_report,
            table_data=resp.result_data if isinstance(resp.result_data, list) else None,
        )
        voice_bytes = self._build_voice_bytes(resp.answer)
        self.activity_logger.log_event(
            chat_id=chat_id,
            user_label=user_label,
            event_type=event_type,
            filename=ds.dataset_name,
            question=question,
            answer=resp.answer,
            has_voice_reply=voice_bytes is not None,
            has_chart=chart_png is not None,
        )
        return TelegramReplyBundle(text=resp.answer, voice_bytes=voice_bytes, chart_png=chart_png)

    def handle_text_question(self, chat_id: str, question: str, user_label: str = "") -> str:
        """Answer a shopkeeper text question using plain numbers (`simple_mode=True`)."""
        return self.answer_with_artifacts(
            chat_id, question, user_label=user_label, event_type="text_message"
        ).text

    def handle_voice_bundle(
        self, chat_id: str, audio_bytes: bytes, filename: str = "voice.ogg", user_label: str = ""
    ) -> TelegramReplyBundle:
        """Transcribe voice note and return text + voice + chart reply bundle."""
        self._sync_api_key()
        if self._transcribe_fn is not None:
            transcript = self._transcribe_fn(audio_bytes, filename)
        else:
            stt_key = os.getenv("STT_API_KEY") or self.agent.api_key or os.getenv("GROQ_API_KEY", "")
            transcript = transcribe_audio(
                audio_bytes=audio_bytes,
                filename=filename,
                api_key=stt_key,
            )

        if not transcript:
            msg = "Voice message samajh nahi aaya, baraye meharbani dobara bolein ya likh kar bhejein."
            return TelegramReplyBundle(text=msg, voice_bytes=self._build_voice_bytes(msg))

        bundle = self.answer_with_artifacts(
            chat_id, transcript, user_label=user_label, event_type="voice_message"
        )
        bundle.text = f"🎤 Aap ne poocha: \"{transcript}\"\n\n{bundle.text}"
        return bundle

    def handle_voice_message(
        self, chat_id: str, audio_bytes: bytes, filename: str = "voice.ogg"
    ) -> str:
        """Transcribe a Telegram voice note and return formatted text response."""
        return self.handle_voice_bundle(chat_id, audio_bytes, filename=filename).text


def split_telegram_message(text: str, limit: int = 4000) -> list[str]:
    """Split long replies safely under Telegram's 4096-character limit."""
    if len(text) <= limit:
        return [text]
    chunks: list[str] = []
    remaining = text
    while remaining:
        if len(remaining) <= limit:
            chunks.append(remaining)
            break
        cut = remaining.rfind("\n", 0, limit)
        if cut <= 0:
            cut = limit
        chunks.append(remaining[:cut].strip())
        remaining = remaining[cut:].strip()
    return [c for c in chunks if c]


async def _send_reply_bundle(update: Update, bundle: TelegramReplyBundle) -> None:
    if not update.message:
        return
    for chunk in split_telegram_message(bundle.text):
        await update.message.reply_text(chunk)

    if bundle.chart_png:
        await update.message.reply_photo(photo=io.BytesIO(bundle.chart_png))

    if bundle.voice_bytes:
        await update.message.reply_audio(
            audio=io.BytesIO(bundle.voice_bytes),
            filename="insightiq_reply.mp3",
            title="InsightIQ Voice Reply",
        )

    if bundle.pdf_bytes:
        await update.message.reply_document(
            document=io.BytesIO(bundle.pdf_bytes),
            filename=bundle.pdf_filename or "InsightIQ_Report.pdf",
        )


def build_application(
    token: str, core: TelegramBotCore | None = None, proxy_url: str | None = None
):
    """Construct the python-telegram-bot Application with all handlers registered."""
    bot_core = core or TelegramBotCore()

    async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.message:
            return
        await update.message.reply_text(
            "Assalam-o-Alaikum! Main InsightIQ hoon — aapka AI Business Assistant.\n\n"
            "Kaise istemal karein:\n"
            "1️⃣ Apne business ki CSV ya Excel (.xlsx/.xls) file yahan bhejein.\n"
            "2️⃣ Voice message 🎤 ya text mein sawal poochein (Urdu, Roman Urdu, ya English).\n"
            "3️⃣ Main aapko text, voice 🔊, aur chart 📊 mein jawab dunga!\n\n"
            "Commands:\n"
            "/summary — Mojooda file ka chhota khulasa dekhein\n"
            "/report — Daily, weekly ya monthly PDF report hasil karein\n"
            "/reset — Pichli baat cheet clear karein\n"
            "/help — Madad"
        )

    async def cmd_report(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.message:
            return
        chat_id = str(update.effective_chat.id)
        period = context.args[0].lower() if context.args else "monthly"
        if period not in ("daily", "weekly", "monthly"):
            period = "monthly"
        await update.message.chat.send_action(ChatAction.UPLOAD_DOCUMENT)
        try:
            bundle = bot_core.generate_pdf_report_bundle(
                chat_id, period=period, user_label=_user_label(update)
            )
            await _send_reply_bundle(update, bundle)
        except Exception as exc:
            await update.message.reply_text(f"PDF report banane mein masla aaya: {exc}")

    async def cmd_summary(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.message:
            return
        chat_id = str(update.effective_chat.id)
        try:
            text = bot_core.get_summary_text(chat_id)
        except Exception as exc:
            text = f"Masla aaya: {exc}"
        for chunk in split_telegram_message(text):
            await update.message.reply_text(chunk)

    async def cmd_reset(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.message:
            return
        chat_id = str(update.effective_chat.id)
        bot_core.agent.memory.clear(f"tg_{chat_id}")
        await update.message.reply_text("🔄 Baat cheet ki history clear ho gayi. Naya sawal poochein!")

    def _user_label(update: Update) -> str:
        user = update.effective_user
        if not user:
            return ""
        if user.username:
            return f"@{user.username}"
        return " ".join(p for p in (user.first_name, user.last_name) if p).strip()

    async def on_document(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.message or not update.message.document:
            return
        doc = update.message.document
        filename = doc.file_name or "uploaded.csv"
        if not filename.lower().endswith(SUPPORTED_EXTENSIONS):
            await update.message.reply_text("Baraye meharbani sirf `.csv`, `.xlsx`, ya `.xls` file bhejein.")
            return

        await update.message.chat.send_action(ChatAction.TYPING)
        tg_file = await doc.get_file()
        raw_bytes = bytes(await tg_file.download_as_bytearray())
        chat_id = str(update.effective_chat.id)
        try:
            reply = bot_core.handle_file_upload(
                chat_id, filename, raw_bytes, user_label=_user_label(update)
            )
        except Exception as exc:
            reply = f"File load karne mein masla aaya: {exc}"
        for chunk in split_telegram_message(reply):
            await update.message.reply_text(chunk)

    async def on_voice(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.message:
            return
        media = update.message.voice or update.message.audio
        if not media:
            return
        await update.message.chat.send_action(ChatAction.TYPING)
        tg_file = await media.get_file()
        audio_bytes = bytes(await tg_file.download_as_bytearray())
        filename = getattr(media, "file_name", None) or "voice.ogg"
        chat_id = str(update.effective_chat.id)
        try:
            bundle = bot_core.handle_voice_bundle(
                chat_id, audio_bytes, filename=filename, user_label=_user_label(update)
            )
            await _send_reply_bundle(update, bundle)
        except Exception as exc:
            await update.message.reply_text(f"Voice message process karne mein masla aaya: {exc}")

    async def on_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.message or not update.message.text:
            return
        await update.message.chat.send_action(ChatAction.TYPING)
        chat_id = str(update.effective_chat.id)
        try:
            bundle = bot_core.answer_with_artifacts(
                chat_id, update.message.text, user_label=_user_label(update), event_type="text_message"
            )
            await _send_reply_bundle(update, bundle)
        except Exception as exc:
            await update.message.reply_text(f"Jawab dene mein masla aaya: {exc}")

    builder = ApplicationBuilder().token(token)
    if proxy_url:
        builder = builder.proxy(proxy_url).get_updates_proxy(proxy_url)
    app = builder.build()
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("help", cmd_start))
    app.add_handler(CommandHandler("summary", cmd_summary))
    app.add_handler(CommandHandler("report", cmd_report))
    app.add_handler(CommandHandler("reset", cmd_reset))
    app.add_handler(MessageHandler(filters.Document.ALL, on_document))
    app.add_handler(MessageHandler(filters.VOICE | filters.AUDIO, on_voice))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text))
    return app


def main() -> None:
    load_dotenv()
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    if not token or token == "your_telegram_bot_token_here":
        raise SystemExit(
            "TELEGRAM_BOT_TOKEN is not set in .env! Create a bot via @BotFather on Telegram "
            "and paste the token into insightiq/.env."
        )
    proxy_url = os.getenv("TELEGRAM_PROXY_URL", "").strip() or None
    print("InsightIQ Telegram Bot starting (CSV/Excel upload + Voice Whisper + Text/Voice/Chart replies)...")
    app = build_application(token, proxy_url=proxy_url)
    try:
        app.run_polling(drop_pending_updates=True)
    except Exception as exc:
        if "TimedOut" in type(exc).__name__ or "ConnectTimeout" in str(exc):
            raise SystemExit(
                "Could not reach api.telegram.org (ConnectTimeout). "
                "Turn on a VPN on this PC, set TELEGRAM_PROXY_URL in .env, or host on a cloud server."
            ) from exc
        raise


if __name__ == "__main__":
    main()
