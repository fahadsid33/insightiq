"""Secure Multi-API registry, key masking, and real connection testing for InsightIQ."""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import httpx
from dotenv import dotenv_values, set_key

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"
DEFAULT_REGISTRY_PATH = PROJECT_ROOT / "data" / "api_registry.json"

ApiProvider = Literal["groq", "gemini", "stt", "tts"]
ConnectionState = Literal["unconfigured", "connected", "failed"]

PROVIDER_ENV_KEYS: dict[str, str] = {
    "groq": "GROQ_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "stt": "STT_API_KEY",
    "tts": "TTS_API_KEY",
}

PROVIDER_LABELS: dict[str, str] = {
    "groq": "Groq API",
    "gemini": "Google Gemini API",
    "stt": "Speech-to-Text API",
    "tts": "Text-to-Speech API",
}

_PLACEHOLDERS = frozenset(
    {
        "",
        "your_groq_api_key_here",
        "your_gemini_api_key_here",
        "your_stt_api_key_here",
        "your_tts_api_key_here",
    }
)


@dataclass
class ApiConfigEntry:
    """Single saved API configuration entry."""

    id: str
    name: str
    provider: str
    api_key: str
    status: ConnectionState = "unconfigured"
    status_message: str = "Not tested yet."


@dataclass
class ConnectionCheckResult:
    """Result of testing an API connection."""

    provider: str
    status: ConnectionState
    message: str


def mask_api_key(key: str) -> str:
    """Mask an API key for safe UI display (e.g. gsk_••••1234)."""
    cleaned = key.strip()
    if not cleaned:
        return "Not configured"
    if len(cleaned) <= 8:
        return "••••" + cleaned[-2:]
    return f"{cleaned[:4]}••••{cleaned[-4:]}"


def _ensure_env_file(env_path: Path) -> None:
    if not env_path.exists():
        example = env_path.parent / ".env.example"
        if example.exists():
            env_path.write_text(example.read_text(encoding="utf-8"), encoding="utf-8")
        else:
            env_path.write_text("", encoding="utf-8")


def get_saved_api_key(provider: str, env_path: Path = DEFAULT_ENV_PATH) -> str:
    """Read a saved API key from `.env` (or process env), returning '' if unconfigured."""
    env_var = PROVIDER_ENV_KEYS[provider]
    file_vals = dotenv_values(env_path) if env_path.exists() else {}
    val = str(file_vals.get(env_var) or os.getenv(env_var) or "").strip()
    return "" if val in _PLACEHOLDERS else val


def save_api_key(provider: str, api_key: str, env_path: Path = DEFAULT_ENV_PATH) -> None:
    """Explicitly persist an API key into `.env` and current environment."""
    env_var = PROVIDER_ENV_KEYS[provider]
    _ensure_env_file(env_path)
    cleaned = api_key.strip()
    set_key(str(env_path), env_var, cleaned)
    os.environ[env_var] = cleaned


def _seed_default_entries(env_path: Path) -> list[ApiConfigEntry]:
    entries: list[ApiConfigEntry] = []
    for prov, label in PROVIDER_LABELS.items():
        saved = get_saved_api_key(prov, env_path=env_path)
        entries.append(
            ApiConfigEntry(
                id=f"default_{prov}",
                name=f"Default {label}",
                provider=prov,
                api_key=saved,
                status="unconfigured",
                status_message="Saved in .env; click Test Connection to verify." if saved else "Not configured.",
            )
        )
    return entries


def list_api_configs(
    registry_path: Path = DEFAULT_REGISTRY_PATH,
    env_path: Path = DEFAULT_ENV_PATH,
) -> list[ApiConfigEntry]:
    """Load saved API configurations from disk, seeding defaults from `.env` if needed."""
    if not registry_path.exists():
        entries = _seed_default_entries(env_path)
        registry_path.parent.mkdir(parents=True, exist_ok=True)
        registry_path.write_text(
            json.dumps([asdict(e) for e in entries], indent=2),
            encoding="utf-8",
        )
        return entries

    raw = json.loads(registry_path.read_text(encoding="utf-8"))
    entries = [ApiConfigEntry(**item) for item in raw]
    # Sync any `.env` key that was populated externally
    by_prov = {e.provider: e for e in entries}
    changed = False
    for prov in PROVIDER_LABELS:
        env_key = get_saved_api_key(prov, env_path=env_path)
        if prov in by_prov and not by_prov[prov].api_key and env_key:
            by_prov[prov].api_key = env_key
            changed = True
    if changed:
        _write_registry(entries, registry_path)
    return entries


def _write_registry(entries: list[ApiConfigEntry], registry_path: Path) -> None:
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(json.dumps([asdict(e) for e in entries], indent=2), encoding="utf-8")


def upsert_api_config(
    *,
    name: str,
    provider: str,
    api_key: str,
    config_id: str | None = None,
    registry_path: Path = DEFAULT_REGISTRY_PATH,
    env_path: Path = DEFAULT_ENV_PATH,
) -> ApiConfigEntry:
    """Add or update a named API configuration and sync active provider key to `.env`."""
    entries = list_api_configs(registry_path=registry_path, env_path=env_path)
    cleaned_key = api_key.strip()
    cleaned_name = name.strip() or PROVIDER_LABELS.get(provider, provider.upper())

    target: ApiConfigEntry | None = None
    if config_id:
        for e in entries:
            if e.id == config_id:
                target = e
                break

    if target is None:
        target = ApiConfigEntry(
            id=config_id or f"api_{uuid.uuid4().hex[:8]}",
            name=cleaned_name,
            provider=provider,
            api_key=cleaned_key,
            status="unconfigured",
            status_message="Saved. Click Test Connection to verify." if cleaned_key else "Not configured.",
        )
        entries.append(target)
    else:
        target.name = cleaned_name
        target.provider = provider
        if cleaned_key:
            target.api_key = cleaned_key
        target.status = "unconfigured"
        target.status_message = "Saved. Click Test Connection to verify."

    _write_registry(entries, registry_path)
    if target.api_key:
        save_api_key(provider, target.api_key, env_path=env_path)
    return target


def update_api_config_status(
    config_id: str,
    status: ConnectionState,
    message: str,
    registry_path: Path = DEFAULT_REGISTRY_PATH,
    env_path: Path = DEFAULT_ENV_PATH,
) -> None:
    """Persist the latest real connection test status for an API entry."""
    entries = list_api_configs(registry_path=registry_path, env_path=env_path)
    for e in entries:
        if e.id == config_id:
            e.status = status
            e.status_message = message
            break
    _write_registry(entries, registry_path)


def delete_api_config(
    config_id: str,
    registry_path: Path = DEFAULT_REGISTRY_PATH,
    env_path: Path = DEFAULT_ENV_PATH,
) -> None:
    """Delete an API configuration entry and clear its `.env` key if no sibling remains."""
    entries = list_api_configs(registry_path=registry_path, env_path=env_path)
    removed = next((e for e in entries if e.id == config_id), None)
    remaining = [e for e in entries if e.id != config_id]
    _write_registry(remaining, registry_path)
    if removed:
        same_prov = [e for e in remaining if e.provider == removed.provider and e.api_key]
        if same_prov:
            save_api_key(removed.provider, same_prov[0].api_key, env_path=env_path)
        else:
            save_api_key(removed.provider, "", env_path=env_path)


def get_ai_routing(env_path: Path = DEFAULT_ENV_PATH) -> tuple[str, str]:
    """Return `(primary_provider, backup_provider)` from `.env`."""
    file_vals = dotenv_values(env_path) if env_path.exists() else {}
    primary = str(file_vals.get("PRIMARY_AI_PROVIDER") or os.getenv("PRIMARY_AI_PROVIDER") or "groq").lower()
    backup = str(file_vals.get("BACKUP_AI_PROVIDER") or os.getenv("BACKUP_AI_PROVIDER") or "gemini").lower()
    if primary not in {"groq", "gemini"}:
        primary = "groq"
    if backup not in {"groq", "gemini", "none"}:
        backup = "none"
    return primary, backup


def save_ai_routing(primary: str, backup: str, env_path: Path = DEFAULT_ENV_PATH) -> None:
    """Save Primary and Backup AI provider preferences into `.env`."""
    _ensure_env_file(env_path)
    set_key(str(env_path), "PRIMARY_AI_PROVIDER", primary)
    set_key(str(env_path), "BACKUP_AI_PROVIDER", backup)
    os.environ["PRIMARY_AI_PROVIDER"] = primary
    os.environ["BACKUP_AI_PROVIDER"] = backup


def test_api_connection(
    provider: str,
    api_key: str | None = None,
    env_path: Path = DEFAULT_ENV_PATH,
) -> ConnectionCheckResult:
    """Perform a real live network check for the given API provider."""
    key = (api_key if api_key is not None else get_saved_api_key(provider, env_path)).strip()
    if not key or key in _PLACEHOLDERS:
        return ConnectionCheckResult(
            provider=provider,
            status="unconfigured",
            message="Not configured. Enter an API key and click Save.",
        )

    try:
        if provider == "groq":
            from groq import Groq

            models = Groq(api_key=key).models.list()
            count = len(getattr(models, "data", []))
            return ConnectionCheckResult(
                provider=provider,
                status="connected",
                message=f"Connected to Groq ({count} models accessible).",
            )

        if provider == "gemini":
            resp = httpx.get(
                "https://generativelanguage.googleapis.com/v1beta/models",
                params={"key": key},
                timeout=10.0,
            )
            if resp.status_code == 200:
                count = len(resp.json().get("models", []))
                return ConnectionCheckResult(
                    provider=provider,
                    status="connected",
                    message=f"Connected to Google Gemini ({count} models accessible).",
                )
            return ConnectionCheckResult(
                provider=provider,
                status="failed",
                message=f"Gemini returned HTTP {resp.status_code}: {resp.text[:160]}",
            )

        if provider == "stt":
            if key.startswith("sk-"):
                resp = httpx.get(
                    "https://api.openai.com/v1/models",
                    headers={"Authorization": f"Bearer {key}"},
                    timeout=10.0,
                )
                if resp.status_code == 200:
                    return ConnectionCheckResult(
                        provider=provider,
                        status="connected",
                        message="Connected to OpenAI Whisper STT API.",
                    )
                return ConnectionCheckResult(
                    provider=provider,
                    status="failed",
                    message=f"STT API returned HTTP {resp.status_code}.",
                )
            from groq import Groq

            Groq(api_key=key).models.list()
            return ConnectionCheckResult(
                provider=provider,
                status="connected",
                message="Connected to Groq Whisper STT API.",
            )

        if provider == "tts":
            if key.startswith("sk-"):
                resp = httpx.get(
                    "https://api.openai.com/v1/models",
                    headers={"Authorization": f"Bearer {key}"},
                    timeout=10.0,
                )
                if resp.status_code == 200:
                    return ConnectionCheckResult(
                        provider=provider,
                        status="connected",
                        message="Connected to OpenAI TTS API.",
                    )
                return ConnectionCheckResult(
                    provider=provider,
                    status="failed",
                    message=f"OpenAI TTS returned HTTP {resp.status_code}.",
                )
            if key.lower() in {"gtts", "gtts-free"}:
                from src.voice import synthesize_speech_bytes

                audio = synthesize_speech_bytes("Test", lang="en")
                if len(audio) > 100:
                    return ConnectionCheckResult(
                        provider=provider,
                        status="connected",
                        message="Connected to gTTS Speech Synthesis.",
                    )
                return ConnectionCheckResult(
                    provider=provider,
                    status="failed",
                    message="gTTS synthesis returned empty audio.",
                )
            resp = httpx.get(
                "https://api.elevenlabs.io/v1/user",
                headers={"xi-api-key": key},
                timeout=10.0,
            )
            if resp.status_code == 200:
                return ConnectionCheckResult(
                    provider=provider,
                    status="connected",
                    message="Connected to ElevenLabs TTS API.",
                )
            return ConnectionCheckResult(
                provider=provider,
                status="failed",
                message=f"TTS key check failed (HTTP {resp.status_code}). Use OpenAI `sk-...`, ElevenLabs key, or `gtts-free`.",
            )
    except Exception as exc:
        return ConnectionCheckResult(
            provider=provider,
            status="failed",
            message=f"Connection failed: {exc}",
        )

    return ConnectionCheckResult(provider=provider, status="failed", message="Unknown provider.")
