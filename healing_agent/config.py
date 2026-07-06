"""
config.py — Environment & Application Configuration
====================================================
Loads all secrets from the .env file using python-dotenv.

API keys (GEMINI_API_KEY, GROQ_API_KEY) are **optional** — the agent
starts and serves traffic even when keys are absent.  Missing keys
produce a WARNING at startup and a structured diagnostic at runtime
instead of a crash.  Use ``settings.has_gemini`` / ``settings.has_groq``
to check availability before calling a provider.

Usage
-----
    from healing_agent.config import settings
    print(settings.gemini_api_key)   # may be empty string
    print(settings.has_gemini)       # False when key is absent
"""

from __future__ import annotations

import os
import logging
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Bootstrap: locate & load the .env file
# ---------------------------------------------------------------------------
# Walk up from this file's directory until we find the project root (.env).
_HERE = Path(__file__).resolve().parent          # .../healing_agent/
_ROOT = _HERE.parent                              # .../kaggle_AIagent/
_ENV_PATH = _ROOT / ".env"

load_dotenv(dotenv_path=_ENV_PATH, override=False)  # override=False keeps
                                                     # real env vars intact

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Custom exception
# ---------------------------------------------------------------------------

class ConfigurationError(RuntimeError):
    """Raised when a required environment variable is absent or empty."""


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _require(key: str) -> str:
    """Return the env-var value for *key*, raise ConfigurationError if absent."""
    value = os.getenv(key, "").strip()
    if not value:
        raise ConfigurationError(
            f"Required environment variable '{key}' is missing or empty. "
            f"Please add it to '{_ENV_PATH}' or export it in your shell."
        )
    return value


def _optional(key: str, default: str = "") -> str:
    """Return the env-var value for *key* or *default* if absent."""
    return os.getenv(key, default).strip()


# ---------------------------------------------------------------------------
# Settings dataclass — single source of truth for all config
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Settings:
    """
    Immutable settings object populated once at import time.
    ``frozen=True`` prevents accidental mutation during runtime.
    """

    # ── LLM API Keys (optional — agent stays alive when absent) ────────────
    gemini_api_key: str = field(default_factory=lambda: _optional("GEMINI_API_KEY", ""))
    groq_api_key:   str = field(default_factory=lambda: _optional("GROQ_API_KEY",   ""))

    # ── LLM provider availability flags (derived from key presence) ──────────
    # Use these instead of checking the key string directly.
    has_gemini: bool = field(init=False, default=False)
    has_groq:   bool = field(init=False, default=False)

    # ── Gemini model ─────────────────────────────────────────────────────────
    gemini_model: str = field(
        default_factory=lambda: _optional(
            "GEMINI_MODEL", "gemini-2.5-flash"
        )
    )

    # ── Groq fallback model ──────────────────────────────────────────────────
    groq_model: str = field(
        default_factory=lambda: _optional(
            "GROQ_MODEL", "llama-3.3-70b-versatile"
        )
    )

    # ── Portfolio app (the target being monitored) ───────────────────────────
    portfolio_base_url: str = field(
        default_factory=lambda: _optional(
            "PORTFOLIO_BASE_URL", "http://localhost:8000"
        )
    )

    # ── This agent's own address ─────────────────────────────────────────────
    agent_host: str  = field(default_factory=lambda: _optional("AGENT_HOST", "0.0.0.0"))
    agent_port: int  = field(default_factory=lambda: int(_optional("AGENT_PORT", "8001")))

    # ── Optional notification webhook (Discord / Slack / Telegram) ───────────
    notification_webhook_url: str = field(
        default_factory=lambda: _optional("NOTIFICATION_WEBHOOK_URL", "")
    )

    # ── Safety guardrails ────────────────────────────────────────────────────
    max_patch_retries: int = field(
        default_factory=lambda: int(_optional("MAX_PATCH_RETRIES", "3"))
    )

    # ── Logging ──────────────────────────────────────────────────────────────
    log_level: str = field(
        default_factory=lambda: _optional("LOG_LEVEL", "INFO").upper()
    )

    def __post_init__(self) -> None:
        """Validate inter-field constraints and warn about missing keys."""
        # frozen=True prevents direct assignment; use object.__setattr__
        object.__setattr__(self, "has_gemini", bool(self.gemini_api_key))
        object.__setattr__(self, "has_groq",   bool(self.groq_api_key))

        if self.max_patch_retries < 1:
            raise ConfigurationError(
                "MAX_PATCH_RETRIES must be >= 1 (got "
                f"{self.max_patch_retries})."
            )

        # Warn (do NOT raise) for absent keys so the agent can still serve
        # diagnostic responses even when LLMs are unavailable.
        if not self.has_gemini:
            logger.warning(
                "⚠️  GEMINI_API_KEY is not set — Gemini provider will be disabled. "
                "Add it to '%s' to enable AI-powered healing.", _ENV_PATH
            )
        if not self.has_groq:
            logger.warning(
                "⚠️  GROQ_API_KEY is not set — Groq fallback will be disabled. "
                "Add it to '%s' to enable AI-powered healing.", _ENV_PATH
            )
        if not self.has_gemini and not self.has_groq:
            logger.error(
                "❌ Neither GEMINI_API_KEY nor GROQ_API_KEY is configured. "
                "The agent will respond with diagnostic reports instead of patches."
            )

        logger.info(
            "✅ Settings loaded — Gemini: %s | Groq: %s | "
            "Agent port: %d | Max retries: %d",
            "✅ enabled" if self.has_gemini else "❌ no key",
            "✅ enabled" if self.has_groq   else "❌ no key",
            self.agent_port,
            self.max_patch_retries,
        )


# ---------------------------------------------------------------------------
# Module-level singleton — import this everywhere
# ---------------------------------------------------------------------------
settings = Settings()
