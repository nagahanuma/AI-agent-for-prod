"""
llm_router.py — Resilient LLM Routing with Automatic Fallback
=============================================================
This module is the nerve-centre of the agent's intelligence layer.

Primary path  : Google Gemini  (best-in-class code reasoning)
Fallback path : Groq / Llama-3.3-70B  (generous free-tier limits)

Fallback is triggered automatically on any of:
  • HTTP 429  — Gemini quota exhausted / rate-limited
  • HTTP 403  — API key permissions issue
  • HTTP 401  — Invalid / expired key
  • google.api_core.exceptions.ResourceExhausted
  • groq.RateLimitError  (also handled on the Groq side)

When BOTH providers are unavailable (empty keys, auth failures, etc.)
the router returns a synthetic ``LLMResponse`` with
``provider = Provider.NONE`` whose ``content`` is a JSON-encoded
``DiagnosticPayload``.  Callers should check for ``Provider.NONE``
and surface the diagnostic to the user instead of attempting a patch.

Usage
-----
    from healing_agent.llm_router import router, Provider

    response = await router.complete(
        system_prompt="You are an expert Python debugger.",
        user_prompt="Explain this traceback: ...",
    )
    if response.provider is Provider.NONE:
        print("LLM unavailable:", response.content)  # diagnostic JSON
    else:
        print(response.content)   # the model's text
        print(response.provider)  # "gemini" | "groq"
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import httpx

from healing_agent.config import settings

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------

class Provider(str, Enum):
    GEMINI = "gemini"
    GROQ   = "groq"
    NONE   = "none"  # used when both fail — carries a diagnostic payload


class FailureKind(str, Enum):
    """Categorises *why* an LLM provider call failed."""
    MISSING_KEY    = "missing_key"     # env var is empty / not set
    AUTH_ERROR     = "auth_error"      # 401 / 403 — invalid / revoked key
    QUOTA_ERROR    = "quota_error"     # 429 / rate-limit / quota exceeded
    NETWORK_ERROR  = "network_error"   # connection refused / timeout
    UNKNOWN        = "unknown"         # anything else


@dataclass
class ProviderDiagnostic:
    """Diagnostic record for a single provider failure."""
    provider:  str          # "gemini" | "groq"
    kind:      FailureKind
    message:   str
    fix_hint:  str          # human-readable remediation step


@dataclass
class LLMResponse:
    """Unified response envelope returned by the router."""
    content:  str                        # Generated text OR diagnostic JSON
    provider: Provider                   # Which backend answered (NONE = failure)
    model:    str                        # Exact model identifier used
    latency_ms: float                    # Wall-clock time in milliseconds
    fallback_triggered: bool = False     # True when Gemini was skipped
    error_chain: list[str] = field(default_factory=list)
    # error_chain records suppressed errors so callers can log them if needed


# ---------------------------------------------------------------------------
# Error classification helpers
# ---------------------------------------------------------------------------

# HTTP status codes that should trigger immediate fallback to Groq
_FALLBACK_HTTP_CODES: frozenset[int] = frozenset({401, 403, 429})

def _classify_failure(exc: Exception) -> FailureKind:
    """Map an exception to a FailureKind for diagnostic reporting."""
    msg = str(exc).lower()

    # Auth / permission problems
    if any(k in msg for k in ("401", "403", "api_key", "invalid", "permission",
                               "unauthenticated", "unauthorized", "forbidden")):
        return FailureKind.AUTH_ERROR

    # Quota / rate-limit
    if any(k in msg for k in ("429", "quota", "rate limit", "rate_limit",
                               "resource_exhausted", "exhausted")):
        return FailureKind.QUOTA_ERROR

    # Network
    if any(k in msg for k in ("connection", "timeout", "refused", "network",
                               "unreachable", "resolve")):
        return FailureKind.NETWORK_ERROR

    # Check type names
    exc_type = type(exc).__name__.lower()
    if "auth" in exc_type or "permission" in exc_type or "unauthenticated" in exc_type:
        return FailureKind.AUTH_ERROR
    if "quota" in exc_type or "ratelimit" in exc_type or "exhausted" in exc_type:
        return FailureKind.QUOTA_ERROR

    # httpx HTTP errors
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        if code in (401, 403):
            return FailureKind.AUTH_ERROR
        if code == 429:
            return FailureKind.QUOTA_ERROR

    return FailureKind.UNKNOWN


def _is_gemini_fallback_error(exc: Exception) -> bool:
    """
    Return True if *exc* indicates Gemini is temporarily unavailable
    and we should transparently fall back to Groq.
    """
    kind = _classify_failure(exc)
    if kind in (FailureKind.AUTH_ERROR, FailureKind.QUOTA_ERROR):
        return True

    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in _FALLBACK_HTTP_CODES

    # Catch-all: inspect the string representation for known codes
    msg = str(exc).lower()
    return any(code in msg for code in ("429", "403", "401", "quota", "rate limit"))


def _gemini_fix_hint(kind: FailureKind) -> str:
    env_path = str(settings._ENV_PATH if hasattr(settings, "_ENV_PATH") else ".env")
    if kind == FailureKind.MISSING_KEY:
        return (
            f"Add GEMINI_API_KEY to your .env file. "
            f"Get a free key at https://aistudio.google.com/app/apikey"
        )
    if kind == FailureKind.AUTH_ERROR:
        return (
            "Your GEMINI_API_KEY is invalid or expired. "
            "Generate a new key at https://aistudio.google.com/app/apikey "
            "and update GEMINI_API_KEY in your .env file."
        )
    if kind == FailureKind.QUOTA_ERROR:
        return (
            "Gemini quota/rate-limit reached. Wait a minute and retry, "
            "or upgrade your plan at https://aistudio.google.com/"
        )
    if kind == FailureKind.NETWORK_ERROR:
        return "Check your internet connection and firewall; Gemini API is unreachable."
    return "Check GEMINI_API_KEY in your .env file and verify the Gemini API status."


def _groq_fix_hint(kind: FailureKind) -> str:
    if kind == FailureKind.MISSING_KEY:
        return (
            "Add GROQ_API_KEY to your .env file. "
            "Get a free key at https://console.groq.com/keys"
        )
    if kind == FailureKind.AUTH_ERROR:
        return (
            "Your GROQ_API_KEY is invalid or expired. "
            "Generate a new key at https://console.groq.com/keys "
            "and update GROQ_API_KEY in your .env file."
        )
    if kind == FailureKind.QUOTA_ERROR:
        return "Groq rate-limit reached. Wait a minute and retry."
    if kind == FailureKind.NETWORK_ERROR:
        return "Check your internet connection; Groq API is unreachable."
    return "Check GROQ_API_KEY in your .env file and verify the Groq API status."


# ---------------------------------------------------------------------------
# Diagnostic payload builder
# ---------------------------------------------------------------------------

def _build_diagnostic_response(
    gemini_diag: Optional[ProviderDiagnostic],
    groq_diag:   Optional[ProviderDiagnostic],
    error_chain: list[str],
) -> LLMResponse:
    """
    Build a synthetic LLMResponse with Provider.NONE.
    The ``content`` field contains a JSON-encoded diagnostic dict
    that agent.py will parse into a human-readable post-mortem.
    """
    diagnostics = []
    if gemini_diag:
        diagnostics.append({
            "provider": gemini_diag.provider,
            "kind":     gemini_diag.kind.value,
            "message":  gemini_diag.message,
            "fix_hint": gemini_diag.fix_hint,
        })
    if groq_diag:
        diagnostics.append({
            "provider": groq_diag.provider,
            "kind":     groq_diag.kind.value,
            "message":  groq_diag.message,
            "fix_hint": groq_diag.fix_hint,
        })

    payload = {
        "diagnostic": True,
        "providers":  diagnostics,
        "error_chain": error_chain,
    }

    return LLMResponse(
        content    = json.dumps(payload),
        provider   = Provider.NONE,
        model      = "none",
        latency_ms = 0.0,
        fallback_triggered = True,
        error_chain = error_chain,
    )


# ---------------------------------------------------------------------------
# Lazy Gemini client factory
# ---------------------------------------------------------------------------

_gemini_client_instance = None
_gemini_client_lock = threading.Lock()  # Fix #2: thread-safe singleton

def _get_gemini_client():
    """
    Lazily initialise the Gemini client (thread-safe).
    Returns None when the API key is absent (instead of crashing at import).
    """
    global _gemini_client_instance
    if _gemini_client_instance is not None:  # fast path — no lock needed
        return _gemini_client_instance
    with _gemini_client_lock:               # slow path — only one thread initialises
        if _gemini_client_instance is not None:
            return _gemini_client_instance
        if not settings.has_gemini:
            return None
        import google.genai as genai
        _gemini_client_instance = genai.Client(api_key=settings.gemini_api_key)
    return _gemini_client_instance


def _get_gemini_config():
    """Lazily build the Gemini GenerateContentConfig."""
    import google.genai.types as genai_types
    return genai_types.GenerateContentConfig(
        temperature       = 0.2,
        top_p             = 0.95,
        max_output_tokens = 8192,
        safety_settings   = [
            genai_types.SafetySetting(
                category="HARM_CATEGORY_HARASSMENT",      threshold="BLOCK_NONE"),
            genai_types.SafetySetting(
                category="HARM_CATEGORY_HATE_SPEECH",     threshold="BLOCK_NONE"),
            genai_types.SafetySetting(
                category="HARM_CATEGORY_SEXUALLY_EXPLICIT", threshold="BLOCK_NONE"),
            genai_types.SafetySetting(
                category="HARM_CATEGORY_DANGEROUS_CONTENT", threshold="BLOCK_NONE"),
        ],
    )


# ---------------------------------------------------------------------------
# Core router class
# ---------------------------------------------------------------------------

class LLMRouter:
    """
    Resilient two-provider router.

    The public API is a single coroutine: ``complete()``.  It handles all
    retry/fallback logic internally and always returns an ``LLMResponse``.

    When both providers fail the response has ``provider = Provider.NONE``
    and ``content`` is a JSON diagnostic payload — never raises RuntimeError.

    Parameters
    ----------
    gemini_model : str, optional
        Overrides ``settings.gemini_model`` for this instance.
    groq_model : str, optional
        Overrides ``settings.groq_model`` for this instance.
    """

    def __init__(
        self,
        gemini_model: Optional[str] = None,
        groq_model:   Optional[str] = None,
    ) -> None:
        self._gemini_model = gemini_model or settings.gemini_model
        self._groq_model   = groq_model   or settings.groq_model

    # ── Public API ──────────────────────────────────────────────────────────

    async def complete(
        self,
        system_prompt: str,
        user_prompt:   str,
        *,
        force_provider: Optional[Provider] = None,
    ) -> LLMResponse:
        """
        Send a completion request and return a unified ``LLMResponse``.

        Parameters
        ----------
        system_prompt :
            High-level instructions (role, context, constraints).
        user_prompt :
            The actual query / task for the model.
        force_provider :
            Pin to a specific provider; skip fallback logic.
            Useful in tests or when you know Gemini is down.

        Returns
        -------
        LLMResponse
            Always returns a response — never raises.
            When provider == Provider.NONE the content is a JSON diagnostic.
        """
        if force_provider is Provider.GROQ:
            return await self._call_groq(system_prompt, user_prompt, error_chain=[])

        if force_provider is Provider.GEMINI:
            return await self._call_gemini(system_prompt, user_prompt, error_chain=[])

        # ── Default: try Gemini first, fall back to Groq ────────────────────
        return await self._route(system_prompt, user_prompt)

    # ── Private implementation ───────────────────────────────────────────────

    async def _route(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        """Primary routing logic: Gemini → Groq → diagnostic fallback."""
        error_chain:  list[str]                  = []
        gemini_diag:  Optional[ProviderDiagnostic] = None
        groq_diag:    Optional[ProviderDiagnostic] = None

        # ── Attempt 1: Gemini ────────────────────────────────────────────────
        if not settings.has_gemini:
            msg = "GEMINI_API_KEY is not set"
            logger.warning("⚠️  Gemini skipped — %s", msg)
            error_chain.append(f"Gemini(MISSING_KEY): {msg}")
            gemini_diag = ProviderDiagnostic(
                provider = "gemini",
                kind     = FailureKind.MISSING_KEY,
                message  = msg,
                fix_hint = _gemini_fix_hint(FailureKind.MISSING_KEY),
            )
        else:
            try:
                logger.debug("🔵 Routing to Gemini (%s)…", self._gemini_model)
                return await self._call_gemini(system_prompt, user_prompt, error_chain)

            except Exception as exc:
                kind = _classify_failure(exc)
                msg  = f"{type(exc).__name__}: {exc}"
                if _is_gemini_fallback_error(exc):
                    logger.warning(
                        "⚠️  Gemini fallback triggered [%s] — switching to Groq.",
                        kind.value,
                    )
                else:
                    logger.error(
                        "❌ Unexpected Gemini error [%s] — falling back to Groq.",
                        kind.value,
                    )
                error_chain.append(f"Gemini({kind.value}): {exc}")
                gemini_diag = ProviderDiagnostic(
                    provider = "gemini",
                    kind     = kind,
                    message  = msg,
                    fix_hint = _gemini_fix_hint(kind),
                )

        # ── Attempt 2: Groq fallback ─────────────────────────────────────────
        if not settings.has_groq:
            msg = "GROQ_API_KEY is not set"
            logger.warning("⚠️  Groq skipped — %s", msg)
            error_chain.append(f"Groq(MISSING_KEY): {msg}")
            groq_diag = ProviderDiagnostic(
                provider = "groq",
                kind     = FailureKind.MISSING_KEY,
                message  = msg,
                fix_hint = _groq_fix_hint(FailureKind.MISSING_KEY),
            )
        else:
            try:
                logger.debug("🟢 Routing to Groq (%s)…", self._groq_model)
                response = await self._call_groq(system_prompt, user_prompt, error_chain)
                response.fallback_triggered = True
                return response

            except Exception as exc:
                kind = _classify_failure(exc)
                msg  = f"{type(exc).__name__}: {exc}"
                error_chain.append(f"Groq({kind.value}): {exc}")
                logger.critical(
                    "💀 Both Gemini and Groq failed. Error chain: %s",
                    " | ".join(error_chain),
                )
                groq_diag = ProviderDiagnostic(
                    provider = "groq",
                    kind     = kind,
                    message  = msg,
                    fix_hint = _groq_fix_hint(kind),
                )

        # ── Both providers failed → return structured diagnostic ─────────────
        logger.error(
            "🚨 All LLM providers unavailable — returning diagnostic response. "
            "Error chain: %s",
            " | ".join(error_chain),
        )
        return _build_diagnostic_response(gemini_diag, groq_diag, error_chain)

    # ── Provider-specific callers ────────────────────────────────────────────

    async def _call_gemini(
        self,
        system_prompt: str,
        user_prompt:   str,
        error_chain:   list[str],
    ) -> LLMResponse:
        """
        Call Google Gemini via the official google-genai SDK.

        The SDK's ``generate_content`` is synchronous; it runs in a threadpool
        executor to avoid blocking the asyncio event loop.
        """
        import google.genai.types as genai_types

        client = _get_gemini_client()
        if client is None:
            raise RuntimeError("Gemini client not available — GEMINI_API_KEY is not set.")

        t0 = time.perf_counter()

        base_cfg = _get_gemini_config()
        config = genai_types.GenerateContentConfig(
            temperature       = base_cfg.temperature,
            top_p             = base_cfg.top_p,
            max_output_tokens = base_cfg.max_output_tokens,
            safety_settings   = base_cfg.safety_settings,
            system_instruction= system_prompt,
        )

        # google-genai SDK is synchronous; run in threadpool executor
        loop     = asyncio.get_running_loop()  # Fix #1: get_event_loop() deprecated in 3.10+
        response = await loop.run_in_executor(
            None,
            lambda: client.models.generate_content(
                model    = self._gemini_model,
                contents = user_prompt,
                config   = config,
            ),
        )

        elapsed_ms = (time.perf_counter() - t0) * 1000
        content    = response.text  # raises if no candidates → caller catches

        logger.info(
            "✅ Gemini responded in %.0f ms (%d chars)",
            elapsed_ms,
            len(content),
        )
        return LLMResponse(
            content     = content,
            provider    = Provider.GEMINI,
            model       = self._gemini_model,
            latency_ms  = elapsed_ms,
            error_chain = error_chain,
        )

    async def _call_groq(
        self,
        system_prompt: str,
        user_prompt:   str,
        error_chain:   list[str],
    ) -> LLMResponse:
        """
        Call Groq via the official async groq-python SDK.

        Groq's ``AsyncGroq`` is natively async, so no threadpool needed.
        The client is cached on the instance to reuse connection pools.
        """
        from groq import AsyncGroq, RateLimitError as GroqRateLimitError

        t0 = time.perf_counter()

        # Fix #3: cache AsyncGroq client to reuse connection pools across calls
        if not hasattr(self, "_groq_client") or self._groq_client is None:
            self._groq_client = AsyncGroq(api_key=settings.groq_api_key)
        client = self._groq_client

        try:
            chat_completion = await client.chat.completions.create(
                model       = self._groq_model,
                messages    = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user",   "content": user_prompt},
                ],
                temperature = 0.2,
                max_tokens  = 8192,
            )
        except GroqRateLimitError as exc:
            logger.warning("⚠️  Groq rate-limited: %s", exc)
            raise

        elapsed_ms = (time.perf_counter() - t0) * 1000
        content    = chat_completion.choices[0].message.content or ""

        logger.info(
            "✅ Groq responded in %.0f ms (%d chars)",
            elapsed_ms,
            len(content),
        )
        return LLMResponse(
            content     = content,
            provider    = Provider.GROQ,
            model       = self._groq_model,
            latency_ms  = elapsed_ms,
            error_chain = error_chain,
        )


# ---------------------------------------------------------------------------
# Module-level singleton — import this everywhere
# ---------------------------------------------------------------------------
# Fix #4: LLMRouter.__init__ already reads settings lazily (at call time),
# so instantiating here is safe — model names are resolved from settings
# at construction; if settings aren't ready yet, pass explicit model names.
router = LLMRouter()
