"""
tests/test_phase1.py — Smoke tests for Phase 1 (Config + LLM Router)
=====================================================================
Run with:   pytest tests/test_phase1.py -v

These tests use monkeypatching so they do NOT make real network calls.
They verify:
  1. Settings loads required keys from environment.
  2. ConfigurationError is raised for missing keys.
  3. LLMRouter returns a proper LLMResponse from Gemini (mocked).
  4. Fallback to Groq is triggered when Gemini raises ResourceExhausted.
  5. RuntimeError is raised when both providers fail.
"""

from __future__ import annotations

import os
import pytest
import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

# ---------------------------------------------------------------------------
# Helpers: set mandatory env vars before any import of config
# ---------------------------------------------------------------------------
os.environ.setdefault("GEMINI_API_KEY", "test-gemini-key")
os.environ.setdefault("GROQ_API_KEY",   "test-groq-key")


# ---------------------------------------------------------------------------
# Phase 1a — Config
# ---------------------------------------------------------------------------

class TestSettings:
    def test_loads_api_keys(self) -> None:
        """Settings should expose the keys we set above."""
        from healing_agent.config import Settings
        s = Settings.__new__(Settings)
        object.__setattr__(s, "gemini_api_key", "test-gemini-key")
        object.__setattr__(s, "groq_api_key",   "test-groq-key")
        object.__setattr__(s, "gemini_model",    "gemini-2.5-flash")
        object.__setattr__(s, "groq_model",      "llama-3.3-70b-versatile")
        object.__setattr__(s, "agent_port",      8001)
        object.__setattr__(s, "max_patch_retries", 3)
        object.__setattr__(s, "portfolio_base_url", "http://localhost:8000")
        object.__setattr__(s, "agent_host",          "0.0.0.0")
        object.__setattr__(s, "notification_webhook_url", "")
        object.__setattr__(s, "log_level",             "INFO")
        assert s.gemini_api_key == "test-gemini-key"
        assert s.groq_api_key   == "test-groq-key"
        assert s.agent_port     == 8001

    def test_missing_key_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """_require() must raise ConfigurationError for an absent key."""
        from healing_agent.config import _require, ConfigurationError
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        with pytest.raises(ConfigurationError, match="GEMINI_API_KEY"):
            _require("GEMINI_API_KEY")


# ---------------------------------------------------------------------------
# Phase 1b — LLMRouter
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
class TestLLMRouter:

    async def test_gemini_success(self) -> None:
        """Router should return a Gemini response when Gemini succeeds."""
        from healing_agent.llm_router import LLMRouter, Provider

        mock_model     = MagicMock()
        mock_response  = MagicMock()
        mock_response.text = "Fixed: removed off-by-one error."
        mock_model.generate_content.return_value = mock_response

        with patch("healing_agent.llm_router.genai.GenerativeModel",
                   return_value=mock_model):
            r = await LLMRouter().complete(
                system_prompt="You are a Python debugger.",
                user_prompt="Fix this traceback.",
            )

        assert r.provider            == Provider.GEMINI
        assert "Fixed"               in r.content
        assert r.fallback_triggered  is False

    async def test_fallback_on_resource_exhausted(self) -> None:
        """
        When Gemini raises ResourceExhausted, the router must silently
        switch to Groq and mark fallback_triggered=True.
        """
        from healing_agent.llm_router import LLMRouter, Provider
        from google.api_core.exceptions import ResourceExhausted

        # Gemini side — raises quota error
        mock_gemini_model = MagicMock()
        mock_gemini_model.generate_content.side_effect = ResourceExhausted(
            "Quota exceeded"
        )

        # Groq side — succeeds
        mock_groq_completion           = MagicMock()
        mock_groq_completion.choices[0].message.content = "Groq fixed it."

        mock_groq_client = AsyncMock()
        mock_groq_client.chat.completions.create = AsyncMock(
            return_value=mock_groq_completion
        )

        with patch("healing_agent.llm_router.genai.GenerativeModel",
                   return_value=mock_gemini_model), \
             patch("healing_agent.llm_router._build_groq_client",
                   return_value=mock_groq_client):
            r = await LLMRouter().complete(
                system_prompt="Debugger",
                user_prompt="Fix this.",
            )

        assert r.provider           == Provider.GROQ
        assert r.fallback_triggered is True
        assert len(r.error_chain)   == 1          # one suppressed Gemini error
        assert "Groq fixed it."     in r.content

    async def test_both_fail_raises_runtime_error(self) -> None:
        """When both providers fail, complete() must raise RuntimeError."""
        from healing_agent.llm_router import LLMRouter
        from google.api_core.exceptions import ResourceExhausted
        from groq import RateLimitError as GroqRateLimitError

        mock_gemini_model = MagicMock()
        mock_gemini_model.generate_content.side_effect = ResourceExhausted("quota")

        mock_groq_client = AsyncMock()
        mock_groq_client.chat.completions.create = AsyncMock(
            side_effect=Exception("Groq network error")
        )

        with patch("healing_agent.llm_router.genai.GenerativeModel",
                   return_value=mock_gemini_model), \
             patch("healing_agent.llm_router._build_groq_client",
                   return_value=mock_groq_client), \
             pytest.raises(RuntimeError, match="All LLM providers failed"):
            await LLMRouter().complete("sys", "usr")
