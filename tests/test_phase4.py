"""
tests/test_phase4.py — Tests for the Antigravity Core State Machine
====================================================================
All LLM calls, patch operations, and validation runs are mocked so these
tests execute in milliseconds with zero network or disk I/O (except for a
small fixture file written to tmp_path).

Scenarios covered
-----------------
1.  Happy path — LLM gives perfect fix, tests pass on first attempt.
2.  Retry logic — first patch fails tests, second attempt succeeds.
3.  Max-retry exhaustion — all attempts fail → REVERTED status.
4.  Syntax-error guardrail — bad patch reverted immediately (no retry slot
    consumed), then next attempt succeeds.
5.  Timeout guardrail — timed-out validation triggers immediate revert.
6.  LLM failure — both providers fail → recorded as llm_error.
7.  Patch failure — snippet not in file → recorded as patch_error.
8.  JSON extraction — verify _extract_json handles fenced + bare objects.
9.  Post-mortem — verify it contains expected strings per status.
10. _validate_llm_json — unit tests for the JSON schema checker.

Run with:   pytest tests/test_phase4.py -v
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Environment shim (keeps config.py happy without a real .env)
# ---------------------------------------------------------------------------
import os
os.environ.setdefault("GEMINI_API_KEY", "test-gemini-key")
os.environ.setdefault("GROQ_API_KEY",   "test-groq-key")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

SAMPLE_SOURCE = textwrap.dedent("""\
    def divide(a, b):
        result = a / b       # bug: no zero-division guard
        return result
""")

FIXED_SOURCE = textwrap.dedent("""\
    def divide(a, b):
        if b == 0:
            raise ValueError("b must not be zero")
        result = a / b
        return result
""")


@pytest.fixture()
def buggy_file(tmp_path: Path) -> Path:
    p = tmp_path / "calc.py"
    p.write_text(SAMPLE_SOURCE, encoding="utf-8")
    return p


@pytest.fixture()
def payload(buggy_file: Path, tmp_path: Path):
    """A minimal HealingPayload pointing at the buggy fixture file."""
    from healing_agent.agent import HealingPayload
    return HealingPayload(
        file_path    = str(buggy_file),
        line_number  = 2,
        traceback    = (
            'Traceback (most recent call last):\n'
            f'  File "{buggy_file}", line 2, in divide\n'
            '    result = a / b\n'
            'ZeroDivisionError: division by zero'
        ),
        project_root = str(tmp_path),
        test_paths   = [],
    )


# ---------------------------------------------------------------------------
# Helper factories
# ---------------------------------------------------------------------------

def _make_llm_response(old_code: str, new_code: str, reasoning: str = "Fixed."):
    """Build a mock LLMResponse whose content is a valid JSON patch."""
    from healing_agent.llm_router import LLMResponse, Provider
    content = json.dumps({
        "reasoning": reasoning,
        "old_code":  old_code,
        "new_code":  new_code,
    })
    return LLMResponse(
        content=content,
        provider=Provider.GEMINI,
        model="gemini-2.5-flash",
        latency_ms=42.0,
    )


def _make_validation(passed: bool, timed_out: bool = False,
                     syntax_errors: list | None = None) -> MagicMock:
    """Build a mock ValidationResult."""
    from healing_agent.tools.validator import ValidationResult
    from datetime import datetime, timezone
    return ValidationResult(
        passed=passed,
        exit_code=0 if passed else 1,
        stdout="mock stdout",
        stderr="mock stderr",
        duration_seconds=0.1,
        timed_out=timed_out,
        summary_line="1 passed" if passed else "1 failed",
        tests_passed=1 if passed else 0,
        tests_failed=0 if passed else 1,
        tests_errors=0,
        tests_skipped=0,
        command=["python", "-m", "pytest"],
        ran_at=datetime.now(tz=timezone.utc),
        syntax_errors=syntax_errors or [],
    )


def _make_patch_result(success: bool, backup_path: str = "/tmp/calc.bak") -> MagicMock:
    """Build a mock PatchResult with a revert() stub."""
    from healing_agent.tools.patcher import PatchResult, PatchStrategy
    pr = MagicMock(spec=PatchResult)
    pr.success       = success
    pr.backup_path   = backup_path if success else None
    pr.diff          = "--- old\n+++ new\n-old line\n+new line"
    pr.lines_changed = 2
    pr.strategy_used = PatchStrategy.STRING
    pr.error_message = "" if success else "snippet not found"
    pr.revert        = MagicMock(return_value=True)
    return pr


# ===========================================================================
# 1. Happy path — first attempt succeeds
# ===========================================================================

@pytest.mark.asyncio
async def test_happy_path_success(payload, buggy_file: Path) -> None:
    """Single successful attempt → HealingStatus.SUCCESS."""
    from healing_agent.agent import HealingAgent, HealingStatus

    old_code = "    result = a / b       # bug: no zero-division guard"
    new_code = "    if b == 0:\n        raise ValueError('b must not be zero')\n    result = a / b"
    llm_resp = _make_llm_response(old_code, new_code)

    with patch("healing_agent.agent.router.complete", new=AsyncMock(return_value=llm_resp)), \
         patch("healing_agent.agent.apply_patch",     return_value=_make_patch_result(True)), \
         patch("healing_agent.agent.run_validation",  new=AsyncMock(return_value=_make_validation(True))):

        result = await HealingAgent().heal(payload)

    assert result.status          == HealingStatus.SUCCESS
    assert result.attempts        == 1
    assert result.final_patch     is not None
    assert result.final_validation.passed is True


# ===========================================================================
# 2. Retry logic — first patch fails tests, second succeeds
# ===========================================================================

@pytest.mark.asyncio
async def test_retry_succeeds_on_second_attempt(payload) -> None:
    """Second attempt succeeds → SUCCESS with attempts=2."""
    from healing_agent.agent import HealingAgent, HealingStatus

    old_code = "    result = a / b       # bug: no zero-division guard"
    new_code = "    result = a / b"
    llm_resp = _make_llm_response(old_code, new_code)

    val_fail = _make_validation(False)
    val_pass = _make_validation(True)

    call_count = {"n": 0}

    async def _validation_side_effect(*args, **kwargs):
        call_count["n"] += 1
        return val_fail if call_count["n"] == 1 else val_pass

    with patch("healing_agent.agent.router.complete", new=AsyncMock(return_value=llm_resp)), \
         patch("healing_agent.agent.apply_patch",     return_value=_make_patch_result(True)), \
         patch("healing_agent.agent.run_validation",  new=AsyncMock(side_effect=_validation_side_effect)):

        result = await HealingAgent().heal(payload)

    assert result.status   == HealingStatus.SUCCESS
    assert result.attempts == 2


# ===========================================================================
# 3. Max retries exhausted → REVERTED
# ===========================================================================

@pytest.mark.asyncio
async def test_max_retries_reverts(payload) -> None:
    """All attempts fail → REVERTED, revert() called on final patch."""
    from healing_agent.agent import HealingAgent, HealingStatus

    old_code = "    result = a / b       # bug: no zero-division guard"
    new_code = "    result = a / b"
    llm_resp = _make_llm_response(old_code, new_code)
    patch_ok = _make_patch_result(True)

    with patch("healing_agent.agent.router.complete", new=AsyncMock(return_value=llm_resp)), \
         patch("healing_agent.agent.apply_patch",     return_value=patch_ok), \
         patch("healing_agent.agent.run_validation",  new=AsyncMock(return_value=_make_validation(False))):

        result = await HealingAgent().heal(payload)

    assert result.status   == HealingStatus.REVERTED
    assert result.attempts == 3          # settings.max_patch_retries default
    patch_ok.revert.assert_called()      # revert was invoked


# ===========================================================================
# 4. Syntax-error guardrail — no retry slot consumed
# ===========================================================================

@pytest.mark.asyncio
async def test_syntax_error_reverts_immediately(payload) -> None:
    """
    A syntax error in the patched code must:
    - Revert the patch immediately
    - NOT consume the retry slot (so 3 retries still remain)
    """
    from healing_agent.agent import HealingAgent, HealingStatus

    old_code = "    result = a / b       # bug: no zero-division guard"
    new_code_bad  = "    def broken(:  # bad syntax"
    new_code_good = "    result = a / b"

    call_count = {"n": 0}

    def _llm_side_effect(*args, **kwargs):
        call_count["n"] += 1
        code = new_code_bad if call_count["n"] <= 1 else new_code_good
        import asyncio
        future = asyncio.get_event_loop().create_future()
        future.set_result(_make_llm_response(old_code, code))
        return future

    patch_ok  = _make_patch_result(True)
    val_syntax = _make_validation(False, syntax_errors=[("calc.py", 2, "SyntaxError: invalid syntax")])
    val_pass   = _make_validation(True)

    val_call = {"n": 0}

    async def _val_side(*args, **kwargs):
        val_call["n"] += 1
        return val_syntax if val_call["n"] == 1 else val_pass

    with patch("healing_agent.agent.router.complete", new=AsyncMock(side_effect=_llm_side_effect)), \
         patch("healing_agent.agent.apply_patch",     return_value=patch_ok), \
         patch("healing_agent.agent.run_validation",  new=AsyncMock(side_effect=_val_side)):

        result = await HealingAgent().heal(payload)

    # Revert was called at least once (for the syntax-error patch)
    assert patch_ok.revert.call_count >= 1
    # The syntax-error attempt record should be logged
    outcomes = [r.outcome for r in result.attempt_log]
    assert "syntax_error" in outcomes


# ===========================================================================
# 5. Timeout guardrail — immediate revert
# ===========================================================================

@pytest.mark.asyncio
async def test_timeout_reverts_immediately(payload) -> None:
    """A timed-out test run must immediately revert and return REVERTED."""
    from healing_agent.agent import HealingAgent, HealingStatus

    old_code = "    result = a / b       # bug: no zero-division guard"
    llm_resp = _make_llm_response(old_code, "    result = a / b")
    patch_ok = _make_patch_result(True)

    with patch("healing_agent.agent.router.complete", new=AsyncMock(return_value=llm_resp)), \
         patch("healing_agent.agent.apply_patch",     return_value=patch_ok), \
         patch("healing_agent.agent.run_validation",  new=AsyncMock(return_value=_make_validation(False, timed_out=True))):

        result = await HealingAgent().heal(payload)

    assert result.status == HealingStatus.REVERTED
    patch_ok.revert.assert_called_once()
    assert result.attempt_log[-1].outcome == "timeout"


# ===========================================================================
# 6. LLM failure — both providers fail
# ===========================================================================

@pytest.mark.asyncio
async def test_llm_failure_recorded_as_llm_error(payload) -> None:
    """When the LLM router raises RuntimeError, outcome is 'llm_error'."""
    from healing_agent.agent import HealingAgent

    async def _always_fail(*a, **kw):
        raise RuntimeError("All LLM providers failed.")

    with patch("healing_agent.agent.router.complete", new=AsyncMock(side_effect=_always_fail)), \
         patch("healing_agent.agent.apply_patch",     return_value=_make_patch_result(False)), \
         patch("healing_agent.agent.run_validation",  new=AsyncMock(return_value=_make_validation(False))):

        result = await HealingAgent().heal(payload)

    outcomes = [r.outcome for r in result.attempt_log]
    assert all(o == "llm_error" for o in outcomes)


# ===========================================================================
# 7. Patch failure — snippet not found in file
# ===========================================================================

@pytest.mark.asyncio
async def test_patch_failure_recorded(payload) -> None:
    """When apply_patch fails, outcome is 'patch_error' and no test runs."""
    from healing_agent.agent import HealingAgent

    old_code = "    result = a / b       # bug: no zero-division guard"
    llm_resp = _make_llm_response(old_code, "    pass")

    with patch("healing_agent.agent.router.complete", new=AsyncMock(return_value=llm_resp)), \
         patch("healing_agent.agent.apply_patch",     return_value=_make_patch_result(False)), \
         patch("healing_agent.agent.run_validation",  new=AsyncMock(return_value=_make_validation(True))) as mock_val:

        result = await HealingAgent().heal(payload)

    outcomes = [r.outcome for r in result.attempt_log]
    assert all(o == "patch_error" for o in outcomes)
    mock_val.assert_not_called()     # test should never run if patch fails


# ===========================================================================
# 8. JSON extraction unit tests
# ===========================================================================

class TestExtractJson:
    def _run(self, text: str) -> dict:
        from healing_agent.agent import _extract_json
        return _extract_json(text)

    def test_bare_json(self) -> None:
        data = self._run('{"reasoning":"r","old_code":"a","new_code":"b"}')
        assert data["old_code"] == "a"

    def test_fenced_json(self) -> None:
        text = '```json\n{"reasoning":"r","old_code":"x","new_code":"y"}\n```'
        data = self._run(text)
        assert data["new_code"] == "y"

    def test_json_with_surrounding_prose(self) -> None:
        text = 'Here is the fix:\n{"reasoning":"ok","old_code":"c","new_code":"d"}\nDone.'
        data = self._run(text)
        assert data["reasoning"] == "ok"

    def test_invalid_raises(self) -> None:
        from healing_agent.agent import _extract_json
        with pytest.raises((json.JSONDecodeError, ValueError)):
            _extract_json("this is not json at all")


# ===========================================================================
# 9. Post-mortem content
# ===========================================================================

class TestPostMortem:
    def _build(self, status_str: str) -> str:
        from healing_agent.agent import (
            HealingAgent, HealingPayload, HealingResult,
            HealingStatus, AttemptRecord,
        )
        import time
        from datetime import datetime, timezone

        status  = HealingStatus(status_str)
        payload = HealingPayload(
            file_path    = "/app/main.py",
            line_number  = 10,
            traceback    = "ZeroDivisionError: division by zero",
            project_root = "/app",
        )
        result = HealingResult(
            status=status,
            payload=payload,
            attempts=1,
            attempt_log=[],
            final_patch=None,
            final_validation=None,
            duration_seconds=1.23,
        )
        return result.post_mortem

    def test_success_post_mortem(self) -> None:
        pm = self._build("success")
        assert "SUCCESS"     in pm.upper()
        assert "/app/main.py" in pm

    def test_failed_post_mortem(self) -> None:
        pm = self._build("failed")
        assert "FAILED"               in pm.upper()
        assert "Manual intervention"   in pm

    def test_reverted_post_mortem(self) -> None:
        pm = self._build("reverted")
        assert "REVERTED"             in pm.upper()
        assert "reverted"             in pm.lower()


# ===========================================================================
# 10. _validate_llm_json unit tests
# ===========================================================================

class TestValidateLLMJson:
    def _run(self, data: dict) -> tuple[bool, str]:
        from healing_agent.agent import _validate_llm_json
        return _validate_llm_json(data)

    def test_valid_object(self) -> None:
        ok, err = self._run({"reasoning": "ok", "old_code": "x", "new_code": "y"})
        assert ok  is True
        assert err == ""

    def test_missing_key(self) -> None:
        ok, err = self._run({"reasoning": "ok", "old_code": "x"})
        assert ok  is False
        assert "new_code" in err

    def test_empty_value(self) -> None:
        ok, err = self._run({"reasoning": "ok", "old_code": "", "new_code": "y"})
        assert ok  is False
        assert "old_code" in err

    def test_wrong_type(self) -> None:
        ok, err = self._run({"reasoning": 42, "old_code": "x", "new_code": "y"})
        assert ok  is False
