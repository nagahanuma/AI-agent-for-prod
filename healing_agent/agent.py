"""
agent.py — Antigravity Core State Machine
==========================================
This module orchestrates the full self-healing cycle for a single error
event.  It wires together every tool from Phase 1–3 into a deterministic
state machine:

    OBSERVE → ANALYZE → PATCH → TEST
                                  │
                          ┌───────┴──────────┐
                     pass │                  │ fail
                          ▼                  ▼
                       SUCCESS          (retry loop)
                                             │
                                      max retries hit?
                                        │         │
                                      yes         no
                                        │         │
                                     REVERT    ANALYZE (next attempt)

Safety guardrails
-----------------
* Maximum ``max_retries`` patch-test cycles (default from settings, 3).
* Any syntax error in the patched code triggers an *immediate* revert
  without consuming a retry slot.
* A timed-out test run also triggers an immediate revert.
* On every retry the full context is re-sent to the LLM along with the
  previous failed diff, so the model can reason about *why* its last fix
  was wrong.

Prompt design
-------------
The LLM is asked to respond with a JSON object:

    {
      "reasoning": "...",
      "old_code":  "exact snippet to replace",
      "new_code":  "replacement snippet"
    }

``old_code`` must be an exact substring of the source file so
``apply_patch`` can locate it without ambiguity.

Usage
-----
    from healing_agent.agent import HealingAgent, HealingPayload

    agent = HealingAgent()
    result = await agent.heal(HealingPayload(
        file_path    = "e:/portfolio/app/auth.py",
        line_number  = 47,
        traceback    = "...",
        project_root = "e:/portfolio",
        test_paths   = ["tests/test_auth.py"],
    ))

    print(result.status)       # HealingStatus.SUCCESS / FAILED / REVERTED
    print(result.post_mortem)  # ready to send to Discord
"""

from __future__ import annotations

import json
import logging
import re
import textwrap
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum, auto
from pathlib import Path
from typing import Optional

from healing_agent.config import settings
from healing_agent.llm_router import LLMResponse, Provider, router
from healing_agent.tools.discovery import CodeContext, discover_code
from healing_agent.tools.patcher import PatchResult, PatchStrategy, apply_patch
from healing_agent.tools.validator import ValidationResult, run_validation

import json as _json

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# State enum
# ---------------------------------------------------------------------------

class HealingStatus(str, Enum):
    """Terminal status of a healing run."""
    SUCCESS  = "success"    # analysis completed — summary + suggestions returned
    FAILED   = "failed"     # LLM unavailable or analysis could not be produced
    REVERTED = "reverted"   # patch was applied but rolled back after failed validation


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass
class HealingPayload:
    """
    Input to the healing agent — mirrors the Phase-5 webhook body.

    Attributes
    ----------
    file_path :
        Absolute or project-relative path to the file that raised the error.
    line_number :
        1-indexed line number from the traceback.
    traceback :
        Full Python traceback string as it appeared in the logs.
    project_root :
        Root directory of the portfolio project.  Pytest is invoked from here.
    test_paths :
        Optional list of test files to run.  Empty → full suite.
    context_window :
        Lines of surrounding code to show the LLM (default ±30).
    error_type :
        Optional short label, e.g. "ZeroDivisionError".  Extracted from
        the traceback automatically if not provided.
    """
    file_path:      str
    line_number:    int
    traceback:      str
    project_root:   str
    test_paths:     list[str]  = field(default_factory=list)
    context_window: int        = 30
    error_type:     str        = ""

    def __post_init__(self) -> None:
        if not self.error_type:
            # Auto-extract: last line of traceback usually has the type
            for line in reversed(self.traceback.strip().splitlines()):
                line = line.strip()
                if line and ":" in line and not line.startswith(" "):
                    self.error_type = line.split(":")[0].strip()
                    break


@dataclass
class AttemptRecord:
    """Log entry for a single patch-test cycle."""
    attempt_number:    int
    llm_reasoning:     str
    old_code:          str
    new_code:          str
    patch_result:      Optional[PatchResult]
    validation_result: Optional[ValidationResult]
    outcome:           str     # "pass" | "fail" | "syntax_error" | "timeout" | "llm_error"


@dataclass
class HealingResult:
    """
    Full result returned by ``HealingAgent.heal()``.

    Attributes
    ----------
    status :
        Terminal state of the healing run.
    payload :
        The original input payload.
    attempts :
        Number of patch-test cycles executed.
    attempt_log :
        Ordered list of ``AttemptRecord`` entries for audit / debugging.
    final_patch :
        The ``PatchResult`` of the last successfully applied patch.
        ``None`` if no patch was ever applied.
    final_validation :
        The ``ValidationResult`` that caused the run to succeed or terminate.
    duration_seconds :
        Total wall-clock time of the healing run.
    post_mortem :
        Markdown-formatted summary suitable for a Discord / Slack message.
    """
    status:            HealingStatus
    payload:           HealingPayload
    attempts:          int
    attempt_log:       list[AttemptRecord]
    final_patch:       Optional[PatchResult]
    final_validation:  Optional[ValidationResult]
    duration_seconds:  float
    post_mortem:       str = ""

    def __post_init__(self) -> None:
        if not self.post_mortem:
            self.post_mortem = _build_post_mortem(self)


# ---------------------------------------------------------------------------
# LLM prompt templates
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = textwrap.dedent("""\
    You are Antigravity, an expert Python error analysis agent.
    Your task: read a Python traceback and the surrounding code context,
    then produce a clear diagnostic report explaining what went wrong
    and how to fix it — WITHOUT modifying any code yourself.

    RULES:
    1. Respond ONLY with a valid JSON object — no markdown fences, no prose.
    2. The JSON must have exactly three keys: "summary", "root_cause", "solutions".
    3. "summary"    : one or two plain-English sentences describing what error occurred
                      and where. Suitable for a non-technical audience.
    4. "root_cause" : a technical explanation of WHY this error happened — what
                      condition, misconfiguration, or bug triggered it.
    5. "solutions"  : a JSON array of 2–4 concrete, actionable fix suggestions.
                      Each item is a string starting with a numbered step.
                      Order from quickest/easiest to most thorough.
    6. Do NOT include code diffs, old_code, new_code, or any patch instructions.
""")


def _build_user_prompt(ctx: CodeContext, traceback: str) -> str:
    """Construct the user-turn prompt for diagnostic analysis."""
    parts: list[str] = [
        "## TRACEBACK",
        "```",
        traceback.strip(),
        "```",
        "",
        "## CODE CONTEXT (around the error line)",
        "```python",
        ctx.to_prompt_block(),
        "```",
        "",
        "Analyse the traceback and code context above.",
        "Respond with the JSON diagnostic object containing:",
        '  "summary"    — plain-English description of what went wrong',
        '  "root_cause" — technical explanation of why it happened',
        '  "solutions"  — array of 2-4 concrete fix suggestions (no code diffs)',
    ]
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# JSON extraction from LLM response
# ---------------------------------------------------------------------------

# Matches a JSON object even if the model wrapped it in ```json ... ```
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_JSON_BARE_RE  = re.compile(r"\{.*\}", re.DOTALL)


def _extract_json(text: str) -> dict:
    """
    Extract and parse the JSON object from an LLM response.

    Tries, in order:
    1. Fenced code block  (```json { ... } ```)
    2. First bare { ... } object found
    3. Entire text as JSON

    Raises ``ValueError`` if none succeed.
    """
    # Attempt 1 — fenced block
    m = _JSON_FENCE_RE.search(text)
    if m:
        return json.loads(m.group(1))

    # Attempt 2 — bare object
    m = _JSON_BARE_RE.search(text)
    if m:
        return json.loads(m.group(0))

    # Attempt 3 — full text
    return json.loads(text)


def _validate_llm_json(data: dict) -> tuple[bool, str]:
    """
    Check the parsed JSON has the required diagnostic keys.

    Returns (is_valid, error_message).
    """
    for key in ("summary", "root_cause"):
        if key not in data:
            return False, f"Missing key: '{key}'"
        if not isinstance(data[key], str) or not data[key].strip():
            return False, f"Key '{key}' must be a non-empty string."
    if "solutions" not in data:
        return False, "Missing key: 'solutions'"
    if not isinstance(data["solutions"], list) or len(data["solutions"]) == 0:
        return False, "Key 'solutions' must be a non-empty list."
    return True, ""


# ---------------------------------------------------------------------------
# Post-mortem builder
# ---------------------------------------------------------------------------

def _build_post_mortem(result: HealingResult) -> str:
    """
    Build the markdown diagnostic report for the notification handler.
    Renders beautifully in Discord / Slack / the jobs API response.
    """
    icon = "✅" if result.status == HealingStatus.SUCCESS else "❌"

    lines = [
        f"## {icon} Error Diagnostic Report — `{result.status.value.upper()}`",
        "",
        f"**File:** `{result.payload.file_path}` (line {result.payload.line_number})",
        f"**Error type:** `{result.payload.error_type or 'unknown'}`",
        f"**Analysis duration:** {result.duration_seconds:.2f}s",
        "",
    ]

    if result.attempt_log:
        rec = result.attempt_log[0]
        # summary
        lines += [
            "### 📋 What Happened",
            f"{rec.llm_reasoning}",
            "",
        ]
        # root cause and solutions stored in old_code / new_code fields temporarily
        if rec.old_code:   # root_cause
            lines += [
                "### 🔍 Root Cause",
                f"{rec.old_code}",
                "",
            ]
        if rec.new_code:   # solutions (newline-separated)
            lines += ["### 🔧 Suggested Solutions", ""]
            for sol in rec.new_code.split("|||"):
                sol = sol.strip()
                if sol:
                    lines.append(f"- {sol}")
            lines.append("")

    if result.status == HealingStatus.FAILED:
        lines.append(
            "⚠️ Analysis could not be completed — "
            "check LLM provider availability via `GET /diagnose`."
        )

    return "\n".join(lines)


def _build_llm_unavailable_post_mortem(
    payload:     HealingPayload,
    diagnostic:  dict,
    duration_s:  float,
) -> str:
    """
    Build a human-readable post-mortem when ALL LLM providers are
    unavailable.  Explains what failed, why, and exactly how to fix it.
    """
    providers = diagnostic.get("providers", [])

    # --- Header ---
    lines = [
        "## ❌ LLM Providers Unavailable — Cannot Auto-Heal",
        "",
        "The self-healing agent received your error report but could **not** "
        "contact any AI provider to analyse and patch the problem.",
        "",
        "### 📋 Original Error from Portfolio App",
        f"- **File:** `{payload.file_path}` (line {payload.line_number})",
        f"- **Error type:** `{payload.error_type or 'unknown'}`",
        "- **Traceback (first 500 chars):**",
        f"  ```",
        f"  {payload.traceback.strip()[:500]}",
        f"  ```",
        "",
    ]

    # --- Provider status table ---
    lines += [
        "### 🔌 LLM Provider Status",
        "",
        "| Provider | Status | Reason |",
        "|----------|--------|--------|",
    ]

    _KIND_ICONS = {
        "missing_key":   "❌ MISSING KEY",
        "auth_error":    "🔑 AUTH ERROR",
        "quota_error":   "⏱️ QUOTA/RATE-LIMIT",
        "network_error": "🌐 NETWORK ERROR",
        "unknown":       "❓ UNKNOWN ERROR",
    }

    if providers:
        for p in providers:
            icon    = _KIND_ICONS.get(p.get("kind", "unknown"), "❓ UNKNOWN")
            name    = p.get("provider", "?").capitalize()
            message = p.get("message", "")[:120].replace("\n", " ")
            lines.append(f"| {name} | {icon} | {message} |")
    else:
        lines.append("| All | ❓ UNKNOWN | No provider details available |")

    lines.append("")

    # --- Fix instructions ---
    lines += [
        "### 🔧 How to Fix",
        "",
    ]

    if providers:
        for i, p in enumerate(providers, 1):
            name     = p.get("provider", "?").capitalize()
            fix_hint = p.get("fix_hint", "Check your API key configuration.")
            lines.append(f"**{i}. Fix {name}:** {fix_hint}")
            lines.append("")
    else:
        lines += [
            "1. Open your `.env` file.",
            "2. Set `GEMINI_API_KEY` — get a free key at https://aistudio.google.com/app/apikey",
            "3. Set `GROQ_API_KEY`   — get a free key at https://console.groq.com/keys",
            "4. Restart the agent:  `python main.py`",
            "",
        ]

    lines += [
        "**After fixing the keys, restart the agent** (`python main.py`) and "
        "re-trigger the error to let the agent patch it automatically.",
        "",
        "---",
        f"*Diagnostic generated in {duration_s:.2f}s. "
        f"The original portfolio error has **NOT** been patched.*",
    ]

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# The Core Agent
# ---------------------------------------------------------------------------

class HealingAgent:
    """
    Autonomous self-healing agent.

    The public surface is a single coroutine: ``heal()``.
    Internally it runs a bounded retry loop through five states:

        OBSERVE → ANALYZE → PATCH → TEST → [SUCCESS | retry | REVERT]
    """

    def __init__(self) -> None:
        self._max_retries = settings.max_patch_retries

    # ════════════════════════════════════════════════════════════════════════
    # Public entry point
    # ════════════════════════════════════════════════════════════════════════

    async def heal(self, payload: HealingPayload) -> HealingResult:
        """
        Run the full healing cycle for *payload*.
        """
        run_start = _now()

        logger.info(
            "🔍 Diagnostic cycle started — file: %s | line: %d | error: %s",
            payload.file_path,
            payload.line_number,
            payload.error_type,
        )

        # ── PRE-FLIGHT: check LLM availability before doing any I/O ────────────
        if not settings.has_gemini and not settings.has_groq:
            logger.error(
                "🚨 Pre-flight: no LLM providers configured — returning diagnostic immediately."
            )
            diag_data = {
                "diagnostic": True,
                "providers": [
                    {
                        "provider": "gemini",
                        "kind":     "missing_key",
                        "message":  "GEMINI_API_KEY is not set",
                        "fix_hint": (
                            "Add GEMINI_API_KEY to your .env file. "
                            "Get a free key at https://aistudio.google.com/app/apikey"
                        ),
                    },
                    {
                        "provider": "groq",
                        "kind":     "missing_key",
                        "message":  "GROQ_API_KEY is not set",
                        "fix_hint": (
                            "Add GROQ_API_KEY to your .env file. "
                            "Get a free key at https://console.groq.com/keys"
                        ),
                    },
                ],
            }
            duration = _now() - run_start
            pm = _build_llm_unavailable_post_mortem(payload, diag_data, round(duration, 3))
            return HealingResult(
                status           = HealingStatus.FAILED,
                payload          = payload,
                attempts         = 0,
                attempt_log      = [],
                final_patch      = None,
                final_validation = None,
                duration_seconds = round(duration, 3),
                post_mortem      = pm,
            )

        # ── STATE: OBSERVE ──────────────────────────────────────────────────────────
        ctx = self._observe(payload)

        # ── STATE: ANALYZE ─────────────────────────────────────────────────────────
        llm_response, analysis, error_msg = await self._analyze(ctx, payload)

        duration = _now() - run_start

        # ── LLM completely unavailable ────────────────────────────────────────────
        if error_msg == "__LLM_UNAVAILABLE__" and llm_response is not None:
            try:
                diag_data = _json.loads(llm_response.content)
            except Exception:
                diag_data = {}
            pm = _build_llm_unavailable_post_mortem(payload, diag_data, round(duration, 3))
            return HealingResult(
                status           = HealingStatus.FAILED,
                payload          = payload,
                attempts         = 0,
                attempt_log      = [],
                final_patch      = None,
                final_validation = None,
                duration_seconds = round(duration, 3),
                post_mortem      = pm,
            )

        # ── LLM transient error ─────────────────────────────────────────────────
        if error_msg:
            logger.error("Analysis failed: %s", error_msg)
            rec = AttemptRecord(
                attempt_number    = 1,
                llm_reasoning     = f"Analysis error: {error_msg}",
                old_code          = "",
                new_code          = "",
                patch_result      = None,
                validation_result = None,
                outcome           = "llm_error",
            )
            return HealingResult(
                status           = HealingStatus.FAILED,
                payload          = payload,
                attempts         = 1,
                attempt_log      = [rec],
                final_patch      = None,
                final_validation = None,
                duration_seconds = round(duration, 3),
            )

        # ── Analysis success ───────────────────────────────────────────────────────
        logger.info(
            "✅ Analysis complete via %s in %.0f ms",
            llm_response.provider.value,
            llm_response.latency_ms,
        )

        # Pack solutions list into a "|||" separated string for the AttemptRecord
        # (AttemptRecord reuses old_code/new_code fields as root_cause/solutions storage)
        solutions_packed = " ||| ".join(
            str(s) for s in analysis.get("solutions", [])
        )

        rec = AttemptRecord(
            attempt_number    = 1,
            llm_reasoning     = analysis.get("summary", ""),
            old_code          = analysis.get("root_cause", ""),
            new_code          = solutions_packed,
            patch_result      = None,
            validation_result = None,
            outcome           = "analysed",
        )

        return HealingResult(
            status           = HealingStatus.SUCCESS,
            payload          = payload,
            attempts         = 1,
            attempt_log      = [rec],
            final_patch      = None,
            final_validation = None,
            duration_seconds = round(duration, 3),
        )

    # ════════════════════════════════════════════════════════════════════════
    # State implementations
    # ════════════════════════════════════════════════════════════════════════

    def _observe(self, payload: HealingPayload) -> CodeContext:
        """
        STATE: OBSERVE
        Read the file and return a rich CodeContext centred on the error line.
        """
        logger.info("👁  OBSERVE — reading %s:%d", payload.file_path, payload.line_number)
        ctx = discover_code(
            file_path      = payload.file_path,
            line_number    = payload.line_number,
            context_window = payload.context_window,
        )
        logger.info(
            "Context: %d lines, scope=%s",
            len(ctx.context_lines),
            ctx.enclosing_scope,
        )
        return ctx

    async def _analyze(
        self,
        ctx:     CodeContext,
        payload: HealingPayload,
    ) -> tuple[Optional[LLMResponse], dict, str]:
        """
        STATE: ANALYZE

        Special case: when llm_response.provider is Provider.NONE the
        caller should inspect llm_response.content (JSON diagnostic) and
        short-circuit the retry loop immediately.
        """
        logger.info("🧠 ANALYZE — calling LLM (attempt %d)…", attempt)

        user_prompt = _build_user_prompt(ctx, payload.traceback, attempt, prev_records)

        llm_response = await router.complete(
            system_prompt=_SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )

        # ── Provider.NONE: both LLMs are unavailable → return diagnostic ──────
        if llm_response.provider is Provider.NONE:
            logger.error(
                "🚨 ANALYZE — all LLM providers unavailable. Returning diagnostic."
            )
            return llm_response, {}, "__LLM_UNAVAILABLE__"

        logger.info(
            "LLM answered via %s in %.0f ms",
            llm_response.provider.value,
            llm_response.latency_ms,
        )

        # Parse JSON from response
        try:
            patch_data = _extract_json(llm_response.content)
        except (json.JSONDecodeError, ValueError) as exc:
            return llm_response, {}, f"JSON parse error: {exc}\nRaw: {llm_response.content[:500]}"

        # Validate structure
        valid, err = _validate_llm_json(patch_data)
        if not valid:
            return llm_response, {}, f"JSON validation error: {err}"

        return llm_response, patch_data, ""

    def _patch(
        self,
        file_path: str,
        old_code:  str,
        new_code:  str,
    ) -> PatchResult:
        """
        STATE: PATCH
        Apply the LLM-suggested change to the source file.

        Tries STRING strategy first; if it fails (snippet not found after
        normalisation), escalates to AST strategy.
        """
        logger.info("🔧 PATCH — applying fix to %s", file_path)

        result = apply_patch(
            file_path = file_path,
            old_code  = old_code,
            new_code  = new_code,
            strategy  = PatchStrategy.STRING,
        )

        if not result.success:
            logger.warning(
                "STRING patch failed (%s) — escalating to AST strategy.",
                result.error_message,
            )
            result = apply_patch(
                file_path = file_path,
                old_code  = old_code,
                new_code  = new_code,
                strategy  = PatchStrategy.AST,
            )

        if result.success:
            logger.info(
                "Patch applied — %d lines changed via %s strategy.",
                result.lines_changed,
                result.strategy_used.value,
            )
        else:
            logger.error("Both patch strategies failed: %s", result.error_message)

        return result

    async def _test(self, payload: HealingPayload) -> ValidationResult:
        """
        STATE: TEST
        Run the pytest suite against the (now patched) project.
        """
        logger.info("🧪 TEST — running validation suite…")
        result = await run_validation(
            project_root = payload.project_root,
            test_paths   = payload.test_paths,
        )
        logger.info(
            "Test result: passed=%s | %s | %.2fs",
            result.passed,
            result.summary_line or "no summary",
            result.duration_seconds,
        )
        return result

    # ── helpers ──────────────────────────────────────────────────────────────

    @staticmethod
    def _make_result(
        status:     HealingStatus,
        payload:    HealingPayload,
        log:        list[AttemptRecord],
        patch:      Optional[PatchResult],
        val:        Optional[ValidationResult],
        start_time: float,
    ) -> HealingResult:
        duration = _now() - start_time
        return HealingResult(
            status=status,
            payload=payload,
            attempts=len(log),
            attempt_log=log,
            final_patch=patch,
            final_validation=val,
            duration_seconds=round(duration, 3),
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _now() -> float:
    """Monotonic clock value in seconds."""
    import time
    return time.monotonic()


# ---------------------------------------------------------------------------
# Module-level singleton — import this in Phase 5
# ---------------------------------------------------------------------------
agent = HealingAgent()
