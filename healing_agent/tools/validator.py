"""
tools/validator.py — MCP Subprocess Validation Tool
=====================================================
Runs a ``pytest`` suite in a **fully isolated subprocess** and streams
both stdout and stderr back to the caller as structured data.

Why a subprocess?
-----------------
Running pytest inside the same process (via ``pytest.main()``) pollutes
the current interpreter's import cache.  If we've just patched a file on
disk, a fresh subprocess re-imports everything from scratch — so we
actually test the patched code, not a cached pre-patch version.

Architecture
------------
* The subprocess is launched with ``asyncio.create_subprocess_exec`` so
  the agent's event loop is never blocked while tests run.
* A configurable ``timeout`` kills the subprocess if it hangs (default
  120 s) — guarding against infinite loops introduced by a bad patch.
* ``communicate()`` collects full stdout + stderr into memory after the
  process exits (or is killed), so nothing is lost.
* ``ValidationResult`` parses the pytest summary line automatically,
  giving the Phase-4 state machine a structured pass/fail signal without
  string-grepping.

Usage
-----
    from healing_agent.tools.validator import run_validation

    result = await run_validation(
        project_root = Path("e:/2026/Projects_Home/portfolio"),
        test_paths   = ["tests/test_auth.py"],   # [] → whole suite
    )

    if result.passed:
        print("✅ All tests green!")
    else:
        print(result.summary_line)   # e.g. "3 failed, 12 passed"
        print(result.stderr[-2000:]) # tail of error output
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Sequence

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

DEFAULT_TIMEOUT_SECONDS: int = 120   # kill runaway processes after 2 min
DEFAULT_MAX_OUTPUT_BYTES: int = 1_000_000  # 1 MB — prevents OOM on huge suites


# ---------------------------------------------------------------------------
# Return type
# ---------------------------------------------------------------------------

@dataclass
class ValidationResult:
    """
    Structured result returned by ``run_validation()``.

    Attributes
    ----------
    passed :
        True iff pytest exited with code 0 (all tests collected and passed).
    exit_code :
        Raw process exit code.
        0 = all passed | 1 = tests failed | 2 = interrupted | 3 = internal
        error | 4 = usage error | 5 = no tests collected.
    stdout :
        Complete captured standard output from the pytest run.
    stderr :
        Complete captured standard error (includes import tracebacks).
    duration_seconds :
        Wall-clock time the subprocess ran for, in seconds.
    timed_out :
        True if the process was killed because it exceeded ``timeout``.
    summary_line :
        The final pytest summary line, e.g. "3 failed, 14 passed in 1.23s".
        Empty string if pytest did not emit one (e.g. collection error).
    tests_passed :
        Number of passing tests (parsed from summary line).
    tests_failed :
        Number of failing tests (parsed from summary line).
    tests_errors :
        Number of error'd tests (parsed from summary line).
    tests_skipped :
        Number of skipped tests (parsed from summary line).
    command :
        The exact command list that was executed (for audit logs).
    ran_at :
        UTC timestamp of when the subprocess was launched.
    syntax_errors :
        List of ``(file, line, message)`` tuples for SyntaxErrors found
        in stderr — makes it easy for Phase 4 to detect bad patches.
    """

    passed:           bool
    exit_code:        int
    stdout:           str
    stderr:           str
    duration_seconds: float
    timed_out:        bool
    summary_line:     str
    tests_passed:     int
    tests_failed:     int
    tests_errors:     int
    tests_skipped:    int
    command:          list[str]
    ran_at:           datetime
    syntax_errors:    list[tuple[str, int, str]] = field(default_factory=list)

    # ── Convenience properties ────────────────────────────────────────────────

    @property
    def any_tests_ran(self) -> bool:
        """True if at least one test was collected and executed."""
        return (self.tests_passed + self.tests_failed + self.tests_errors) > 0

    @property
    def failure_summary(self) -> str:
        """
        One-paragraph human-readable summary suitable for an LLM prompt or
        Discord notification.  Includes the summary line and the last
        2 000 characters of combined output (where most errors live).
        """
        tail = (self.stdout + "\n" + self.stderr)[-2_000:]
        status = "✅ PASSED" if self.passed else "❌ FAILED"
        timeout_note = "  ⏱ (TIMED OUT)" if self.timed_out else ""
        return (
            f"{status}{timeout_note}\n"
            f"Summary : {self.summary_line or 'N/A'}\n"
            f"Duration: {self.duration_seconds:.2f}s\n"
            f"Exit code: {self.exit_code}\n\n"
            f"--- Output tail ---\n{tail}"
        )


# ---------------------------------------------------------------------------
# Internal parsers
# ---------------------------------------------------------------------------

# Matches pytest's final summary line, e.g.:
#   "3 failed, 14 passed, 2 skipped in 1.23s"
#   "14 passed in 0.45s"
#   "1 error in 0.12s"
_SUMMARY_RE = re.compile(
    r"=+\s*((?:\d+\s+\w+,?\s*)+)in\s+[\d.]+s",
    re.IGNORECASE,
)

# Individual count patterns within the summary string
_COUNT_RE = re.compile(r"(\d+)\s+(passed|failed|error|errors|skipped|warning)", re.I)

# SyntaxError pattern in pytest/Python output:
#   File "app/main.py", line 47
#     def broken(:
_SYNTAX_ERROR_RE = re.compile(
    r'File "([^"]+)",\s+line\s+(\d+)\n.*?\n\s+(SyntaxError[^\n]*)',
    re.MULTILINE,
)


def _parse_summary(output: str) -> tuple[str, int, int, int, int]:
    """
    Extract counts from pytest's last summary line.

    Returns
    -------
    (summary_line, passed, failed, errors, skipped)
    """
    # Find the *last* summary match (pytest can print intermediate ones)
    matches = list(_SUMMARY_RE.finditer(output))
    if not matches:
        return "", 0, 0, 0, 0

    match       = matches[-1]
    summary_str = match.group(1).strip()

    counts: dict[str, int] = {"passed": 0, "failed": 0, "error": 0, "skipped": 0}
    for m in _COUNT_RE.finditer(summary_str):
        n, label = int(m.group(1)), m.group(2).lower()
        if label in ("error", "errors"):
            counts["error"] += n
        elif label in counts:
            counts[label] += n

    return (
        summary_str,
        counts["passed"],
        counts["failed"],
        counts["error"],
        counts["skipped"],
    )


def _parse_syntax_errors(stderr: str) -> list[tuple[str, int, str]]:
    """
    Extract ``(file_path, line_number, message)`` tuples from stderr.

    These are inserted into ``ValidationResult.syntax_errors`` so the
    Phase-4 loop can detect bad patches without string-grepping.
    """
    results: list[tuple[str, int, str]] = []
    for m in _SYNTAX_ERROR_RE.finditer(stderr):
        file_path = m.group(1)
        lineno    = int(m.group(2))
        message   = m.group(3).strip()
        results.append((file_path, lineno, message))
    return results


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

async def run_validation(
    project_root: str | Path,
    test_paths:   Sequence[str | Path] = (),
    *,
    timeout:          int  = DEFAULT_TIMEOUT_SECONDS,
    max_output_bytes: int  = DEFAULT_MAX_OUTPUT_BYTES,
    extra_args:       Sequence[str] = (),
    python_executable: Optional[str] = None,
) -> ValidationResult:
    """
    Run pytest in a subprocess and return a structured ``ValidationResult``.

    Parameters
    ----------
    project_root :
        Directory to run pytest from.  Should be the root of the portfolio
        project being monitored (so pytest finds its ``conftest.py``).
    test_paths :
        Specific test files or directories to target.
        Pass an empty sequence (default) to run the full suite.
    timeout :
        Seconds to wait before force-killing the subprocess.
    max_output_bytes :
        Maximum bytes read from stdout/stderr combined to prevent OOM.
    extra_args :
        Additional pytest flags, e.g. ``["-x", "--tb=short"]``.
    python_executable :
        Path to the Python interpreter to use.  Defaults to the current
        interpreter (``sys.executable``), which is always the safest
        choice when running inside a virtual environment.

    Returns
    -------
    ValidationResult
        Always returned — even on timeout or collection errors.
    """
    root      = Path(project_root).resolve()
    python    = python_executable or sys.executable
    ran_at    = datetime.now(tz=timezone.utc)
    timed_out = False

    # ── Build command ─────────────────────────────────────────────────────────
    # We call ``python -m pytest`` instead of the bare ``pytest`` binary so
    # that we always use the interpreter that matches our virtual environment.
    cmd: list[str] = [
        python,
        "-m", "pytest",
        "--tb=short",           # concise tracebacks in CI output
        "--no-header",          # omit pytest header banner
        "-q",                   # quiet: one dot per test
        *extra_args,
        *[str(p) for p in test_paths],
    ]

    logger.info(
        "🧪 Launching validation subprocess:\n  CWD : %s\n  CMD : %s",
        root,
        " ".join(cmd),
    )

    # ── Environment ──────────────────────────────────────────────────────────
    # Inherit the full environment so the subprocess picks up PYTHONPATH,
    # virtual-env paths, and any env vars the portfolio app needs.
    env = os.environ.copy()

    # ── Launch subprocess ─────────────────────────────────────────────────────
    t_start = asyncio.get_event_loop().time()

    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=str(root),
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except FileNotFoundError as exc:
        # Python executable not found — surface a useful error
        err_msg = f"Python executable not found: {python}\n{exc}"
        logger.error(err_msg)
        return ValidationResult(
            passed=False,
            exit_code=127,
            stdout="",
            stderr=err_msg,
            duration_seconds=0.0,
            timed_out=False,
            summary_line="",
            tests_passed=0,
            tests_failed=0,
            tests_errors=1,
            tests_skipped=0,
            command=cmd,
            ran_at=ran_at,
        )

    # ── Collect output with timeout ───────────────────────────────────────────
    try:
        raw_stdout, raw_stderr = await asyncio.wait_for(
            proc.communicate(),
            timeout=float(timeout),
        )
    except asyncio.TimeoutError:
        timed_out = True
        logger.warning(
            "⏱ Validation subprocess timed out after %d s — killing PID %d.",
            timeout,
            proc.pid,
        )
        try:
            proc.kill()
            await proc.communicate()   # drain pipes after kill
        except ProcessLookupError:
            pass   # process already exited before kill reached it
        raw_stdout = b""
        raw_stderr = f"VALIDATION TIMEOUT: pytest was killed after {timeout}s\n".encode()

    # ── Decode output (truncate if huge) ─────────────────────────────────────
    def _safe_decode(raw: bytes) -> str:
        decoded = raw.decode("utf-8", errors="replace")
        if len(decoded) > max_output_bytes:
            decoded = decoded[-max_output_bytes:]   # keep the *tail* — most useful
        return decoded

    stdout_str = _safe_decode(raw_stdout)
    stderr_str = _safe_decode(raw_stderr)

    duration = asyncio.get_event_loop().time() - t_start
    exit_code = proc.returncode if proc.returncode is not None else -1

    # ── Parse summary ─────────────────────────────────────────────────────────
    # Combine streams for summary search (pytest can write to either)
    combined          = stdout_str + "\n" + stderr_str
    summary, n_pass, n_fail, n_err, n_skip = _parse_summary(combined)
    syntax_errors     = _parse_syntax_errors(stderr_str)

    passed = (exit_code == 0) and not timed_out

    logger.info(
        "🧪 Validation complete — exit=%d | passed=%d | failed=%d | "
        "errors=%d | skipped=%d | duration=%.2fs | timed_out=%s",
        exit_code, n_pass, n_fail, n_err, n_skip, duration, timed_out,
    )

    return ValidationResult(
        passed=passed,
        exit_code=exit_code,
        stdout=stdout_str,
        stderr=stderr_str,
        duration_seconds=round(duration, 3),
        timed_out=timed_out,
        summary_line=summary,
        tests_passed=n_pass,
        tests_failed=n_fail,
        tests_errors=n_err,
        tests_skipped=n_skip,
        command=cmd,
        ran_at=ran_at,
        syntax_errors=syntax_errors,
    )


# ---------------------------------------------------------------------------
# Convenience: quick synchronous wrapper for REPL / script usage
# ---------------------------------------------------------------------------

def run_validation_sync(
    project_root: str | Path,
    test_paths:   Sequence[str | Path] = (),
    **kwargs,
) -> ValidationResult:
    """
    Blocking wrapper around ``run_validation`` for use outside async contexts.

    This creates a fresh event loop, runs the coroutine to completion, and
    returns the result.  **Do not call this from inside an async function**
    — use ``await run_validation(...)`` directly instead.
    """
    return asyncio.run(
        run_validation(project_root, test_paths, **kwargs)
    )
