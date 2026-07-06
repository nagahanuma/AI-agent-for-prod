"""
tests/test_phase3.py — Tests for the Subprocess Validation Tool
================================================================
Strategy:
  • We generate real, tiny pytest suites in tmp directories so we
    actually exercise the subprocess path — no mocking of the validator
    itself.
  • Timeout behaviour is tested by injecting a ``sleep`` test.
  • Output parsing (summary lines, syntax errors) is tested via helper
    unit tests against synthetic strings.

Run with:   pytest tests/test_phase3.py -v
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest


# ---------------------------------------------------------------------------
# Fixtures — tiny real Python projects in tmp dirs
# ---------------------------------------------------------------------------

@pytest.fixture()
def passing_project(tmp_path: Path) -> Path:
    """A minimal project where all tests pass."""
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "__init__.py").write_text("")
    (tmp_path / "tests" / "test_ok.py").write_text(
        textwrap.dedent("""\
            def test_addition():
                assert 1 + 1 == 2

            def test_string():
                assert "hello".upper() == "HELLO"
        """)
    )
    return tmp_path


@pytest.fixture()
def failing_project(tmp_path: Path) -> Path:
    """A project with one passing and one failing test."""
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "__init__.py").write_text("")
    (tmp_path / "tests" / "test_mixed.py").write_text(
        textwrap.dedent("""\
            def test_passes():
                assert True

            def test_fails():
                assert 1 == 2, "intentional failure"
        """)
    )
    return tmp_path


@pytest.fixture()
def syntax_error_project(tmp_path: Path) -> Path:
    """A project whose test file has a SyntaxError (simulates a bad patch)."""
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "__init__.py").write_text("")
    (tmp_path / "tests" / "test_broken.py").write_text(
        textwrap.dedent("""\
            def test_broken(:   # intentional SyntaxError
                pass
        """)
    )
    return tmp_path


@pytest.fixture()
def timeout_project(tmp_path: Path) -> Path:
    """A project whose test sleeps forever — used to verify timeout kill."""
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "__init__.py").write_text("")
    (tmp_path / "tests" / "test_infinite.py").write_text(
        textwrap.dedent("""\
            import time

            def test_hangs():
                time.sleep(999)
        """)
    )
    return tmp_path


# ===========================================================================
# Integration tests (real subprocess)
# ===========================================================================

@pytest.mark.asyncio
class TestRunValidation:

    async def test_passing_suite_returns_passed_true(
        self, passing_project: Path
    ) -> None:
        """All-green test suite → ValidationResult.passed is True."""
        from healing_agent.tools.validator import run_validation

        result = await run_validation(passing_project)

        assert result.passed        is True
        assert result.exit_code     == 0
        assert result.tests_passed  >= 2
        assert result.tests_failed  == 0
        assert result.timed_out     is False

    async def test_failing_suite_returns_passed_false(
        self, failing_project: Path
    ) -> None:
        """Suite with a failing test → ValidationResult.passed is False."""
        from healing_agent.tools.validator import run_validation

        result = await run_validation(failing_project)

        assert result.passed       is False
        assert result.exit_code    != 0
        assert result.tests_failed >= 1
        assert result.tests_passed >= 1

    async def test_stdout_and_stderr_captured(
        self, failing_project: Path
    ) -> None:
        """Both streams must be non-empty strings, not bytes."""
        from healing_agent.tools.validator import run_validation

        result = await run_validation(failing_project)

        assert isinstance(result.stdout, str)
        assert isinstance(result.stderr, str)
        # pytest writes test output to stdout
        assert len(result.stdout) > 0

    async def test_command_recorded(self, passing_project: Path) -> None:
        """The exact command list must be stored in result.command."""
        from healing_agent.tools.validator import run_validation

        result = await run_validation(passing_project)

        assert isinstance(result.command, list)
        assert "pytest" in " ".join(result.command)

    async def test_duration_positive(self, passing_project: Path) -> None:
        """Execution time must be a positive float."""
        from healing_agent.tools.validator import run_validation

        result = await run_validation(passing_project)

        assert result.duration_seconds > 0.0

    async def test_target_specific_test_file(
        self, failing_project: Path
    ) -> None:
        """Passing a specific test path should only run that file."""
        from healing_agent.tools.validator import run_validation

        result = await run_validation(
            failing_project,
            test_paths=["tests/test_mixed.py"],
        )
        # The mixed file has 1 passing + 1 failing
        assert result.tests_passed + result.tests_failed >= 2

    async def test_timeout_kills_process(self, timeout_project: Path) -> None:
        """A hanging test must be killed and timed_out set to True."""
        from healing_agent.tools.validator import run_validation

        result = await run_validation(timeout_project, timeout=3)

        assert result.timed_out  is True
        assert result.passed     is False
        # Timeout sentinel text injected into stderr
        assert "TIMEOUT" in result.stderr.upper()

    async def test_extra_args_passed_through(
        self, passing_project: Path
    ) -> None:
        """extra_args like '--co' (collect-only) must be forwarded."""
        from healing_agent.tools.validator import run_validation

        result = await run_validation(passing_project, extra_args=["--co", "-q"])
        # Collection-only exits 0 even without running tests
        assert result.exit_code == 0

    async def test_failure_summary_is_string(
        self, failing_project: Path
    ) -> None:
        """failure_summary property must return a non-empty string."""
        from healing_agent.tools.validator import run_validation

        result = await run_validation(failing_project)
        summary = result.failure_summary

        assert isinstance(summary, str)
        assert len(summary) > 0
        assert "FAILED" in summary.upper() or "PASSED" in summary.upper()


# ===========================================================================
# Unit tests — internal parsers (no subprocess)
# ===========================================================================

class TestParseSummary:
    """Test the internal _parse_summary function with synthetic output."""

    def _run(self, text: str):
        from healing_agent.tools.validator import _parse_summary
        return _parse_summary(text)

    def test_all_passed(self) -> None:
        text = "====== 14 passed in 1.23s ======"
        summary, passed, failed, errors, skipped = self._run(text)
        assert passed  == 14
        assert failed  == 0
        assert errors  == 0
        assert skipped == 0

    def test_mixed_results(self) -> None:
        text = "====== 3 failed, 12 passed, 1 skipped in 4.56s ======"
        _, passed, failed, errors, skipped = self._run(text)
        assert passed  == 12
        assert failed  == 3
        assert skipped == 1

    def test_errors_counted(self) -> None:
        text = "====== 2 errors in 0.12s ======"
        _, _, _, errors, _ = self._run(text)
        assert errors == 2

    def test_no_summary_returns_zeros(self) -> None:
        text = "collected 0 items\nno tests ran"
        summary, passed, failed, errors, skipped = self._run(text)
        assert summary == ""
        assert all(v == 0 for v in (passed, failed, errors, skipped))


class TestParseSyntaxErrors:
    """Test the internal _parse_syntax_errors function."""

    def _run(self, text: str):
        from healing_agent.tools.validator import _parse_syntax_errors
        return _parse_syntax_errors(text)

    def test_detects_syntax_error(self) -> None:
        stderr = (
            'ERROR collecting tests/test_broken.py\n'
            '  File "tests/test_broken.py", line 1\n'
            '    def broken(:   # intentional\n'
            '               ^\n'
            '    SyntaxError: invalid syntax\n'
        )
        results = self._run(stderr)
        assert len(results) >= 1
        file_path, lineno, msg = results[0]
        assert "test_broken" in file_path
        assert lineno == 1
        assert "SyntaxError" in msg

    def test_no_errors_returns_empty(self) -> None:
        assert self._run("all tests passed") == []
