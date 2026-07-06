"""
tests/test_phase2.py — Tests for MCP Discovery & Patch Tools
=============================================================
All tests use real in-memory or tmp-file fixtures — no mocking needed
because these tools only touch the local filesystem.

Run with:   pytest tests/test_phase2.py -v
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

SAMPLE_SOURCE = textwrap.dedent("""\
    import os

    class MyService:
        def load(self, path: str) -> str:
            with open(path) as f:
                return f.read()

        def save(self, path: str, data: str) -> None:
            with open(path, "w") as f:
                f.write(data)

    def standalone():
        x = 1 / 0   # <-- ZeroDivisionError on line 14
        return x
""")


@pytest.fixture()
def sample_file(tmp_path: Path) -> Path:
    """Write SAMPLE_SOURCE to a temp file and return its path."""
    p = tmp_path / "sample.py"
    p.write_text(SAMPLE_SOURCE, encoding="utf-8")
    return p


# ===========================================================================
# Phase 2a — Code Discovery Tool
# ===========================================================================

class TestDiscoverCode:
    def test_returns_code_context(self, sample_file: Path) -> None:
        """discover_code should return a CodeContext with correct attributes."""
        from healing_agent.tools.discovery import discover_code

        ctx = discover_code(sample_file, line_number=14)

        assert ctx.focal_line == 14
        assert "1 / 0" in ctx.focal_line_content
        assert ctx.total_lines == len(SAMPLE_SOURCE.splitlines())

    def test_enclosing_scope_detected(self, sample_file: Path) -> None:
        """The AST scope finder should detect we are inside 'standalone'."""
        from healing_agent.tools.discovery import discover_code

        ctx = discover_code(sample_file, line_number=14)
        assert ctx.enclosing_scope == "standalone"

    def test_class_method_scope(self, sample_file: Path) -> None:
        """Line 5 (inside MyService.load) should resolve to 'MyService.load'."""
        from healing_agent.tools.discovery import discover_code

        ctx = discover_code(sample_file, line_number=5)
        assert ctx.enclosing_scope == "MyService.load"

    def test_context_window_respected(self, sample_file: Path) -> None:
        """context_window=2 should return at most 5 lines."""
        from healing_agent.tools.discovery import discover_code

        ctx = discover_code(sample_file, line_number=14, context_window=2)
        assert len(ctx.context_lines) <= 5

    def test_prompt_block_contains_focal_marker(self, sample_file: Path) -> None:
        """to_prompt_block() must mark the focal line with '>>'."""
        from healing_agent.tools.discovery import discover_code

        ctx   = discover_code(sample_file, line_number=14)
        block = ctx.to_prompt_block()
        assert ">>" in block
        assert "1 / 0" in block

    def test_file_not_found_raises(self, tmp_path: Path) -> None:
        from healing_agent.tools.discovery import discover_code
        with pytest.raises(FileNotFoundError):
            discover_code(tmp_path / "nonexistent.py", line_number=1)

    def test_invalid_line_number_raises(self, sample_file: Path) -> None:
        from healing_agent.tools.discovery import discover_code
        with pytest.raises(ValueError):
            discover_code(sample_file, line_number=0)


# ===========================================================================
# Phase 2b — Contextual Patch Tool
# ===========================================================================

class TestApplyPatch:

    # ── String strategy ──────────────────────────────────────────────────────

    def test_string_patch_success(self, sample_file: Path) -> None:
        """A simple string replacement should succeed and update the file."""
        from healing_agent.tools.patcher import apply_patch, PatchStrategy

        result = apply_patch(
            file_path = sample_file,
            old_code  = "x = 1 / 0   # <-- ZeroDivisionError on line 14",
            new_code  = "x = 1       # fixed: removed division by zero",
            strategy  = PatchStrategy.STRING,
        )

        assert result.success         is True
        assert result.lines_changed   >= 1
        assert "fixed" in sample_file.read_text()

    def test_backup_created(self, sample_file: Path) -> None:
        """A successful non-dry-run patch must produce a .bak file."""
        from healing_agent.tools.patcher import apply_patch, PatchStrategy

        result = apply_patch(
            file_path = sample_file,
            old_code  = "x = 1 / 0   # <-- ZeroDivisionError on line 14",
            new_code  = "x = 0",
            strategy  = PatchStrategy.STRING,
        )

        assert result.backup_path is not None
        assert Path(result.backup_path).exists()

    def test_revert_restores_original(self, sample_file: Path) -> None:
        """result.revert() must restore the file to its pre-patch content."""
        from healing_agent.tools.patcher import apply_patch, PatchStrategy

        original = sample_file.read_text()
        result   = apply_patch(
            file_path = sample_file,
            old_code  = "x = 1 / 0   # <-- ZeroDivisionError on line 14",
            new_code  = "x = 42",
            strategy  = PatchStrategy.STRING,
        )

        assert result.success is True
        assert "x = 42" in sample_file.read_text()

        reverted = result.revert()
        assert reverted is True
        assert sample_file.read_text() == original

    def test_dry_run_does_not_modify_file(self, sample_file: Path) -> None:
        """dry_run=True must return a diff without touching the file."""
        from healing_agent.tools.patcher import apply_patch, PatchStrategy

        original = sample_file.read_text()
        result   = apply_patch(
            file_path = sample_file,
            old_code  = "x = 1 / 0   # <-- ZeroDivisionError on line 14",
            new_code  = "x = 99",
            strategy  = PatchStrategy.STRING,
            dry_run   = True,
        )

        assert result.success      is True
        assert result.dry_run      is True
        assert result.backup_path  is None
        assert sample_file.read_text() == original   # file unchanged
        assert "-" in result.diff or "+" in result.diff

    def test_snippet_not_found_returns_failure(self, sample_file: Path) -> None:
        """If old_code is not in the file, success must be False."""
        from healing_agent.tools.patcher import apply_patch, PatchStrategy

        result = apply_patch(
            file_path = sample_file,
            old_code  = "this string does not exist in the file at all",
            new_code  = "replacement",
            strategy  = PatchStrategy.STRING,
        )

        assert result.success is False
        assert result.error_message != ""

    def test_file_not_found_returns_failure(self, tmp_path: Path) -> None:
        from healing_agent.tools.patcher import apply_patch
        result = apply_patch(
            file_path = tmp_path / "ghost.py",
            old_code  = "x",
            new_code  = "y",
        )
        assert result.success is False
        assert "not found" in result.error_message.lower()

    # ── AST strategy ─────────────────────────────────────────────────────────

    def test_ast_patch_rejects_invalid_syntax(self, sample_file: Path) -> None:
        """AST strategy must reject new_code with a syntax error."""
        from healing_agent.tools.patcher import apply_patch, PatchStrategy

        result = apply_patch(
            file_path = sample_file,
            old_code  = "x = 1 / 0   # <-- ZeroDivisionError on line 14",
            new_code  = "def broken(:  # intentional syntax error",
            strategy  = PatchStrategy.AST,
        )

        assert result.success is False
        assert "syntax error" in result.error_message.lower()

    def test_ast_patch_success(self, sample_file: Path) -> None:
        """AST strategy should successfully replace a valid code block."""
        from healing_agent.tools.patcher import apply_patch, PatchStrategy

        result = apply_patch(
            file_path  = sample_file,
            old_code   = "x = 1 / 0   # <-- ZeroDivisionError on line 14",
            new_code   = "x = 1  # AST-patched",
            strategy   = PatchStrategy.AST,
            focal_line = 14,
        )

        assert result.success is True
        assert "AST-patched" in sample_file.read_text()
