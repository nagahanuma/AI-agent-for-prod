"""
tools/patcher.py — MCP Contextual Patch Tool
=============================================
Implements the **Contextual Patch Tool**: applies targeted, reversible
changes to a source file using one of two strategies:

Strategy 1 — String Replacement (fast, default)
    Finds an *exact* string (old_code) and replaces it with new_code.
    Precise enough for single-expression or single-statement fixes.

Strategy 2 — AST-Based Node Replacement (safe, surgical)
    Locates the AST node that contains the focal line, re-serialises it
    with the patch applied, and writes only the changed region back.
    Used when the LLM produces a full function/class body replacement.

Safety features
---------------
* Automatic backup before every write (.bak extension with timestamp).
* Dry-run mode that returns a diff without modifying any file.
* Atomic write: the file is written to a temp path then renamed, so a
  crash mid-write never leaves a half-written file.
* ``revert()`` method on ``PatchResult`` restores the backup in one call.

Usage
-----
    from healing_agent.tools.patcher import apply_patch, PatchStrategy

    result = apply_patch(
        file_path   = "app/main.py",
        old_code    = 'decoded = jwt.decode(token, SECRET)',
        new_code    = 'decoded = jwt.decode(token, SECRET, algorithms=["HS256"])',
        strategy    = PatchStrategy.STRING,
        dry_run     = False,
    )

    if result.success:
        print(result.diff)           # unified diff of the change
    else:
        print(result.error_message)  # what went wrong

    # If tests fail later:
    result.revert()
"""

from __future__ import annotations

import ast
import difflib
import logging
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum, auto
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------

class PatchStrategy(str, Enum):
    """Selects how the patch is applied to the source file."""
    STRING = "string"   # Exact string find-and-replace (fast)
    AST    = "ast"      # AST-node replacement (safe for full function rewrites)


@dataclass
class PatchResult:
    """
    Outcome object returned by ``apply_patch()``.

    Attributes
    ----------
    success :
        True if the patch was written to disk (or validated in dry_run mode).
    file_path :
        Absolute path of the patched file.
    backup_path :
        Absolute path of the pre-patch backup.  ``None`` in dry-run mode.
    diff :
        Unified-diff string showing exactly what changed.
    strategy_used :
        Which ``PatchStrategy`` was actually applied.
    dry_run :
        True if no disk writes were performed.
    error_message :
        Human-readable reason for failure.  Empty string on success.
    lines_changed :
        Number of lines that were added or removed.
    """
    success:        bool
    file_path:      str
    backup_path:    Optional[str]
    diff:           str
    strategy_used:  PatchStrategy
    dry_run:        bool
    error_message:  str       = ""
    lines_changed:  int       = 0

    def revert(self) -> bool:
        """
        Restore the file to its pre-patch state using the stored backup.

        Returns
        -------
        bool
            True if the revert succeeded, False otherwise.
        """
        if not self.backup_path:
            logger.warning("revert() called but no backup_path is recorded.")
            return False

        backup = Path(self.backup_path)
        target = Path(self.file_path)

        if not backup.exists():
            logger.error("Backup file missing: %s", backup)
            return False

        try:
            _atomic_write(target, backup.read_text(encoding="utf-8"))
            logger.info("↩️  Reverted %s from backup %s", target, backup)
            return True
        except Exception as exc:
            logger.error("Revert failed: %s", exc)
            return False


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _atomic_write(path: Path, content: str) -> None:
    """
    Write *content* to *path* atomically.

    Writes to a sibling temporary file first, then renames it into place.
    On all POSIX systems and on Windows (Python ≥ 3.3) this is atomic
    within the same filesystem.
    """
    tmp_fd, tmp_path = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.stem}_",
        suffix=".tmp",
    )
    try:
        with os.fdopen(tmp_fd, "w", encoding="utf-8") as fh:
            fh.write(content)
        os.replace(tmp_path, path)          # atomic on all supported platforms
    except Exception:
        # Clean up the tmp file if rename failed
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def _make_backup(path: Path) -> Path:
    """
    Copy *path* to a timestamped .bak file in the same directory.

    Returns the backup path.
    """
    ts      = datetime.now(tz=timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup  = path.with_suffix(f".{ts}.bak")
    shutil.copy2(path, backup)
    logger.debug("📦 Backup created: %s", backup)
    return backup


def _unified_diff(old: str, new: str, file_path: str) -> tuple[str, int]:
    """
    Produce a unified diff between *old* and *new* source strings.

    Returns
    -------
    (diff_text, lines_changed)
        ``lines_changed`` counts added + removed lines.
    """
    old_lines  = old.splitlines(keepends=True)
    new_lines  = new.splitlines(keepends=True)
    diff_lines = list(
        difflib.unified_diff(
            old_lines,
            new_lines,
            fromfile=f"a/{file_path}",
            tofile=f"b/{file_path}",
            lineterm="",
        )
    )
    changed = sum(
        1 for ln in diff_lines
        if ln.startswith("+") and not ln.startswith("+++")
        or ln.startswith("-") and not ln.startswith("---")
    )
    return "\n".join(diff_lines), changed


# ---------------------------------------------------------------------------
# Strategy implementations
# ---------------------------------------------------------------------------

def _apply_string_patch(
    source:   str,
    old_code: str,
    new_code: str,
) -> tuple[bool, str, str]:
    """
    Replace the *first* occurrence of *old_code* in *source* with *new_code*.

    Returns
    -------
    (success, new_source, error_message)
    """
    if old_code not in source:
        # Attempt a stripped / normalised comparison as a fallback
        # (handles minor whitespace drift from the LLM output)
        stripped_source   = "\n".join(ln.rstrip() for ln in source.splitlines())
        stripped_old_code = "\n".join(ln.rstrip() for ln in old_code.splitlines())

        if stripped_old_code not in stripped_source:
            return (
                False,
                source,
                f"String patch failed: target snippet not found in source.\n"
                f"Searched for:\n{old_code!r}",
            )

        # Use stripped versions for replacement
        new_source = stripped_source.replace(stripped_old_code, new_code, 1)
        return True, new_source, ""

    new_source = source.replace(old_code, new_code, 1)
    return True, new_source, ""


def _apply_ast_patch(
    source:      str,
    old_code:    str,
    new_code:    str,
    focal_line:  Optional[int] = None,
) -> tuple[bool, str, str]:
    """
    AST-based patch: locate the smallest AST node whose source span
    contains *focal_line* (or whose source matches *old_code*), then
    replace its text block with *new_code*.

    The approach is deliberately conservative:
      1. Verify *new_code* is syntactically valid before touching the file.
      2. Locate the target node by line range.
      3. Splice the new text in at the correct indentation level.

    Returns
    -------
    (success, new_source, error_message)
    """
    # ── Step 1: validate new_code syntax ────────────────────────────────────
    try:
        ast.parse(new_code)
    except SyntaxError as exc:
        return (
            False,
            source,
            f"AST patch rejected: new_code has a syntax error → {exc}",
        )

    # ── Step 2: try to locate the node that spans old_code ──────────────────
    # We find the line range of old_code in the original source, then
    # ask the AST for the smallest node covering that range.
    try:
        tree = ast.parse(source)
    except SyntaxError:
        # Source already broken — fall back to string strategy
        logger.debug("AST parse of original source failed; falling back to string patch.")
        return _apply_string_patch(source, old_code, new_code)

    # Locate old_code as a substring to get its line range
    if old_code not in source:
        return (
            False,
            source,
            "AST patch failed: old_code snippet not found verbatim in source.",
        )

    prefix      = source[: source.index(old_code)]
    start_line  = prefix.count("\n") + 1
    end_line    = start_line + old_code.count("\n")

    # ── Step 3: find the enclosing top-level or nested node ─────────────────
    # We look for the smallest function/class/statement that fully contains
    # the old_code span, then replace its entire text block.
    target_node: Optional[ast.AST] = None
    best_width  = 10_000_000

    for node in ast.walk(tree):
        node_start = getattr(node, "lineno",     None)
        node_end   = getattr(node, "end_lineno", None)
        if node_start is None or node_end is None:
            continue
        if node_start <= start_line and node_end >= end_line:
            width = node_end - node_start
            if width < best_width:
                best_width  = width
                target_node = node

    if target_node is None:
        logger.debug("No enclosing AST node found; falling back to string patch.")
        return _apply_string_patch(source, old_code, new_code)

    # ── Step 4: splice the replacement text ──────────────────────────────────
    lines         = source.splitlines(keepends=True)
    node_start_ln = target_node.lineno       # type: ignore[attr-defined]
    node_end_ln   = target_node.end_lineno   # type: ignore[attr-defined]

    # Detect the indentation of the first line of the target node
    first_line  = lines[node_start_ln - 1]
    indent      = first_line[: len(first_line) - len(first_line.lstrip())]

    # Re-indent new_code to match the target indentation
    new_code_lines = new_code.splitlines()
    indented_new   = "\n".join(
        (indent + ln) if ln.strip() else ln
        for ln in new_code_lines
    )
    if not indented_new.endswith("\n"):
        indented_new += "\n"

    before  = lines[: node_start_ln - 1]
    after   = lines[node_end_ln:]           # everything after the node
    new_source = "".join(before) + indented_new + "".join(after)

    return True, new_source, ""


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def apply_patch(
    file_path:   str | Path,
    old_code:    str,
    new_code:    str,
    *,
    strategy:    PatchStrategy = PatchStrategy.STRING,
    focal_line:  Optional[int] = None,
    dry_run:     bool          = False,
) -> PatchResult:
    """
    Apply a targeted patch to *file_path*.

    Parameters
    ----------
    file_path :
        Path to the Python source file to modify.
    old_code :
        The exact code snippet to replace.  Must be present in the file.
    new_code :
        The replacement code snippet.
    strategy :
        ``PatchStrategy.STRING`` (default) — exact string replacement.
        ``PatchStrategy.AST``              — node-aware replacement.
    focal_line :
        Optional hint (1-indexed line number) to guide AST node selection.
        Only meaningful when ``strategy=PatchStrategy.AST``.
    dry_run :
        If True, compute and return the diff without writing any files.

    Returns
    -------
    PatchResult
        Always returned; check ``.success`` before acting on the result.
    """
    path = Path(file_path).resolve()

    if not path.exists():
        return PatchResult(
            success=False,
            file_path=str(path),
            backup_path=None,
            diff="",
            strategy_used=strategy,
            dry_run=dry_run,
            error_message=f"File not found: '{path}'",
        )

    logger.info(
        "🔧 Applying %s patch to %s (dry_run=%s)",
        strategy.value,
        path,
        dry_run,
    )

    original_source = path.read_text(encoding="utf-8")

    # ── Dispatch to chosen strategy ──────────────────────────────────────────
    if strategy == PatchStrategy.STRING:
        success, new_source, err = _apply_string_patch(
            original_source, old_code, new_code
        )
    else:  # AST
        success, new_source, err = _apply_ast_patch(
            original_source, old_code, new_code, focal_line=focal_line
        )

    if not success:
        logger.warning("Patch strategy '%s' failed: %s", strategy.value, err)
        return PatchResult(
            success=False,
            file_path=str(path),
            backup_path=None,
            diff="",
            strategy_used=strategy,
            dry_run=dry_run,
            error_message=err,
        )

    # ── Build diff ───────────────────────────────────────────────────────────
    diff_text, lines_changed = _unified_diff(original_source, new_source, str(path))

    if dry_run:
        logger.info("Dry-run complete — %d lines changed (nothing written).", lines_changed)
        return PatchResult(
            success=True,
            file_path=str(path),
            backup_path=None,
            diff=diff_text,
            strategy_used=strategy,
            dry_run=True,
            lines_changed=lines_changed,
        )

    # ── Create backup then write atomically ──────────────────────────────────
    backup_path = _make_backup(path)

    try:
        _atomic_write(path, new_source)
    except Exception as exc:
        logger.error("Atomic write failed: %s — backup preserved at %s", exc, backup_path)
        return PatchResult(
            success=False,
            file_path=str(path),
            backup_path=str(backup_path),
            diff=diff_text,
            strategy_used=strategy,
            dry_run=False,
            error_message=f"Write failed: {exc}",
            lines_changed=lines_changed,
        )

    logger.info(
        "✅ Patch applied — %d lines changed  |  backup: %s",
        lines_changed,
        backup_path,
    )
    return PatchResult(
        success=True,
        file_path=str(path),
        backup_path=str(backup_path),
        diff=diff_text,
        strategy_used=strategy,
        dry_run=False,
        lines_changed=lines_changed,
    )
