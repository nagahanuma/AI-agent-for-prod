"""
tools/discovery.py — MCP Code Discovery Tool
=============================================
Implements the **Code Discovery Tool**: given a file path and a focal
line number (e.g. the line from a traceback), it returns a rich
``CodeContext`` object containing:

  • The exact line that errored
  • A configurable symmetric window of surrounding lines (default ±30)
  • The enclosing function/class name (determined via AST, not regex)
  • File-level metadata (total lines, encoding, last-modified timestamp)

The LLM router (Phase 1) feeds on ``CodeContext.to_prompt_block()`` to
get a structured, token-efficient view of the broken code without having
to read the entire file.

Usage
-----
    from healing_agent.tools.discovery import discover_code

    ctx = discover_code("app/main.py", line_number=47)
    print(ctx.to_prompt_block())   # feed directly into LLM prompt
"""

from __future__ import annotations

import ast
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# Default number of lines to include above and below the focal line.
DEFAULT_CONTEXT_WINDOW: int = 30


# ---------------------------------------------------------------------------
# Return type
# ---------------------------------------------------------------------------

@dataclass
class CodeContext:
    """
    Rich context block returned by the Code Discovery Tool.

    Attributes
    ----------
    file_path :
        Absolute, resolved path to the source file.
    focal_line :
        The 1-indexed line number that triggered the error.
    focal_line_content :
        Verbatim content of the focal line.
    context_lines :
        List of (line_number, content) tuples for the surrounding window.
        Includes the focal line itself.
    enclosing_scope :
        Name of the nearest enclosing function or class (AST-derived).
        ``None`` if the line is at module scope.
    total_lines :
        Total number of lines in the file.
    last_modified :
        File's last-modified time in UTC.
    encoding :
        Detected encoding (defaults to 'utf-8').
    """

    file_path:          str
    focal_line:         int
    focal_line_content: str
    context_lines:      list[tuple[int, str]]
    enclosing_scope:    Optional[str]
    total_lines:        int
    last_modified:      datetime
    encoding:           str = "utf-8"

    # ── Derived / computed ──────────────────────────────────────────────────

    def to_prompt_block(self) -> str:
        """
        Render the context as a structured markdown code-fence block
        suitable for direct insertion into an LLM system or user prompt.

        Example output
        --------------
        ```
        FILE: app/main.py  |  SCOPE: validate_token  |  TOTAL LINES: 312
        FOCAL LINE: 47  (last modified: 2026-07-02 11:30 UTC)

           44 |     token = request.headers.get("Authorization")
           45 |     if not token:
           46 |         raise HTTPException(status_code=401)
        >> 47 |     decoded = jwt.decode(token, SECRET)   # <-- ERROR HERE
           48 |     return decoded
           49 |
        ```
        """
        header = (
            f"FILE: {self.file_path}  |  "
            f"SCOPE: {self.enclosing_scope or '<module>'}  |  "
            f"TOTAL LINES: {self.total_lines}\n"
            f"FOCAL LINE: {self.focal_line}  "
            f"(last modified: {self.last_modified.strftime('%Y-%m-%d %H:%M UTC')})\n"
        )

        lines_block = []
        for lineno, content in self.context_lines:
            prefix = ">>" if lineno == self.focal_line else "  "
            lines_block.append(f"{prefix} {lineno:4d} | {content}")

        return header + "\n".join(lines_block)


# ---------------------------------------------------------------------------
# AST helper: find the enclosing scope name for a given line number
# ---------------------------------------------------------------------------

def _find_enclosing_scope(source: str, focal_line: int) -> Optional[str]:
    """
    Walk the AST of *source* to find the innermost FunctionDef or ClassDef
    that contains *focal_line*.

    Returns the qualified name (e.g. ``"MyClass.validate_token"``) or
    ``None`` if the line is at module scope or the file cannot be parsed.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        # File has a syntax error (which is often the exact bug we're healing).
        # In this case we gracefully return None rather than crashing.
        logger.debug("AST parse failed — returning None for enclosing scope.")
        return None

    # Collect all function/class nodes, annotated with their qualified names.
    scope_stack: list[tuple[ast.AST, str]] = []

    class _ScopeVisitor(ast.NodeVisitor):
        def _visit_scope(self, node: ast.AST, name: str) -> None:
            scope_stack.append((node, name))
            self.generic_visit(node)
            scope_stack.pop()

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:         # noqa: N802
            self._visit_scope(node, node.name)

        visit_AsyncFunctionDef = visit_FunctionDef                           # type: ignore[assignment]

        def visit_ClassDef(self, node: ast.ClassDef) -> None:               # noqa: N802
            self._visit_scope(node, node.name)

    # We need a different approach: collect all scopes with line ranges.
    scopes: list[tuple[int, int, str]] = []  # (start_line, end_line, name)

    class _RangeCollector(ast.NodeVisitor):
        """Collect (start, end, qualified_name) for every scope node."""

        def __init__(self) -> None:
            self._name_stack: list[str] = []

        def _enter(self, node: ast.AST, name: str) -> None:
            self._name_stack.append(name)
            qualified = ".".join(self._name_stack)
            end_line = getattr(node, "end_lineno", node.lineno)  # type: ignore[attr-defined]
            scopes.append((node.lineno, end_line, qualified))    # type: ignore[attr-defined]
            self.generic_visit(node)
            self._name_stack.pop()

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:         # noqa: N802
            self._enter(node, node.name)

        visit_AsyncFunctionDef = visit_FunctionDef                           # type: ignore[assignment]

        def visit_ClassDef(self, node: ast.ClassDef) -> None:               # noqa: N802
            self._enter(node, node.name)

    _RangeCollector().visit(tree)

    # Find the *innermost* scope whose range contains focal_line.
    best: Optional[str] = None
    best_width: int      = 10_000_000

    for start, end, name in scopes:
        if start <= focal_line <= end:
            width = end - start
            if width < best_width:
                best_width = width
                best = name

    return best


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def discover_code(
    file_path:      str | Path,
    line_number:    int,
    context_window: int = DEFAULT_CONTEXT_WINDOW,
) -> CodeContext:
    """
    Read *file_path* and return a ``CodeContext`` centred on *line_number*.

    Parameters
    ----------
    file_path :
        Path to the Python source file to inspect.  Can be relative to CWD
        or absolute.
    line_number :
        1-indexed line number (as reported in a Python traceback).
    context_window :
        Number of lines to include *above and below* the focal line.
        Total context = 2 × context_window + 1 lines.

    Returns
    -------
    CodeContext

    Raises
    ------
    FileNotFoundError
        If *file_path* does not exist.
    ValueError
        If *line_number* is less than 1.
    """
    path = Path(file_path).resolve()

    if not path.exists():
        raise FileNotFoundError(
            f"Code Discovery Tool: file not found → '{path}'"
        )

    if line_number < 1:
        raise ValueError(
            f"Code Discovery Tool: line_number must be ≥ 1, got {line_number}"
        )

    logger.info(
        "🔍 Discovering code context: %s (line %d, window ±%d)",
        path,
        line_number,
        context_window,
    )

    # ── Read file ────────────────────────────────────────────────────────────
    source = path.read_text(encoding="utf-8", errors="replace")
    all_lines: list[str] = source.splitlines()
    total_lines = len(all_lines)

    # Clamp line_number to valid range
    focal = max(1, min(line_number, total_lines))

    # ── Build context window (1-indexed) ─────────────────────────────────────
    start = max(1,            focal - context_window)
    end   = min(total_lines,  focal + context_window)

    context_lines: list[tuple[int, str]] = [
        (lineno, all_lines[lineno - 1])           # lineno is 1-indexed
        for lineno in range(start, end + 1)
    ]

    focal_line_content = all_lines[focal - 1]

    # ── AST scope detection ──────────────────────────────────────────────────
    enclosing_scope = _find_enclosing_scope(source, focal)

    # ── File metadata ─────────────────────────────────────────────────────────
    mtime = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)

    ctx = CodeContext(
        file_path=str(path),
        focal_line=focal,
        focal_line_content=focal_line_content,
        context_lines=context_lines,
        enclosing_scope=enclosing_scope,
        total_lines=total_lines,
        last_modified=mtime,
        encoding="utf-8",
    )

    logger.debug(
        "Context built: %d lines returned, scope='%s'",
        len(context_lines),
        enclosing_scope,
    )
    return ctx
