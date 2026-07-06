"""
tools/__init__.py — MCP Tool Package
=====================================
Exposes all MCP tools as a clean public API:

    from healing_agent.tools import discover_code, apply_patch, run_validation
"""

from healing_agent.tools.discovery  import discover_code,     CodeContext
from healing_agent.tools.patcher    import apply_patch,        PatchResult
from healing_agent.tools.validator  import run_validation,     ValidationResult
from healing_agent.tools.validator  import run_validation_sync

__all__ = [
    "discover_code",       "CodeContext",
    "apply_patch",         "PatchResult",
    "run_validation",      "ValidationResult",
    "run_validation_sync",
]
