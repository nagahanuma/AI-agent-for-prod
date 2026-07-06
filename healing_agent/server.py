"""
server.py — FastAPI Application (Port 8001)
============================================
This is the public HTTP surface of the Antigravity Self-Healing Agent.

Endpoints
---------
  POST /trigger-heal      Receive an error payload, launch a background
                          healing job, return 202 Accepted + job_id.
  GET  /jobs/{job_id}     Poll the status of a running or completed job.
  GET  /health            Liveness probe — returns 200 OK immediately.
  GET  /jobs              List all jobs (capped at last 100 for memory safety).

Background job model
---------------------
Each call to /trigger-heal spawns an asyncio Task (not a thread) that
runs ``HealingAgent.heal()`` to completion.  Results are stored in an
in-memory dict keyed by a UUID job_id.

Why asyncio Task and not FastAPI BackgroundTasks?
  • ``BackgroundTasks`` are fire-and-forget with no way to query status.
  • ``asyncio.create_task`` lets us store the Task object, check
    ``task.done()``, and surface status via GET /jobs/{job_id}.

Security note
-------------
This agent is designed for LOCAL use only.  The /trigger-heal endpoint
is protected by an optional ``X-Agent-Token`` header check.  Set
``AGENT_SECRET_TOKEN`` in your .env to enable it.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Optional

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
import httpx as _httpx

from healing_agent.agent    import HealingAgent, HealingPayload, HealingResult, HealingStatus
from healing_agent.config   import settings
from healing_agent.notifier import send_notification

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pydantic request / response models
# ---------------------------------------------------------------------------

class TriggerHealRequest(BaseModel):
    """
    Body of the POST /trigger-heal request.

    Sent by the portfolio app (or any monitoring tool) when it detects
    an unhandled exception or failed health-check.
    """
    file_path:      str  = Field(..., description="Absolute path to the buggy source file.")
    line_number:    int  = Field(..., ge=1, description="1-indexed line number from the traceback.")
    traceback:      str  = Field(..., description="Full Python traceback string.")
    project_root:   str  = Field(..., description="Project root directory (pytest is run here).")
    test_paths:     list[str] = Field(
        default_factory=list,
        description="Specific test files to run. Empty = full suite.",
    )
    context_window: int  = Field(default=30, ge=5, le=100, description="Lines of context around error.")
    error_type:     str  = Field(default="", description="Short error label, e.g. 'ZeroDivisionError'.")
    webhook_url:    str  = Field(
        default="",
        description="Override the global notification webhook for this job.",
    )

    model_config = {"json_schema_extra": {
        "example": {
            "file_path":    "e:/portfolio/app/auth.py",
            "line_number":  47,
            "traceback":    "ZeroDivisionError: division by zero\n  File ...",
            "project_root": "e:/portfolio",
            "test_paths":   ["tests/test_auth.py"],
        }
    }}


class JobStatus(str, Enum):
    QUEUED    = "queued"
    RUNNING   = "running"
    SUCCESS   = "success"
    FAILED    = "failed"
    REVERTED  = "reverted"
    ERROR     = "error"     # internal agent crash (rare)


class JobRecord:
    """In-memory record for a healing job."""

    def __init__(self, job_id: str, payload: HealingPayload, webhook_url: str) -> None:
        self.job_id      = job_id
        self.payload     = payload
        self.webhook_url = webhook_url
        self.status      = JobStatus.QUEUED
        self.created_at  = datetime.now(tz=timezone.utc)
        self.finished_at: Optional[datetime] = None
        self.result:      Optional[HealingResult] = None
        self.error:       str = ""

    def to_dict(self) -> dict:
        d: dict = {
            "job_id":     self.job_id,
            "status":     self.status.value,
            "created_at": self.created_at.isoformat(),
            "finished_at": self.finished_at.isoformat() if self.finished_at else None,
            "file_path":   self.payload.file_path,
            "line_number": self.payload.line_number,
            "error_type":  self.payload.error_type,
        }
        if self.result:
            d["attempts"]         = self.result.attempts
            d["duration_seconds"] = self.result.duration_seconds
            d["post_mortem"]      = self.result.post_mortem
        if self.error:
            d["error"] = self.error
        return d


# ---------------------------------------------------------------------------
# Job store (in-memory, capped at 100 entries for memory safety)
# ---------------------------------------------------------------------------

_JOB_STORE: dict[str, JobRecord] = {}
_MAX_JOBS = 100


def _prune_job_store() -> None:
    """Remove oldest jobs when the store exceeds _MAX_JOBS."""
    while len(_JOB_STORE) >= _MAX_JOBS:
        oldest_key = next(iter(_JOB_STORE))
        del _JOB_STORE[oldest_key]


# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------

app = FastAPI(
    title       = "Antigravity Self-Healing DevOps Agent",
    description = (
        "Autonomous agent that monitors a FastAPI portfolio app (port 8000), "
        "patches bugs using Gemini / Groq LLMs, and validates fixes with pytest."
    ),
    version     = "1.0.0",
    docs_url    = "/docs",
    redoc_url   = "/redoc",
)

# Allow the portfolio frontend, portfolio backend, and local dev origins
app.add_middleware(
    CORSMiddleware,
    allow_origins     = [
        settings.portfolio_base_url,
        "http://localhost:10000",
        "http://127.0.0.1:10000",
        "http://127.0.0.1:5500",    # VS Code Live Server (frontend)
        "http://localhost:5500",
        "http://localhost:8000",
    ],
    allow_methods     = ["GET", "POST", "DELETE"],
    allow_headers     = ["*"],
)


# ---------------------------------------------------------------------------
# Optional token-based auth
# ---------------------------------------------------------------------------

_AGENT_TOKEN = os.getenv("AGENT_SECRET_TOKEN", "").strip()


async def _verify_token(x_agent_token: Optional[str] = Header(default=None)) -> None:
    """
    If AGENT_SECRET_TOKEN is set in .env, enforce it on write endpoints.
    Pass the token in the ``X-Agent-Token`` header.
    """
    if not _AGENT_TOKEN:
        return   # auth disabled — local dev mode
    if x_agent_token != _AGENT_TOKEN:
        raise HTTPException(status_code=401, detail="Invalid or missing X-Agent-Token header.")


# ---------------------------------------------------------------------------
# Background task runner
# ---------------------------------------------------------------------------

async def _run_healing_job(job_id: str) -> None:
    """
    Async task that runs the full healing cycle and updates the job record.
    Called via ``asyncio.create_task`` from the /trigger-heal endpoint.
    """
    record = _JOB_STORE.get(job_id)
    if not record:
        logger.error("Job %s not found in store — cannot run.", job_id)
        return

    record.status = JobStatus.RUNNING
    logger.info("🚀 Job %s started — file: %s", job_id, record.payload.file_path)

    try:
        agent  = HealingAgent()
        result = await agent.heal(record.payload)

        record.result      = result
        record.finished_at = datetime.now(tz=timezone.utc)
        record.status      = JobStatus(result.status.value)  # maps 1-to-1

        logger.info(
            "✅ Job %s completed — status: %s | attempts: %d",
            job_id,
            record.status.value,
            result.attempts,
        )

        # ── Send notification ────────────────────────────────────────────────
        webhook = record.webhook_url or settings.notification_webhook_url
        if webhook:
            await send_notification(result, url=webhook)

    except Exception as exc:
        logger.exception("💥 Job %s crashed with unexpected error: %s", job_id, exc)
        record.status      = JobStatus.ERROR
        record.error       = f"{type(exc).__name__}: {exc}"
        record.finished_at = datetime.now(tz=timezone.utc)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health", tags=["System"])
async def health_check() -> dict:
    """
    Liveness probe.  Returns 200 OK with provider availability flags.
    Use this from Docker healthchecks, load balancers, or uptime monitors.
    """
    return {
        "status":    "ok",
        "service":   "antigravity-healing-agent",
        "version":   "1.0.0",
        "port":      settings.agent_port,
        "timestamp": datetime.now(tz=timezone.utc).isoformat(),
        "active_jobs": sum(
            1 for j in _JOB_STORE.values()
            if j.status in (JobStatus.QUEUED, JobStatus.RUNNING)
        ),
        "llm_status": {
            "gemini": "configured" if settings.has_gemini else "missing_key",
            "groq":   "configured" if settings.has_groq   else "missing_key",
            "any_available": settings.has_gemini or settings.has_groq,
        },
    }


@app.post(
    "/trigger-heal",
    status_code = 202,
    tags        = ["Healing"],
    dependencies= [Depends(_verify_token)],
)
async def trigger_heal(body: TriggerHealRequest) -> dict:
    """
    Receive an error payload and launch an autonomous healing job.

    Returns **202 Accepted** immediately with a ``job_id``.
    Poll ``GET /jobs/{job_id}`` to check progress and retrieve the result.

    The healing cycle runs entirely in the background:
    ``OBSERVE → ANALYZE → PATCH → TEST → notify``
    """
    job_id = str(uuid.uuid4())

    payload = HealingPayload(
        file_path      = body.file_path,
        line_number    = body.line_number,
        traceback      = body.traceback,
        project_root   = body.project_root,
        test_paths     = body.test_paths,
        context_window = body.context_window,
        error_type     = body.error_type,
    )

    _prune_job_store()
    record = JobRecord(job_id=job_id, payload=payload, webhook_url=body.webhook_url)
    _JOB_STORE[job_id] = record

    # Launch the healing cycle as a non-blocking asyncio task
    asyncio.create_task(_run_healing_job(job_id), name=f"heal-{job_id[:8]}")

    logger.info("📥 Job %s queued — %s:%d", job_id, body.file_path, body.line_number)

    return {
        "job_id":     job_id,
        "status":     JobStatus.QUEUED.value,
        "message":    "Healing job queued. Poll /jobs/{job_id} for status.",
        "status_url": f"/jobs/{job_id}",
        "queued_at":  record.created_at.isoformat(),
    }


@app.get("/jobs/{job_id}", tags=["Healing"])
async def get_job_status(job_id: str) -> dict:
    """
    Return the current status and result of a healing job.

    Status lifecycle:  queued → running → success | failed | reverted | error
    """
    record = _JOB_STORE.get(job_id)
    if not record:
        raise HTTPException(
            status_code = 404,
            detail      = f"Job '{job_id}' not found. It may have been pruned (store cap: {_MAX_JOBS}).",
        )
    return record.to_dict()


@app.get("/jobs", tags=["Healing"])
async def list_jobs(limit: int = 20) -> dict:
    """
    List recent healing jobs (newest first, capped at *limit*).

    Useful for a simple admin dashboard or debugging.
    """
    limit   = max(1, min(limit, _MAX_JOBS))
    records = list(reversed(list(_JOB_STORE.values())))[:limit]
    return {
        "total":  len(_JOB_STORE),
        "limit":  limit,
        "jobs":   [r.to_dict() for r in records],
    }


@app.delete(
    "/jobs/{job_id}",
    tags        = ["Healing"],
    dependencies= [Depends(_verify_token)],
)
async def delete_job(job_id: str) -> dict:
    """Remove a job record from the in-memory store (admin endpoint)."""
    if job_id not in _JOB_STORE:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    del _JOB_STORE[job_id]
    return {"deleted": job_id}


# ---------------------------------------------------------------------------
# /diagnose — proactive health check for all dependent services
# ---------------------------------------------------------------------------

async def _probe_llm_provider(name: str, key: str, test_fn) -> dict:
    """
    Run a lightweight connectivity probe for an LLM provider.
    Returns a dict suitable for inclusion in the /diagnose response.
    """
    if not key:
        return {
            "provider": name,
            "status":   "missing_key",
            "ok":       False,
            "message":  f"{name.upper()}_API_KEY is not set in .env",
            "fix":      (
                f"Add {name.upper()}_API_KEY to your .env file. "
                + ("Get a free key at https://aistudio.google.com/app/apikey"
                   if name == "gemini"
                   else "Get a free key at https://console.groq.com/keys")
            ),
        }
    try:
        await test_fn()
        return {"provider": name, "status": "ok", "ok": True, "message": "Reachable"}
    except Exception as exc:
        msg = str(exc)[:200]
        kind = "auth_error" if any(c in msg.lower() for c in ("401", "403", "invalid", "api_key")) else \
               "quota_error" if any(c in msg.lower() for c in ("429", "quota", "rate")) else \
               "network_error" if any(c in msg.lower() for c in ("connect", "timeout", "refused")) else \
               "unknown"
        fix_map = {
            "auth_error":    f"Your {name.upper()}_API_KEY is invalid. Regenerate it.",
            "quota_error":   f"Quota/rate-limit hit. Wait or upgrade your plan.",
            "network_error": "Check your internet connection.",
            "unknown":       f"Check {name.upper()}_API_KEY and API status.",
        }
        return {
            "provider": name,
            "status":   kind,
            "ok":       False,
            "message":  msg,
            "fix":      fix_map[kind],
        }


@app.get("/diagnose", tags=["System"])
async def diagnose() -> dict:
    """
    Proactive health check — tests connectivity to:
      • Google Gemini API
      • Groq API
      • Portfolio backend (http://127.0.0.1:10000/)

    Returns a structured JSON report with status and fix instructions
    for each dependency.
    """
    results: list[dict] = []

    # ── Probe Gemini ─────────────────────────────────────────────────────────
    async def _test_gemini():
        if not settings.has_gemini:
            raise ValueError("no key")
        import google.genai as genai
        client = genai.Client(api_key=settings.gemini_api_key)
        loop = asyncio.get_event_loop()
        # Lightweight list-models call (does not cost tokens)
        await loop.run_in_executor(None, lambda: list(client.models.list()))

    results.append(await _probe_llm_provider("gemini", settings.gemini_api_key, _test_gemini))

    # ── Probe Groq ───────────────────────────────────────────────────────────
    async def _test_groq():
        if not settings.has_groq:
            raise ValueError("no key")
        from groq import AsyncGroq
        client = AsyncGroq(api_key=settings.groq_api_key)
        # Lightweight models list call
        await client.models.list()

    results.append(await _probe_llm_provider("groq", settings.groq_api_key, _test_groq))

    # ── Probe Portfolio Backend ───────────────────────────────────────────────
    portfolio_url = settings.portfolio_base_url.rstrip("/") + "/health"
    portfolio_result: dict = {}
    try:
        async with _httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(portfolio_url)
        portfolio_result = {
            "service":  "portfolio_backend",
            "url":      portfolio_url,
            "ok":       resp.status_code < 400,
            "status":   "reachable" if resp.status_code < 400 else "http_error",
            "http_code": resp.status_code,
            "message":  "Portfolio backend is up" if resp.status_code < 400
                        else f"HTTP {resp.status_code} from portfolio backend",
        }
    except Exception as exc:
        portfolio_result = {
            "service":  "portfolio_backend",
            "url":      portfolio_url,
            "ok":       False,
            "status":   "unreachable",
            "message":  str(exc)[:200],
            "fix":      (
                f"Start your portfolio backend: `python main.py` or `uvicorn main:app` "
                f"at {settings.portfolio_base_url}"
            ),
        }

    all_llm_ok  = all(r["ok"] for r in results)
    overall_ok  = all_llm_ok and portfolio_result.get("ok", False)

    return {
        "overall_status":   "healthy" if overall_ok else "degraded",
        "timestamp":        datetime.now(tz=timezone.utc).isoformat(),
        "llm_providers":    results,
        "portfolio_backend": portfolio_result,
        "summary": (
            "✅ All systems operational"
            if overall_ok else
            "❌ One or more dependencies are unavailable — see individual entries above"
        ),
    }


# ---------------------------------------------------------------------------
# Global exception handler — ensures the agent never returns an ugly 500
# ---------------------------------------------------------------------------

@app.exception_handler(Exception)
async def _global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled exception on %s %s: %s", request.method, request.url, exc)
    return JSONResponse(
        status_code = 500,
        content     = {
            "error":   type(exc).__name__,
            "detail":  str(exc),
            "path":    str(request.url),
        },
    )


# ---------------------------------------------------------------------------
# Startup / shutdown events
# ---------------------------------------------------------------------------

@app.on_event("startup")
async def _on_startup() -> None:
    logger.info(
        "🤖 Antigravity Self-Healing Agent running on port %d",
        settings.agent_port,
    )
    logger.info(
        "🎯 Monitoring portfolio app at: %s",
        settings.portfolio_base_url,
    )
    if settings.notification_webhook_url:
        from healing_agent.notifier import _detect_platform
        platform = _detect_platform(settings.notification_webhook_url)
        logger.info("📣 Notifications → %s", platform.name)
    else:
        logger.info("📣 Notifications → disabled (set NOTIFICATION_WEBHOOK_URL to enable)")


@app.on_event("shutdown")
async def _on_shutdown() -> None:
    # Cancel any running healing tasks gracefully
    running = [
        t for t in asyncio.all_tasks()
        if t.get_name().startswith("heal-")
    ]
    for task in running:
        task.cancel()
    if running:
        await asyncio.gather(*running, return_exceptions=True)
        logger.info("Cancelled %d in-flight healing task(s) on shutdown.", len(running))
