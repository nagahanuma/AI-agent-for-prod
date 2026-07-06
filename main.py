"""
main.py — Antigravity Self-Healing Agent Entry Point
=====================================================
Launches the FastAPI server on the configured host/port using uvicorn.

Start the agent:
    python main.py

Or with auto-reload for development:
    uvicorn healing_agent.server:app --host 0.0.0.0 --port 8001 --reload

The portfolio app should POST error payloads to:
    http://localhost:8001/trigger-heal
"""

import logging
import sys

import uvicorn

# Fix Windows cp1252 UnicodeEncodeError — emoji in log messages require UTF-8
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")
if sys.stderr.encoding and sys.stderr.encoding.lower() != "utf-8":
    sys.stderr.reconfigure(encoding="utf-8")

from healing_agent.config import settings


def _configure_logging() -> None:
    """Set up structured logging for the agent process."""
    logging.basicConfig(
        level   = getattr(logging, settings.log_level, logging.INFO),
        format  = "%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
        datefmt = "%Y-%m-%dT%H:%M:%S",
        stream  = sys.stdout,
    )
    # Quieten noisy third-party loggers
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)


if __name__ == "__main__":
    _configure_logging()

    uvicorn.run(
        "healing_agent.server:app",
        host        = settings.agent_host,
        port        = settings.agent_port,
        reload      = False,      # set True for local dev
        log_level   = settings.log_level.lower(),
        access_log  = True,
    )
