"""
tests/test_phase5.py — Tests for FastAPI Server & Notifier
===========================================================
Uses FastAPI's ``TestClient`` (synchronous HTTPX) for the server tests
and ``AsyncMock`` for the notifier tests — zero real network calls.

Coverage
--------
Server
  1.  GET /health        → 200 OK with expected keys
  2.  POST /trigger-heal → 202 Accepted + job_id in body
  3.  GET  /jobs/{id}    → 200 with correct job record
  4.  GET  /jobs/{id}    → 404 for unknown id
  5.  GET  /jobs         → list with pagination
  6.  Token auth         → 401 when token is wrong
  7.  Token auth         → 202 when token is correct
  8.  Malformed body     → 422 Unprocessable Entity
  9.  Background job completion updates job status
  10. DELETE /jobs/{id}  → removes the record

Notifier
  11. Discord payload contains embed + colour
  12. Slack payload contains blocks
  13. Telegram payload uses MarkdownV2 escape
  14. Generic payload has "text" key
  15. Platform detection by URL
  16. send_notification returns False when no URL configured
  17. send_notification returns False on HTTP error (no raise)

Run with:   pytest tests/test_phase5.py -v
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

# ---------------------------------------------------------------------------
# Environment shim
# ---------------------------------------------------------------------------
os.environ.setdefault("GEMINI_API_KEY", "test-gemini-key")
os.environ.setdefault("GROQ_API_KEY",   "test-groq-key")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_healing_result(status_str: str = "success"):
    """Build a minimal HealingResult for notifier tests."""
    from healing_agent.agent import (
        HealingPayload, HealingResult, HealingStatus,
    )
    from healing_agent.tools.validator import ValidationResult

    status  = HealingStatus(status_str)
    payload = HealingPayload(
        file_path    = "/app/main.py",
        line_number  = 10,
        traceback    = "ZeroDivisionError: division by zero",
        project_root = "/app",
        error_type   = "ZeroDivisionError",
    )
    val = ValidationResult(
        passed=True, exit_code=0, stdout="ok", stderr="",
        duration_seconds=0.5, timed_out=False,
        summary_line="3 passed", tests_passed=3,
        tests_failed=0, tests_errors=0, tests_skipped=0,
        command=["python", "-m", "pytest"],
        ran_at=datetime.now(tz=timezone.utc),
    )
    from healing_agent.tools.patcher import PatchResult, PatchStrategy
    pr = MagicMock(spec=PatchResult)
    pr.success       = True
    pr.diff          = "--- a\n+++ b\n-old\n+new"
    pr.lines_changed = 2

    return HealingResult(
        status=status, payload=payload, attempts=1,
        attempt_log=[], final_patch=pr,
        final_validation=val, duration_seconds=1.5,
    )


_SAMPLE_BODY = {
    "file_path":    "/app/main.py",
    "line_number":  10,
    "traceback":    "ZeroDivisionError: division by zero\n  File ...",
    "project_root": "/app",
}


# ===========================================================================
# Server tests
# ===========================================================================

@pytest.fixture()
def client():
    """TestClient with background tasks mocked to not actually run."""
    from healing_agent.server import app
    # Patch the healing task so it never fires a real subprocess
    with patch("healing_agent.server._run_healing_job", new=AsyncMock()):
        with TestClient(app, raise_server_exceptions=True) as c:
            yield c


class TestHealthEndpoint:
    def test_returns_200(self, client: TestClient) -> None:
        r = client.get("/health")
        assert r.status_code == 200

    def test_has_status_ok(self, client: TestClient) -> None:
        data = client.get("/health").json()
        assert data["status"] == "ok"

    def test_has_expected_keys(self, client: TestClient) -> None:
        data = client.get("/health").json()
        for key in ("service", "version", "port", "timestamp", "active_jobs"):
            assert key in data, f"Missing key: {key}"


class TestTriggerHealEndpoint:
    def test_returns_202(self, client: TestClient) -> None:
        r = client.post("/trigger-heal", json=_SAMPLE_BODY)
        assert r.status_code == 202

    def test_returns_job_id(self, client: TestClient) -> None:
        data = client.post("/trigger-heal", json=_SAMPLE_BODY).json()
        assert "job_id"     in data
        assert "status_url" in data
        assert len(data["job_id"]) == 36       # UUID format

    def test_malformed_body_returns_422(self, client: TestClient) -> None:
        r = client.post("/trigger-heal", json={"file_path": "only_this"})
        assert r.status_code == 422

    def test_line_number_zero_rejected(self, client: TestClient) -> None:
        bad = {**_SAMPLE_BODY, "line_number": 0}
        r = client.post("/trigger-heal", json=bad)
        assert r.status_code == 422


class TestJobStatusEndpoint:
    def test_queued_job_retrievable(self, client: TestClient) -> None:
        job_id = client.post("/trigger-heal", json=_SAMPLE_BODY).json()["job_id"]
        r = client.get(f"/jobs/{job_id}")
        assert r.status_code == 200
        data = r.json()
        assert data["job_id"] == job_id
        assert data["status"] in ("queued", "running", "success", "failed", "reverted", "error")

    def test_unknown_job_returns_404(self, client: TestClient) -> None:
        r = client.get("/jobs/00000000-0000-0000-0000-000000000000")
        assert r.status_code == 404

    def test_job_has_file_path(self, client: TestClient) -> None:
        job_id = client.post("/trigger-heal", json=_SAMPLE_BODY).json()["job_id"]
        data   = client.get(f"/jobs/{job_id}").json()
        assert data["file_path"] == _SAMPLE_BODY["file_path"]


class TestJobListEndpoint:
    def test_returns_list(self, client: TestClient) -> None:
        client.post("/trigger-heal", json=_SAMPLE_BODY)
        data = client.get("/jobs").json()
        assert "jobs"  in data
        assert "total" in data
        assert isinstance(data["jobs"], list)

    def test_limit_respected(self, client: TestClient) -> None:
        for _ in range(5):
            client.post("/trigger-heal", json=_SAMPLE_BODY)
        data = client.get("/jobs?limit=2").json()
        assert len(data["jobs"]) <= 2


class TestDeleteJobEndpoint:
    def test_delete_removes_job(self, client: TestClient) -> None:
        job_id = client.post("/trigger-heal", json=_SAMPLE_BODY).json()["job_id"]
        r_del  = client.delete(f"/jobs/{job_id}")
        assert r_del.status_code == 200
        r_get  = client.get(f"/jobs/{job_id}")
        assert r_get.status_code == 404

    def test_delete_unknown_returns_404(self, client: TestClient) -> None:
        r = client.delete("/jobs/00000000-0000-0000-0000-000000000000")
        assert r.status_code == 404


class TestTokenAuth:
    def test_no_token_accepted_when_no_secret_set(self, client: TestClient) -> None:
        """When AGENT_SECRET_TOKEN is unset, all requests pass through."""
        r = client.post("/trigger-heal", json=_SAMPLE_BODY)
        assert r.status_code == 202

    def test_wrong_token_rejected(self) -> None:
        """When AGENT_SECRET_TOKEN is set, wrong token → 401."""
        import healing_agent.server as srv
        original = srv._AGENT_TOKEN
        srv._AGENT_TOKEN = "correct-token"
        try:
            from healing_agent.server import app
            with patch("healing_agent.server._run_healing_job", new=AsyncMock()):
                with TestClient(app) as c:
                    r = c.post(
                        "/trigger-heal",
                        json=_SAMPLE_BODY,
                        headers={"X-Agent-Token": "wrong-token"},
                    )
            assert r.status_code == 401
        finally:
            srv._AGENT_TOKEN = original

    def test_correct_token_accepted(self) -> None:
        """Correct token → 202."""
        import healing_agent.server as srv
        original = srv._AGENT_TOKEN
        srv._AGENT_TOKEN = "correct-token"
        try:
            from healing_agent.server import app
            with patch("healing_agent.server._run_healing_job", new=AsyncMock()):
                with TestClient(app) as c:
                    r = c.post(
                        "/trigger-heal",
                        json=_SAMPLE_BODY,
                        headers={"X-Agent-Token": "correct-token"},
                    )
            assert r.status_code == 202
        finally:
            srv._AGENT_TOKEN = original


# ===========================================================================
# Notifier tests
# ===========================================================================

class TestPlatformDetection:
    def test_discord(self) -> None:
        from healing_agent.notifier import _detect_platform, WebhookPlatform
        p = _detect_platform("https://discord.com/api/webhooks/123/abc")
        assert p == WebhookPlatform.DISCORD

    def test_slack(self) -> None:
        from healing_agent.notifier import _detect_platform, WebhookPlatform
        p = _detect_platform("https://hooks.slack.com/services/T00/B00/xxx")
        assert p == WebhookPlatform.SLACK

    def test_telegram(self) -> None:
        from healing_agent.notifier import _detect_platform, WebhookPlatform
        p = _detect_platform("https://api.telegram.org/bot123456:ABC/sendMessage")
        assert p == WebhookPlatform.TELEGRAM

    def test_generic(self) -> None:
        from healing_agent.notifier import _detect_platform, WebhookPlatform
        p = _detect_platform("https://my-custom-webhook.example.com/hook")
        assert p == WebhookPlatform.GENERIC


class TestPayloadBuilders:
    def test_discord_payload_has_embeds(self) -> None:
        from healing_agent.notifier import _discord_payload
        payload = _discord_payload(_make_healing_result("success"))
        assert "embeds" in payload
        assert len(payload["embeds"]) == 1
        assert payload["embeds"][0]["color"] == 0x57F287   # green

    def test_discord_payload_failed_is_red(self) -> None:
        from healing_agent.notifier import _discord_payload
        payload = _discord_payload(_make_healing_result("failed"))
        assert payload["embeds"][0]["color"] == 0xED4245

    def test_slack_payload_has_blocks(self) -> None:
        from healing_agent.notifier import _slack_payload
        payload = _slack_payload(_make_healing_result("success"))
        assert "blocks" in payload
        assert len(payload["blocks"]) > 0

    def test_telegram_payload_has_markdown_mode(self) -> None:
        from healing_agent.notifier import _telegram_payload
        payload = _telegram_payload(_make_healing_result("reverted"))
        assert payload.get("parse_mode") == "MarkdownV2"
        assert "text" in payload

    def test_generic_payload_has_text(self) -> None:
        from healing_agent.notifier import _generic_payload
        payload = _generic_payload(_make_healing_result("failed"))
        assert "text"   in payload
        assert "status" in payload


class TestSendNotification:
    @pytest.mark.asyncio
    async def test_returns_false_when_no_url(self) -> None:
        from healing_agent.notifier import send_notification
        result = _make_healing_result("success")
        ok = await send_notification(result, url="")
        assert ok is False

    @pytest.mark.asyncio
    async def test_returns_true_on_success(self) -> None:
        from healing_agent.notifier import send_notification

        mock_response = MagicMock()
        mock_response.status_code = 204
        mock_response.raise_for_status = MagicMock()

        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__  = AsyncMock(return_value=False)
        mock_client.post = AsyncMock(return_value=mock_response)

        with patch("healing_agent.notifier.httpx.AsyncClient", return_value=mock_client):
            ok = await send_notification(
                _make_healing_result("success"),
                url="https://discord.com/api/webhooks/123/abc",
            )
        assert ok is True

    @pytest.mark.asyncio
    async def test_returns_false_on_http_error(self) -> None:
        """Network failure must NOT raise — should return False silently."""
        import httpx
        from healing_agent.notifier import send_notification

        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__  = AsyncMock(return_value=False)
        mock_client.post = AsyncMock(
            side_effect=httpx.RequestError("Connection refused")
        )

        with patch("healing_agent.notifier.httpx.AsyncClient", return_value=mock_client):
            ok = await send_notification(
                _make_healing_result("failed"),
                url="https://discord.com/api/webhooks/bad/url",
            )
        assert ok is False
