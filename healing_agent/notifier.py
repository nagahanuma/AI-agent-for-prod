"""
notifier.py — Post-Mortem Notification Handler
===============================================
Sends a formatted markdown post-mortem summary to an external webhook
when a healing run completes (success or failure).

Supported platforms (auto-detected by URL shape)
-------------------------------------------------
  • Discord  — discord.com/api/webhooks/...
  • Slack    — hooks.slack.com/...
  • Telegram — api.telegram.org/bot.../sendMessage
  • Generic  — any other URL (plain JSON POST with a "text" key)

Platform-specific formatting
-----------------------------
  Discord  → rich embed with colour-coded sidebar (green / red / yellow)
  Slack    → Block Kit "section" blocks with markdown
  Telegram → MarkdownV2 escaped message via Bot API
  Generic  → simple {"text": "..."} payload

Usage
-----
    from healing_agent.notifier import send_notification
    from healing_agent.agent    import HealingResult

    await send_notification(result)   # uses settings.notification_webhook_url
"""

from __future__ import annotations

import logging
import re
import textwrap
from enum import Enum, auto
from typing import Optional

import httpx

from healing_agent.agent   import HealingResult, HealingStatus
from healing_agent.config  import settings

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Platform detection
# ---------------------------------------------------------------------------

class WebhookPlatform(Enum):
    DISCORD  = auto()
    SLACK    = auto()
    TELEGRAM = auto()
    GENERIC  = auto()


def _detect_platform(url: str) -> WebhookPlatform:
    """Infer the webhook platform from the URL."""
    u = url.lower()
    if "discord.com/api/webhooks" in u:
        return WebhookPlatform.DISCORD
    if "hooks.slack.com" in u or "slack.com/services" in u:
        return WebhookPlatform.SLACK
    if "api.telegram.org" in u:
        return WebhookPlatform.TELEGRAM
    return WebhookPlatform.GENERIC


# ---------------------------------------------------------------------------
# Colour codes (Discord embed sidebar colours as integers)
# ---------------------------------------------------------------------------
_COLOUR = {
    HealingStatus.SUCCESS:  0x57F287,   # green
    HealingStatus.FAILED:   0xED4245,   # red
    HealingStatus.REVERTED: 0xFEE75C,   # yellow
}

_STATUS_ICON = {
    HealingStatus.SUCCESS:  "✅",
    HealingStatus.FAILED:   "❌",
    HealingStatus.REVERTED: "↩️",
}


# ---------------------------------------------------------------------------
# Payload builders — one per platform
# ---------------------------------------------------------------------------

def _discord_payload(result: HealingResult) -> dict:
    """
    Build a Discord embed payload.
    Docs: https://discord.com/developers/docs/resources/webhook
    """
    icon   = _STATUS_ICON[result.status]
    colour = _COLOUR[result.status]

    # Truncate diff to fit Discord's 1024-char field limit
    diff_snippet = ""
    if result.final_patch and result.final_patch.diff:
        raw = result.final_patch.diff
        diff_snippet = (raw[:900] + "\n… (truncated)") if len(raw) > 900 else raw

    fields = [
        {"name": "📁 File",       "value": f"`{result.payload.file_path}`",          "inline": True},
        {"name": "📍 Line",       "value": f"`{result.payload.line_number}`",         "inline": True},
        {"name": "🐛 Error type", "value": f"`{result.payload.error_type or 'N/A'}`", "inline": True},
        {"name": "🔄 Attempts",   "value": f"{result.attempts} / {settings.max_patch_retries}", "inline": True},
        {"name": "⏱ Duration",   "value": f"{result.duration_seconds:.2f}s",          "inline": True},
    ]

    if result.final_validation:
        v = result.final_validation
        fields.append({
            "name":   "🧪 Test result",
            "value":  v.summary_line or "no summary",
            "inline": False,
        })

    if diff_snippet:
        fields.append({
            "name":   "📝 Patch diff",
            "value":  f"```diff\n{diff_snippet}\n```",
            "inline": False,
        })

    return {
        "username":   "Antigravity Agent",
        "avatar_url": "https://cdn.jsdelivr.net/gh/twitter/twemoji@14/assets/72x72/1f916.png",
        "embeds": [{
            "title":       f"{icon} Self-Healing — {result.status.value.upper()}",
            "description": result.payload.traceback[:300] + (
                "…" if len(result.payload.traceback) > 300 else ""
            ),
            "color":   colour,
            "fields":  fields,
            "footer":  {"text": "Antigravity Self-Healing DevOps Agent • Port 8001"},
            "timestamp": result.final_validation.ran_at.isoformat()
                         if result.final_validation else None,
        }],
    }


def _slack_payload(result: HealingResult) -> dict:
    """
    Build a Slack Block Kit payload.
    Docs: https://api.slack.com/block-kit
    """
    icon   = _STATUS_ICON[result.status]
    status = result.status.value.upper()

    header_text = f"{icon} *Self-Healing — {status}*"
    body_text   = (
        f"*File:* `{result.payload.file_path}` (line `{result.payload.line_number}`)\n"
        f"*Error:* `{result.payload.error_type or 'N/A'}`\n"
        f"*Attempts:* {result.attempts} / {settings.max_patch_retries}  "
        f"*Duration:* {result.duration_seconds:.2f}s"
    )

    blocks: list[dict] = [
        {"type": "header",  "text": {"type": "plain_text", "text": f"Self-Healing — {status}"}},
        {"type": "section", "text": {"type": "mrkdwn",     "text": header_text}},
        {"type": "divider"},
        {"type": "section", "text": {"type": "mrkdwn",     "text": body_text}},
    ]

    if result.final_validation and result.final_validation.summary_line:
        blocks.append({
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": f"*Test result:* {result.final_validation.summary_line}",
            },
        })

    return {"blocks": blocks, "text": f"{icon} Self-Healing — {status}"}


def _telegram_payload(result: HealingResult, chat_id: Optional[str] = None) -> dict:
    """
    Build a Telegram Bot API sendMessage payload.

    The chat_id must be embedded in the URL as a query param or provided
    via the TELEGRAM_CHAT_ID env var.  We escape the post-mortem text to
    conform to Telegram's MarkdownV2 spec.
    """
    # MarkdownV2 requires escaping these characters outside code blocks
    _ESCAPE = re.compile(r"([_*\[\]()~`>#+\-=|{}.!\\])")

    def _esc(text: str) -> str:
        return _ESCAPE.sub(r"\\\1", text)

    icon   = _STATUS_ICON[result.status]
    status = result.status.value.upper()
    text   = (
        f"{icon} *Self\\-Healing — {_esc(status)}*\n\n"
        f"📁 File: `{_esc(result.payload.file_path)}`\n"
        f"📍 Line: `{result.payload.line_number}`\n"
        f"🐛 Error: `{_esc(result.payload.error_type or 'N/A')}`\n"
        f"🔄 Attempts: {result.attempts} / {settings.max_patch_retries}\n"
        f"⏱ Duration: {result.duration_seconds:.2f}s\n"
    )

    if result.final_validation and result.final_validation.summary_line:
        text += f"\n🧪 Tests: {_esc(result.final_validation.summary_line)}"

    payload: dict = {"text": text, "parse_mode": "MarkdownV2"}
    if chat_id:
        payload["chat_id"] = chat_id
    return payload


def _generic_payload(result: HealingResult) -> dict:
    """Fallback: plain JSON with the full post-mortem text."""
    return {
        "text":    result.post_mortem,
        "status":  result.status.value,
        "file":    result.payload.file_path,
        "line":    result.payload.line_number,
        "attempts": result.attempts,
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

async def send_notification(
    result:   HealingResult,
    url:      Optional[str] = None,
    chat_id:  Optional[str] = None,
    *,
    timeout:  float = 10.0,
) -> bool:
    """
    Send a post-mortem notification to the configured webhook.

    Parameters
    ----------
    result :
        The completed ``HealingResult`` from ``HealingAgent.heal()``.
    url :
        Override the webhook URL (defaults to ``settings.notification_webhook_url``).
    chat_id :
        Telegram chat ID (required only when *url* points to Telegram).
    timeout :
        HTTP request timeout in seconds.

    Returns
    -------
    bool
        True if the notification was delivered (HTTP 2xx), False otherwise.
        Never raises — notification failures must never crash the agent.
    """
    webhook_url = (url or settings.notification_webhook_url).strip()

    if not webhook_url:
        logger.info("No notification webhook configured — skipping.")
        return False

    platform = _detect_platform(webhook_url)
    logger.info(
        "📣 Sending %s notification for healing status: %s",
        platform.name,
        result.status.value,
    )

    # Build the platform-specific payload
    if platform == WebhookPlatform.DISCORD:
        payload = _discord_payload(result)
    elif platform == WebhookPlatform.SLACK:
        payload = _slack_payload(result)
    elif platform == WebhookPlatform.TELEGRAM:
        payload = _telegram_payload(result, chat_id=chat_id)
    else:
        payload = _generic_payload(result)

    # Fire the HTTP POST
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(webhook_url, json=payload)
            response.raise_for_status()
        logger.info(
            "✅ Notification delivered — HTTP %d (%s)",
            response.status_code,
            platform.name,
        )
        return True

    except httpx.HTTPStatusError as exc:
        logger.error(
            "Notification HTTP error — %d %s\nBody: %s",
            exc.response.status_code,
            exc.response.reason_phrase,
            exc.response.text[:500],
        )
    except httpx.RequestError as exc:
        logger.error("Notification network error — %s: %s", type(exc).__name__, exc)
    except Exception as exc:
        logger.error("Unexpected notification error — %s: %s", type(exc).__name__, exc)

    return False
