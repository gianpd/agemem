"""
tgbot/streaming.py
──────────────────
SSE client, typing indicator loop, and long-message splitting utilities
for the AgeMem Telegram bot.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import AsyncGenerator, Optional

import httpx

logger = logging.getLogger(__name__)

TELEGRAM_MAX_MESSAGE_LENGTH = 4096


# ── Typing Indicator ──────────────────────────────────────────────────────────


class TypingIndicator:
    """Manages the Telegram 'typing...' action with periodic refresh.

    Telegram's typing indicator expires after ~5 seconds. This class runs a
    background asyncio task that sends ``sendChatAction`` every 4.5 seconds
    to keep the indicator alive during long orchestration calls.

    The indicator auto-stops after ``max_duration`` seconds to avoid
    unnecessary API calls during very long tool executions.
    """

    # Max duration to keep the typing indicator alive (90s).
    # After this, we assume the bot is stuck in a long tool and stop.
    MAX_DURATION = 90.0

    def __init__(self, application: "telegram.ext.Application"):  # noqa: F821
        self._app = application
        self._tasks: dict[int, asyncio.Task] = {}

    async def _keep_typing(self, chat_id: int):
        """Renew typing indicator every 4.5 seconds (< Telegram 5s expiry)."""
        elapsed = 0.0
        while elapsed < self.MAX_DURATION:
            try:
                await self._app.bot.send_chat_action(
                    chat_id=chat_id, action="typing"
                )
            except Exception:
                logger.debug("Failed to send typing indicator", exc_info=True)
            await asyncio.sleep(4.5)
            elapsed += 4.5

    def start(self, chat_id: int):
        """Start the typing indicator loop for a chat."""
        if chat_id in self._tasks:
            return  # already running
        self._tasks[chat_id] = asyncio.create_task(self._keep_typing(chat_id))

    def stop(self, chat_id: int):
        """Stop the typing indicator loop for a chat."""
        task = self._tasks.pop(chat_id, None)
        if task and not task.done():
            task.cancel()


# ── SSE Client ────────────────────────────────────────────────────────────────


class SSEClient:
    """Consumes an AgeMem SSE stream endpoint using httpx.

    Uses a shared connection pool for efficiency across multiple requests.
    The pool is created lazily on first use and reused.

    Usage::

        async with SSEClient(api_base="http://localhost:8010/api/v1") as client:
            async for event in client.stream("Hello", user_id="tg_123"):
                if event["type"] == "token":
                    print(event["data"], end="", flush=True)
                elif event["type"] == "done":
                    print(f"\\n[Turn {event['data']['turn']}]")
    """

    # Shared connection pool for efficiency
    _shared_client: Optional[httpx.AsyncClient] = None
    _shared_client_refcount: int = 0
    _shared_client_lock = asyncio.Lock()

    def __init__(
        self,
        api_base: str = "http://localhost:8010/api/v1",
        timeout: float = 120.0,
    ):
        self._api_base = api_base.rstrip("/")
        self._timeout = timeout
        self._client: Optional[httpx.AsyncClient] = None
        self._owns_client = False

    async def __aenter__(self):
        async with SSEClient._shared_client_lock:
            if SSEClient._shared_client is None:
                SSEClient._shared_client = httpx.AsyncClient(
                    timeout=self._timeout,
                    limits=httpx.Limits(
                        max_keepalive_connections=10,
                        max_connections=20,
                        keepalive_expiry=30.0,
                    ),
                )
            SSEClient._shared_client_refcount += 1
        self._client = SSEClient._shared_client
        self._owns_client = False
        return self

    async def __aexit__(self, *args):
        async with SSEClient._shared_client_lock:
            SSEClient._shared_client_refcount -= 1
            if SSEClient._shared_client_refcount <= 0:
                if SSEClient._shared_client:
                    await SSEClient._shared_client.aclose()
                    SSEClient._shared_client = None
                    SSEClient._shared_client_refcount = 0
        self._client = None

    async def stream(
        self, message: str, user_id: str, images: Optional[list[str]] = None
    ) -> AsyncGenerator[dict, None]:
        """Stream SSE events from the AgeMem /chat/stream endpoint."""
        if self._client is None:
            raise RuntimeError("SSEClient must be used as an async context manager")

        payload = {"message": message}
        if images:
            payload["images"] = images

        headers = {
            "Content-Type": "application/json",
            "X-Agemem-User-ID": user_id,
            "Accept": "text/event-stream",
        }

        try:
            async with self._client.stream(
                "POST",
                f"{self._api_base}/chat/stream",
                json=payload,
                headers=headers,
            ) as response:
                if response.status_code != 200:
                    body = await response.aread()
                    raise RuntimeError(
                        f"SSE endpoint returned {response.status_code}: {body.decode()[:500]}"
                    )

                current_event = None
                buffer = ""

                async for chunk in response.aiter_text():
                    buffer += chunk
                    while "\n\n" in buffer:
                        raw, buffer = buffer.split("\n\n", 1)
                        event = self._parse_sse_block(raw)
                        if event:
                            yield event

        except httpx.TimeoutException:
            yield {"type": "error", "data": {"message": "Request timed out. Please try again with a simpler query."}}
        except httpx.ConnectError:
            yield {"type": "error", "data": {"message": "AgeMem server is not available right now. Please try again in a moment."}}
        except Exception as exc:
            logger.exception("SSE stream failed")
            yield {"type": "error", "data": {"message": str(exc)}}

    @staticmethod
    def _parse_sse_block(raw: str) -> Optional[dict]:
        """Parse a single SSE event block into a dict."""
        event_type = ""
        data = ""
        for line in raw.split("\n"):
            if line.startswith("event: "):
                event_type = line[7:]
            elif line.startswith("data: "):
                data = line[6:]
            elif line == "data:":
                data = ""

        if not event_type:
            return None

        try:
            parsed_data = json.loads(data) if data else None
        except json.JSONDecodeError:
            parsed_data = data

        return {"type": event_type, "data": parsed_data}


# ── Message Splitting ─────────────────────────────────────────────────────────


def split_long_message(
    text: str, max_len: int = TELEGRAM_MAX_MESSAGE_LENGTH
) -> list[str]:
    """
    Split text at paragraph/sentence boundaries, falling back to word boundaries.
    Markdown-aware: avoids splitting inside code fences (```) and preserves
    formatting spans across splits by closing/opening them.

    Prefers splitting at:
    1. Outside code blocks: double newline (paragraph break)
    2. Outside code blocks: sentence-ending punctuation + space (. ! ?)
    3. Outside code blocks: single newline
    4. Space (word boundary)
    5. Hard split at max_len (with code-fence closing/opening)
    """
    if len(text) <= max_len:
        return [text]

    chunks: list[str] = []
    while len(text) > max_len:
        # Detect if we're inside a code block at the split point
        in_code_block = text[:max_len].count("```") % 2 == 1

        split_at = -1

        if not in_code_block:
            # 1. Prefer paragraph break
            split_at = text.rfind("\n\n", 0, max_len)

            # 2. Fall back to sentence-ending punctuation
            if split_at == -1 or split_at < max_len // 2:
                for punct in (". ", "! ", "? "):
                    candidate = text.rfind(punct, 0, max_len)
                    if candidate > split_at:
                        split_at = candidate

            # 3. Fall back to single newline
            if split_at == -1 or split_at < max_len // 2:
                split_at = text.rfind("\n", 0, max_len)

        # 4. Last resort: word boundary
        if split_at == -1 or split_at < max_len // 3:
            split_at = text.rfind(" ", 0, max_len)

        # 5. Nothing found, force split
        if split_at == -1:
            split_at = max_len

        # Include the punctuation/newline in the chunk
        chunk_end = split_at + 1 if split_at < len(text) else split_at
        chunk = text[:chunk_end].strip()
        remaining = text[chunk_end:].strip()

        # If this chunk opens a code block without closing, close it and reopen in next
        if chunk.count("```") % 2 == 1:
            chunk += "\n```"
            remaining = "```\n" + remaining

        chunks.append(chunk)
        text = remaining

    if text:
        chunks.append(text)

    return chunks
