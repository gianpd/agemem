"""
api/v1/chat_stream.py
─────────────────────
SSE streaming chat endpoint for the Telegram bot and other streaming clients.

Provides a /chat/stream endpoint that returns Server-Sent Events as the
Orchestrator.chat_stream() generator produces them.
"""

from __future__ import annotations

import asyncio
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated

from fastapi import APIRouter, Header
from fastapi.responses import StreamingResponse

from api.v1.chat import _get_orchestrator
from api.v1.schemas import ChatRequest

router = APIRouter(prefix="/chat", tags=["chat-stream"])


@router.post("/stream")
async def chat_stream(
    req: ChatRequest,
    user_id: Annotated[str, Header(alias="X-Agemem-User-ID")] = "default-user",
):
    """
    Streaming chat via Server-Sent Events.

    Events emitted:
        event: thinking           — orchestration started
        event: tool_start         — a tool is about to run
        event: tool_result        — a tool completed
        event: token              — a single LLM response token
        event: done               — full turn complete with diagnostics
        event: error              — something failed

    Usage:
        curl -N -X POST http://localhost:8010/api/v1/chat/stream \\
          -H "Content-Type: application/json" \\
          -H "X-Agemem-User-ID: tg_123456789" \\
          -d '{"message": "Hello"}'
    """
    orch = _get_orchestrator(user_id)
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()

    def run_orchestration():
        """Run the streaming orchestration in a thread, pushing events to the queue."""
        try:
            for event in orch.chat_stream(req.message, req.images):
                asyncio.run_coroutine_threadsafe(queue.put(event), loop)
        except Exception as exc:
            asyncio.run_coroutine_threadsafe(
                queue.put({"type": "error", "data": {"message": str(exc)}}), loop
            )

    async def event_generator():
        """Async generator that drains the queue and yields SSE formatted events."""
        executor = ThreadPoolExecutor(max_workers=1)
        executor.submit(run_orchestration)

        while True:
            event = await queue.get()
            event_type = event.get("type", "unknown")
            event_data = event.get("data")

            # Serialize the data field
            if event_data is None:
                data_str = ""
            elif isinstance(event_data, str):
                data_str = event_data
            else:
                data_str = json.dumps(event_data)

            # SSE format: "event: <type>\ndata: <json>\n\n"
            yield f"event: {event_type}\ndata: {data_str}\n\n"

            if event_type in ("done", "error"):
                break

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # Disable nginx buffering
        },
    )
