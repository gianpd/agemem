"""
api/v1/quick_chat.py
────────────────────
Stateless, low-latency chat endpoint for quick client interactions.

Per-user isolation via X-Agemem-User-ID header (same as all other endpoints).
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
from pathlib import Path
from typing import Annotated, Optional

from fastapi import APIRouter, Header, HTTPException

from api.v1.schemas import (
    QuickChatRequest,
    QuickChatResponse,
    QuickContextMessage,
    QuickSource,
)
from core.yaml_config import load_config, to_llm_config
from tools.corpus import search_corpus_structured

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/quick/chat", tags=["quick-chat"])

# ── Per-user corpus isolation (same convention as documents.py / retrieval.py) ──
USER_CORPUS_BASE = Path(os.getenv("USER_CORPUS_BASE", "corpus/users"))

QUICK_SYSTEM_PROMPT = (
    "You are a concise, helpful assistant. "
    "Answer based on the provided document context. "
    "If the answer is not in the context, say you don't have that information. "
    "Keep responses under 3 sentences unless the user asks for detail."
)


def _validate_user_id(user_id: str | None) -> str:
    if not user_id:
        raise HTTPException(
            status_code=401,
            detail="X-Agemem-User-ID header is required",
        )
    if not all(c.isalnum() or c in "-_" for c in user_id):
        raise HTTPException(
            status_code=400,
            detail="Invalid X-Agemem-User-ID format. Use alphanumeric, dash, or underscore characters only.",
        )
    return user_id


def _get_user_corpus(user_id: str) -> Path:
    corpus = USER_CORPUS_BASE / user_id
    corpus.mkdir(parents=True, exist_ok=True)
    return corpus


# ── Shared LLM client (singleton, thread-safe) ────────────────────────────────

_llm_client: Optional[object] = None  # agents.llm_client.LLMClient
_llm_lock = threading.Lock()


def _get_llm():
    global _llm_client
    if _llm_client is not None:
        return _llm_client
    with _llm_lock:
        if _llm_client is not None:
            return _llm_client
        from core.llm_factory import LLMClientFactory

        cfg = load_config()
        llm_config = to_llm_config(cfg)
        _llm_client = LLMClientFactory(llm_config).create()
    return _llm_client


# ── Endpoint ──────────────────────────────────────────────────────────────────


@router.post("", response_model=QuickChatResponse)
async def quick_chat(
    req: QuickChatRequest,
    user_id: Annotated[str | None, Header(alias="X-Agemem-User-ID")] = None,
) -> QuickChatResponse:
    """Stateless low-latency chat with optional corpus grounding."""
    validated_user_id = _validate_user_id(user_id)
    t0 = time.monotonic()

    # 1. Corpus search (keyword-only, bounded)
    sources: list[QuickSource] = []
    corpus_context = ""

    if req.corpus_search:
        corpus_path = _get_user_corpus(validated_user_id)
        try:
            raw = search_corpus_structured(
                query=req.message,
                corpus_path=corpus_path,
                max_results=req.max_results,
            )
            sources = [
                QuickSource(
                    doc_id=r["doc_id"],
                    snippet=r["snippet"],
                    score=r["score"],
                )
                for r in raw
            ]
            if sources:
                corpus_context = "\n\n".join(
                    f"[{s.doc_id}] {s.snippet}" for s in sources
                )
        except Exception:
            # Corpus search failure must not block the response — skip it.
            pass

    # 2. Build message list
    messages: list[dict] = [
        {"role": "system", "content": QUICK_SYSTEM_PROMPT},
    ]
    if corpus_context:
        messages.append(
            {"role": "system", "content": f"Retrieved documents:\n{corpus_context}"}
        )
    # Client-provided context (capped at 10)
    for msg in req.context[:10]:
        messages.append({"role": msg.role, "content": msg.content})
    messages.append({"role": "user", "content": req.message})

    # 3. Single LLM call
    llm = _get_llm()
    loop = asyncio.get_running_loop()

    try:
        response_text = await loop.run_in_executor(
            None,
            lambda: llm.chat(
                messages=messages,
                max_tokens=req.max_tokens,
                temperature=req.temperature,
            ),
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"LLM call failed: {str(e)[:200]}",
        )

    elapsed_ms = (time.monotonic() - t0) * 1000
    logger.info(f"Quick chat completed in {elapsed_ms:.1f}ms for user {validated_user_id}")
    return QuickChatResponse(
        response=response_text,
        sources=sources,
        latency_ms=round(elapsed_ms, 1),
    )
