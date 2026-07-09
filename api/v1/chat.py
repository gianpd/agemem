"""
api/v1/chat.py
────────────────
Chat endpoint + management endpoints for per-user Orchestrator sessions.

Exposes the Orchestrator's chat() method over HTTP with per-user session
management.  Each user gets their own Orchestrator (isolated STM/LTM/corpus)
held in an in-memory registry with LRU eviction.
"""

from __future__ import annotations

import asyncio
import os
import re
import tempfile
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, File, Header, HTTPException, UploadFile

from api.v1.schemas import (
    ChatRequest,
    ChatResponse,
    Diagnostics,
    MemoryEntryResponse,
    MemoryListResponse,
    MemoryOpDiag,
    StatsResponse,
    StatusResponse,
    ToolCallDiag,
    ToolInfo,
    ToolsResponse,
    LTMSearchRequest,
    LTMSearchResponse,
    LTMSearchResult,
)
from core.factory import OrchestratorFactory
from tools.corpus import ingest_document_to_corpus

router = APIRouter(prefix="/chat", tags=["chat"])

# ── Per-user Orchestrator registry (LRU, bounded) ─────────────────────────────

_MAX_USERS = 50
_registry_lock = threading.Lock()
_registry: OrderedDict[str, "agents.orchestrator.Orchestrator"] = OrderedDict()  # noqa: F821


def _get_orchestrator(user_id: str):
    """Get or create an Orchestrator for the given user (LRU eviction at _MAX_USERS).

    Uses YAML config as the single source of truth, with per-user persist_dir override.
    """
    with _registry_lock:
        if user_id in _registry:
            _registry.move_to_end(user_id)
            return _registry[user_id]

        # Evict oldest if at capacity
        if len(_registry) >= _MAX_USERS:
            _registry.popitem(last=False)

        orch = OrchestratorFactory.from_yaml(
            persist_dir=Path(f"agent_memory/users/{user_id}"),
        )
        _registry[user_id] = orch
        return orch


# ── Chat endpoint ─────────────────────────────────────────────────────────────


@router.post("", response_model=ChatResponse)
async def chat(
    req: ChatRequest,
    user_id: Annotated[str, Header(alias="X-Agemem-User-ID")] = "default-user",
) -> ChatResponse:
    """Send a message to the user's Orchestrator and get a response."""
    orch = _get_orchestrator(user_id)

    # orch.chat() is synchronous and potentially long-running — offload to a
    # thread so we don't block the asyncio event loop.
    loop = asyncio.get_running_loop()
    response_text = await loop.run_in_executor(
        None, lambda: orch.chat(req.message, req.images)
    )

    trace = orch.last_trace()
    stats = orch.stm_stats()
    ltm_count = len(orch.ltm_snapshot())

    diagnostics = Diagnostics(
        turn=trace.turn_index if trace else 0,
        stm_tokens=stats.total_tokens,
        stm_utilisation=stats.utilisation_ratio,
        stm_messages=stats.message_count,
        ltm_entries=ltm_count,
        tool_calls=[
            ToolCallDiag(
                name=tc.name,
                success=tc.success,
                duration_ms=tc.duration_ms,
                result_preview=tc.result[:200] if tc.result else None,
            )
            for tc in (trace.tool_calls if trace else [])
        ],
        memory_ops=[
            MemoryOpDiag(op=op.op.value, detail=op.detail)
            for op in (trace.ops_applied if trace else [])
            if op.success
        ],
        learning_score=(
            trace.feedback.score if trace and trace.feedback else None
        ),
        latency_ms=trace.latency_ms if trace else 0.0,
    )

    return ChatResponse(response=response_text, diagnostics=diagnostics)


# ── Management endpoints ──────────────────────────────────────────────────────


@router.get("/status", response_model=StatusResponse)
def chat_status(
    user_id: Annotated[str, Header(alias="X-Agemem-User-ID")] = "default-user",
) -> StatusResponse:
    """Check whether a session exists for the user."""
    with _registry_lock:
        orch = _registry.get(user_id)
    if orch is None:
        return StatusResponse(active=False)
    stats = orch.stm_stats()
    return StatusResponse(
        active=True,
        turn=stats.message_count,
        stm_tokens=stats.total_tokens,
        stm_utilisation=stats.utilisation_ratio,
        ltm_entries=len(orch.ltm_snapshot()),
    )


@router.post("/clear")
def chat_clear(
    user_id: Annotated[str, Header(alias="X-Agemem-User-ID")] = "default-user",
) -> dict:
    """Reset STM context (equivalent to /clear in the CLI)."""
    orch = _get_orchestrator(user_id)
    orch.reset_stm()
    return {"status": "ok", "message": "STM cleared. LTM retained."}


@router.post("/forget")
def chat_forget(
    user_id: Annotated[str, Header(alias="X-Agemem-User-ID")] = "default-user",
) -> dict:
    """Wipe all LTM entries (equivalent to /forget in the CLI)."""
    orch = _get_orchestrator(user_id)
    orch.clear_ltm()
    return {"status": "ok", "message": "LTM wiped."}


@router.get("/memory", response_model=MemoryListResponse)
def chat_memory(
    user_id: Annotated[str, Header(alias="X-Agemem-User-ID")] = "default-user",
) -> MemoryListResponse:
    """Inspect all LTM entries (equivalent to /memory in the CLI)."""
    orch = _get_orchestrator(user_id)
    entries = orch.ltm_snapshot()
    return MemoryListResponse(
        entries=[
            MemoryEntryResponse(
                entry_id=e.get("entry_id", ""),
                content=e.get("content", ""),
                learning_score=e.get("learning_score", 0.0),
                source_turn=e.get("source_turn", 0),
                tags=e.get("tags", []),
            )
            for e in entries
        ],
        total=len(entries),
    )


@router.post("/memory/search", response_model=LTMSearchResponse)
def chat_ltm_search(
    req: LTMSearchRequest,
    user_id: Annotated[str, Header(alias="X-Agemem-User-ID")] = "default-user",
) -> LTMSearchResponse:
    """
    Search the user's Long-Term Memory for relevant entries.

    Returns ranked results based on semantic similarity (when enabled) or
    keyword matching. Each user's LTM is isolated.

    Example:
        POST /api/v1/chat/memory/search
        Header: X-Agemem-User-ID: labor_org-39oyAzB54M8Q3d8gpfutmQV0fbL_c8708db0-2977-434a-99ba-17e9ad0e3605
        Body: {"query": "refund policy", "top_k": 5}
    """
    orch = _get_orchestrator(user_id)

    # Search the user's LTM store
    results = orch._ltm.search(
        query=req.query,
        top_k=req.top_k,
        expand_query=req.expand_query,
    )

    # Determine search type based on LTM configuration
    search_type = "semantic" if orch._ltm._semantic_enabled else "keyword"

    # Convert results to response format
    search_results = [
        LTMSearchResult(
            entry_id=r.entry_id,
            content=r.content,
            learning_score=r.learning_score,
            source_turn=r.source_turn,
            updated_at=r.updated_at,
            access_count=r.access_count,
            tags=r.tags if hasattr(r, "tags") else [],
        )
        for r in results
    ]

    return LTMSearchResponse(
        results=search_results,
        total=len(search_results),
        query=req.query,
        search_type=search_type,
    )


@router.get("/stats", response_model=StatsResponse)
def chat_stats(
    user_id: Annotated[str, Header(alias="X-Agemem-User-ID")] = "default-user",
) -> StatsResponse:
    """Get detailed STM stats (equivalent to /stats in the CLI)."""
    orch = _get_orchestrator(user_id)
    stats = orch.stm_stats()
    return StatsResponse(
        tokens=stats.total_tokens,
        utilisation=stats.utilisation_ratio,
        messages=stats.message_count,
        pinned=stats.pinned_count,
        overflow_risk=stats.overflow_risk,
    )


@router.get("/tools", response_model=ToolsResponse)
def chat_tools(
    user_id: Annotated[str, Header(alias="X-Agemem-User-ID")] = "default-user",
) -> ToolsResponse:
    """List available tools (equivalent to /tools in the CLI)."""
    orch = _get_orchestrator(user_id)
    tools = orch.get_available_tools()
    return ToolsResponse(
        tools=[
            ToolInfo(
                name=t.get("function", {}).get("name", "unknown"),
                description=t.get("function", {}).get("description", ""),
            )
            for t in tools
        ]
    )


# ── Corpus ingest (user-scoped) ─────────────────────────────────────────────


_ALLOWED_INGEST_SUFFIXES = (".md", ".pdf", ".docx")


def _validate_user_id(value: str) -> str:
    """Validate X-Agemem-User-ID for path derivation.

    The user_id is used to derive a filesystem path (corpus/users/{user_id}),
    so it must be non-empty and contain only safe characters. Mirrors the
    validation in api/v1/tenant_chat.py:_validate_id.
    """
    if not value:
        raise HTTPException(status_code=401, detail="X-Agemem-User-ID header is required")
    if len(value) > 64:
        raise HTTPException(status_code=400, detail="X-Agemem-User-ID must be at most 64 characters")
    if not all(c.isalnum() or c in "-_" for c in value):
        raise HTTPException(
            status_code=400,
            detail="Invalid X-Agemem-User-ID format. Use alphanumeric, dash, or underscore only.",
        )
    return value


@router.post("/corpus/upload")
async def chat_corpus_upload(
    user_id: Annotated[str | None, Header(alias="X-Agemem-User-ID")] = None,
    file: UploadFile = File(...),
    doc_type: str = "document",
    labels: str = "generic",
) -> dict:
    """Upload a document to the user's isolated corpus.

    Writes to ``corpus/users/{user_id}/`` to match the Orchestrator's per-user
    corpus derivation. Supports .md, .pdf, and .docx (delegated to the ingest
    pipeline). Mirrors ``/tenant/chat/corpus/upload`` for the user-isolation model.
    """
    validated_user = _validate_user_id(user_id)

    filename = file.filename or "unknown"
    suffix = Path(filename).suffix.lower()
    if suffix not in _ALLOWED_INGEST_SUFFIXES:
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported file type '{suffix}'. Only .md, .pdf, and .docx files are supported.",
        )

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
        try:
            content = await file.read()
            tmp_file.write(content)
            tmp_file.flush()
            tmp_path = tmp_file.name
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to save uploaded file: {e}")

    corpus_dir = Path(f"corpus/users/{validated_user}")

    try:
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(
            None,
            lambda: ingest_document_to_corpus(
                path=tmp_path,
                target_corpus=corpus_dir,
                doc_type=doc_type,
                labels=labels,
                original_filename=filename,
            ),
        )
    finally:
        try:
            os.unlink(tmp_path)
        except FileNotFoundError:
            pass

    if result.startswith("Error"):
        raise HTTPException(status_code=500, detail=result)

    doc_id_match = re.search(r"doc_id\s*[:=]\s*(\S+)", result)
    doc_id = doc_id_match.group(1) if doc_id_match else None

    return {
        "success": True,
        "doc_id": doc_id,
        "filename": filename,
        "user_id": validated_user,
        "message": result,
    }
