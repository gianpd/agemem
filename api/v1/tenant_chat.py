"""
api/v1/tenant_chat.py
─────────────────────
Multi-tenant chat endpoint with per-tenant system prompts and strict data isolation.

Each tenant is identified by the X-Agemem-Tenant-ID header. The endpoint:
  1. Resolves tenant config from the file-based TenantRegistry
  2. Gets or creates an isolated Orchestrator (own persist_dir, own corpus)
  3. Swaps the pinned system message with the tenant's custom prompt
  4. Runs the normal chat cycle (STM + LTM + tools)

Data isolation: each tenant gets a completely separate directory tree under
agent_memory/tenants/{tenant_id} with its own STM, LTM, semantic DB, and corpus.
"""

from __future__ import annotations

import asyncio
import threading
from collections import OrderedDict
from typing import Annotated

from fastapi import APIRouter, Header, HTTPException

from api.v1.schemas import (
    ChatRequest,
    ChatResponse,
    Diagnostics,
    MemoryOpDiag,
    StatusResponse,
    ToolCallDiag,
    LTMSearchRequest,
    LTMSearchResponse,
    LTMSearchResult,
)
from core.factory import OrchestratorFactory
from tenants.tenant_registry import get_registry, TenantNotFoundError

router = APIRouter(prefix="/tenant/chat", tags=["tenant-chat"])

# ── Per-tenant Orchestrator registry (LRU, bounded) ────────────────────────────

_MAX_TENANTS = 50
_registry_lock = threading.Lock()
_orch_registry: OrderedDict[str, "agents.orchestrator.Orchestrator"] = OrderedDict()

# Track which tenants have had their system prompt set
_prompt_set: set[str] = set()


def _validate_tenant_id(tenant_id: str | None) -> str:
    if not tenant_id:
        raise HTTPException(
            status_code=401,
            detail="X-Agemem-Tenant-ID header is required",
        )
    if not all(c.isalnum() or c in "-_" for c in tenant_id):
        raise HTTPException(
            status_code=400,
            detail="Invalid X-Agemem-Tenant-ID format. Use alphanumeric, dash, or underscore only.",
        )
    return tenant_id


def _get_tenant_orchestrator(tenant_id: str):
    """Get or create an Orchestrator for the given tenant (LRU eviction at capacity).

    Each tenant gets:
    - Isolated persist_dir: agent_memory/tenants/{tenant_id}
    - Custom system prompt loaded from tenant's designated file
    - Full STM, LTM, and tool-calling capabilities
    """
    tenant_reg = get_registry()

    try:
        tenant_config = tenant_reg.get(tenant_id)
    except TenantNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))

    with _registry_lock:
        if tenant_id in _orch_registry:
            _orch_registry.move_to_end(tenant_id)
            return _orch_registry[tenant_id]

        # Evict oldest if at capacity
        if len(_orch_registry) >= _MAX_TENANTS:
            evicted_id, _ = _orch_registry.popitem(last=False)
            _prompt_set.discard(evicted_id)

        # Create isolated Orchestrator from YAML config with tenant-specific persist_dir
        orch = OrchestratorFactory.from_yaml(
            persist_dir=tenant_config.persist_dir,
        )

        # Swap the pinned system message with tenant's custom prompt
        try:
            tenant_prompt = tenant_reg.load_system_prompt(tenant_id)
            orch._stm.update_pinned_system_message(tenant_prompt)
        except FileNotFoundError as e:
            raise HTTPException(
                status_code=500,
                detail=f"Tenant system prompt not found: {e}",
            )

        _orch_registry[tenant_id] = orch
        _prompt_set.add(tenant_id)
        return orch


# ── Tenant Chat Endpoint ───────────────────────────────────────────────────────


@router.post("", response_model=ChatResponse)
async def tenant_chat(
    req: ChatRequest,
    tenant_id: Annotated[str | None, Header(alias="X-Agemem-Tenant-ID")] = None,
) -> ChatResponse:
    """Send a message to the tenant's isolated Orchestrator."""
    validated_id = _validate_tenant_id(tenant_id)
    orch = _get_tenant_orchestrator(validated_id)

    loop = asyncio.get_running_loop()
    response_text = await loop.run_in_executor(None, orch.chat, req.message)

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


# ── Tenant Management Endpoints ────────────────────────────────────────────────


@router.get("/status", response_model=StatusResponse)
def tenant_status(
    tenant_id: Annotated[str | None, Header(alias="X-Agemem-Tenant-ID")] = None,
) -> StatusResponse:
    """Check whether an active session exists for the tenant."""
    validated_id = _validate_tenant_id(tenant_id)
    with _registry_lock:
        orch = _orch_registry.get(validated_id)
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
def tenant_clear(
    tenant_id: Annotated[str | None, Header(alias="X-Agemem-Tenant-ID")] = None,
) -> dict:
    """Reset STM context for the tenant. LTM is retained."""
    validated_id = _validate_tenant_id(tenant_id)
    orch = _get_tenant_orchestrator(validated_id)

    # Clear STM, then re-inject the tenant's custom system prompt
    orch.reset_stm()
    tenant_prompt = get_registry().load_system_prompt(validated_id)
    orch._stm.update_pinned_system_message(tenant_prompt)

    return {"status": "ok", "message": "Tenant STM cleared. LTM retained."}


@router.post("/forget")
def tenant_forget(
    tenant_id: Annotated[str | None, Header(alias="X-Agemem-Tenant-ID")] = None,
) -> dict:
    """Wipe all LTM entries for the tenant."""
    validated_id = _validate_tenant_id(tenant_id)
    orch = _get_tenant_orchestrator(validated_id)
    orch.clear_ltm()
    return {"status": "ok", "message": "Tenant LTM wiped."}


# ── Tenant LTM Search Endpoint ──────────────────────────────────────────────────


@router.post("/memory/search", response_model=LTMSearchResponse)
def tenant_ltm_search(
    req: LTMSearchRequest,
    tenant_id: Annotated[str | None, Header(alias="X-Agemem-Tenant-ID")] = None,
) -> LTMSearchResponse:
    """
    Search the tenant's Long-Term Memory for relevant entries.

    This endpoint provides quick and accurate access to a tenant's own LTM,
    returning ranked results based on semantic similarity (when enabled) or
    keyword matching.

    Each tenant's LTM is completely isolated — no cross-tenant data access.
    """
    validated_id = _validate_tenant_id(tenant_id)
    orch = _get_tenant_orchestrator(validated_id)

    # Search the tenant's LTM store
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


@router.get("/memory", response_model=LTMSearchResponse)
def tenant_ltm_list(
    tenant_id: Annotated[str | None, Header(alias="X-Agemem-Tenant-ID")] = None,
) -> LTMSearchResponse:
    """
    List all LTM entries for the tenant (full dump, no search).

    Returns all memories sorted by learning_score descending.
    Use /memory/search for targeted queries.
    """
    validated_id = _validate_tenant_id(tenant_id)
    orch = _get_tenant_orchestrator(validated_id)

    # Get all entries sorted by learning_score
    entries = orch._ltm.all_entries()
    sorted_entries = sorted(entries, key=lambda e: e.learning_score, reverse=True)

    # Convert to response format
    search_results = [
        LTMSearchResult(
            entry_id=e.entry_id,
            content=e.content,
            learning_score=e.learning_score,
            source_turn=e.source_turn,
            updated_at=e.updated_at,
            access_count=e.access_count,
            tags=e.tags if hasattr(e, "tags") else [],
        )
        for e in sorted_entries
    ]

    return LTMSearchResponse(
        results=search_results,
        total=len(search_results),
        query="",  # Empty query indicates full list
        search_type="list",
    )
