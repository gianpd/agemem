"""
api/v1/tenant_chat.py
─────────────────────
Multi-tenant chat endpoint with two-level isolation: tenant + org.

  Tenant   = Agent role (shared system prompt, configurable tools)
  Org      = Customer isolation (private LTM, private corpus, private STM)

Headers:
  X-Agemem-Tenant-ID  — agent role (required)
  X-Agemem-Org-ID     — customer isolation (optional, falls back to tenant_id)

Path derivation:
  agent_memory/tenants/{tenant_id}/{org_id}/
  corpus/tenants/{tenant_id}/{org_id}/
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
    CorpusSearchRequest,
    CorpusSearchResponse,
    CorpusSearchResult,
    Diagnostics,
    DocumentInfo,
    DocumentListResponse,
    MemoryOpDiag,
    StatusResponse,
    ToolCallDiag,
    LTMSearchRequest,
    LTMSearchResponse,
    LTMSearchResult,
)
from core.factory import OrchestratorFactory
from core.yaml_config import load_config, merge_tool_config, resolve_tool_list
from tenants.tenant_registry import get_registry, TenantNotFoundError
from tools.corpus import (
    grep_corpus,
    ingest_document_to_corpus,
    list_documents,
)

router = APIRouter(prefix="/tenant/chat", tags=["tenant-chat"])

# ── Per-tenant/org Orchestrator registry (LRU, bounded) ─────────────────────────

_MAX_REGISTRY = 50
_registry_lock = threading.Lock()
_orch_registry: OrderedDict[str, "agents.orchestrator.Orchestrator"] = OrderedDict()


def _validate_id(value: str | None, header_name: str) -> str:
    """Validate a header-based ID: non-empty, alphanumeric/dash/underscore, max 64 chars."""
    if not value:
        raise HTTPException(
            status_code=401,
            detail=f"{header_name} header is required",
        )
    if len(value) > 64:
        raise HTTPException(
            status_code=400,
            detail=f"{header_name} must be at most 64 characters",
        )
    if not all(c.isalnum() or c in "-_" for c in value):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid {header_name} format. Use alphanumeric, dash, or underscore only.",
        )
    return value


def _validate_tenant_id(tenant_id: str | None) -> str:
    return _validate_id(tenant_id, "X-Agemem-Tenant-ID")


def _validate_org_id(org_id: str | None, tenant_id: str) -> str:
    """Validate org_id header. Falls back to tenant_id for backward compatibility."""
    if org_id:
        return _validate_id(org_id, "X-Agemem-Org-ID")
    return tenant_id


def _get_tenant_orchestrator(tenant_id: str, org_id: str):
    """Get or create an Orchestrator for the given tenant+org (LRU eviction at capacity).

    Each tenant+org pair gets:
    - Isolated persist_dir: agent_memory/tenants/{tenant_id}/{org_id}
    - Isolated corpus_dir: corpus/tenants/{tenant_id}/{org_id}
    - Custom system prompt from tenant config
    - Per-tenant tool overrides if configured
    """
    tenant_reg = get_registry()

    try:
        tenant_config = tenant_reg.get(tenant_id)
    except TenantNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))

    registry_key = f"{tenant_id}/{org_id}"

    with _registry_lock:
        if registry_key in _orch_registry:
            _orch_registry.move_to_end(registry_key)
            return _orch_registry[registry_key]

        # Evict oldest if at capacity
        if len(_orch_registry) >= _MAX_REGISTRY:
            _orch_registry.popitem(last=False)

        # Derive isolated paths
        persist_dir = Path(f"agent_memory/tenants/{tenant_id}/{org_id}")
        corpus_dir = Path(f"corpus/tenants/{tenant_id}/{org_id}")

        # Resolve tools: merge tenant overrides with global config
        global_cfg = load_config()
        merged_tools_cfg = merge_tool_config(global_cfg.tools, tenant_config.tools)
        global_cfg.tools = merged_tools_cfg
        tools = resolve_tool_list(global_cfg)

        # Create isolated Orchestrator
        orch = OrchestratorFactory.from_yaml(
            persist_dir=persist_dir,
            corpus_path=corpus_dir,
            tools_override=tools,
            llm_override=tenant_config.llm,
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

        _orch_registry[registry_key] = orch
        return orch


def _get_org_corpus(tenant_id: str, org_id: str) -> Path:
    """Get and ensure the corpus directory for a tenant+org pair."""
    corpus_dir = Path(f"corpus/tenants/{tenant_id}/{org_id}")
    corpus_dir.mkdir(parents=True, exist_ok=True)
    return corpus_dir


# ── Tenant Chat Endpoint ───────────────────────────────────────────────────────
@router.post("", response_model=ChatResponse)
async def tenant_chat(
    req: ChatRequest,
    tenant_id: Annotated[str | None, Header(alias="X-Agemem-Tenant-ID")] = None,
    org_id: Annotated[str | None, Header(alias="X-Agemem-Org-ID")] = None,
) -> ChatResponse:
    """Send a message to the tenant+org isolated Orchestrator."""
    validated_tenant = _validate_tenant_id(tenant_id)
    validated_org = _validate_org_id(org_id, validated_tenant)
    orch = _get_tenant_orchestrator(validated_tenant, validated_org)

    loop = asyncio.get_running_loop()
    response_text = await loop.run_in_executor(
        None, lambda: orch.chat(req.message, req.images)
    )

    trace = orch.last_trace()
    stats = orch.stm_stats()
    ltm_count = orch.ltm_entry_count()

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
    org_id: Annotated[str | None, Header(alias="X-Agemem-Org-ID")] = None,
) -> StatusResponse:
    """Check whether an active session exists for the tenant+org."""
    validated_tenant = _validate_tenant_id(tenant_id)
    validated_org = _validate_org_id(org_id, validated_tenant)
    registry_key = f"{validated_tenant}/{validated_org}"

    with _registry_lock:
        orch = _orch_registry.get(registry_key)
    if orch is None:
        return StatusResponse(active=False)
    stats = orch.stm_stats()
    return StatusResponse(
        active=True,
        turn=stats.message_count,
        stm_tokens=stats.total_tokens,
        stm_utilisation=stats.utilisation_ratio,
        ltm_entries=orch.ltm_entry_count(),
    )


@router.post("/clear")
def tenant_clear(
    tenant_id: Annotated[str | None, Header(alias="X-Agemem-Tenant-ID")] = None,
    org_id: Annotated[str | None, Header(alias="X-Agemem-Org-ID")] = None,
) -> dict:
    """Reset STM context for the tenant+org. LTM is retained."""
    validated_tenant = _validate_tenant_id(tenant_id)
    validated_org = _validate_org_id(org_id, validated_tenant)
    orch = _get_tenant_orchestrator(validated_tenant, validated_org)

    orch.reset_stm()
    tenant_prompt = get_registry().load_system_prompt(validated_tenant)
    orch._stm.update_pinned_system_message(tenant_prompt)

    return {"status": "ok", "message": "Tenant STM cleared. LTM retained."}


@router.post("/forget")
def tenant_forget(
    tenant_id: Annotated[str | None, Header(alias="X-Agemem-Tenant-ID")] = None,
    org_id: Annotated[str | None, Header(alias="X-Agemem-Org-ID")] = None,
) -> dict:
    """Wipe all LTM entries for the tenant+org."""
    validated_tenant = _validate_tenant_id(tenant_id)
    validated_org = _validate_org_id(org_id, validated_tenant)
    orch = _get_tenant_orchestrator(validated_tenant, validated_org)
    orch.clear_ltm()
    return {"status": "ok", "message": "Tenant LTM wiped."}


# ── Tenant LTM Search Endpoints ───────────────────────────────────────────────


@router.post("/memory/search", response_model=LTMSearchResponse)
def tenant_ltm_search(
    req: LTMSearchRequest,
    tenant_id: Annotated[str | None, Header(alias="X-Agemem-Tenant-ID")] = None,
    org_id: Annotated[str | None, Header(alias="X-Agemem-Org-ID")] = None,
) -> LTMSearchResponse:
    """Search the tenant+org's Long-Term Memory for relevant entries."""
    validated_tenant = _validate_tenant_id(tenant_id)
    validated_org = _validate_org_id(org_id, validated_tenant)
    orch = _get_tenant_orchestrator(validated_tenant, validated_org)

    results = orch._ltm.search(
        query=req.query,
        top_k=req.top_k,
        expand_query=req.expand_query,
    )

    search_type = "semantic" if orch._ltm._semantic_enabled else "keyword"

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
    org_id: Annotated[str | None, Header(alias="X-Agemem-Org-ID")] = None,
) -> LTMSearchResponse:
    """List all LTM entries for the tenant+org (full dump, no search)."""
    validated_tenant = _validate_tenant_id(tenant_id)
    validated_org = _validate_org_id(org_id, validated_tenant)
    orch = _get_tenant_orchestrator(validated_tenant, validated_org)

    entries = orch._ltm.all_entries()
    sorted_entries = sorted(entries, key=lambda e: e.learning_score, reverse=True)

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
        query="",
        search_type="list",
    )


# ── Tenant Corpus Endpoints ───────────────────────────────────────────────────


@router.post("/corpus/upload")
async def tenant_corpus_upload(
    tenant_id: Annotated[str | None, Header(alias="X-Agemem-Tenant-ID")] = None,
    org_id: Annotated[str | None, Header(alias="X-Agemem-Org-ID")] = None,
    file: UploadFile = File(...),
    doc_type: str = "document",
    labels: str = "generic",
) -> dict:
    """Upload a document to the tenant+org isolated corpus."""
    validated_tenant = _validate_tenant_id(tenant_id)
    validated_org = _validate_org_id(org_id, validated_tenant)

    filename = file.filename or "unknown"
    suffix = Path(filename).suffix.lower()

    if suffix not in (".md", ".pdf", ".docx"):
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
            raise HTTPException(
                status_code=500,
                detail=f"Failed to save uploaded file: {e}",
            )

    corpus_dir = _get_org_corpus(validated_tenant, validated_org)

    try:
        result = ingest_document_to_corpus(
            path=tmp_path,
            target_corpus=corpus_dir,
            doc_type=doc_type,
            labels=labels,
            original_filename=filename,
        )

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
            "tenant_id": validated_tenant,
            "org_id": validated_org,
            "message": result,
        }

    except HTTPException:
        raise
    except Exception as e:
        try:
            os.unlink(tmp_path)
        except FileNotFoundError:
            pass
        raise HTTPException(
            status_code=500,
            detail=f"Ingestion failed: {e}",
        )


@router.post("/corpus/search", response_model=CorpusSearchResponse)
def tenant_corpus_search(
    req: CorpusSearchRequest,
    tenant_id: Annotated[str | None, Header(alias="X-Agemem-Tenant-ID")] = None,
    org_id: Annotated[str | None, Header(alias="X-Agemem-Org-ID")] = None,
) -> CorpusSearchResponse:
    """Search documents in the tenant+org isolated corpus."""
    validated_tenant = _validate_tenant_id(tenant_id)
    validated_org = _validate_org_id(org_id, validated_tenant)
    corpus_dir = _get_org_corpus(validated_tenant, validated_org)

    result = grep_corpus(
        pattern=req.query,
        context_lines=3,
        corpus_path=corpus_dir,
    )

    if not result or "No matches found" in result:
        return CorpusSearchResponse(results=[], total=0, query=req.query)

    lines = [line for line in result.split("\n") if line.strip()]
    snippets = lines[:req.max_results]

    search_results = [
        CorpusSearchResult(
            doc_id=f"hit-{i}",
            snippet=snippet,
            score=0.0,
        )
        for i, snippet in enumerate(snippets)
    ]

    return CorpusSearchResponse(
        results=search_results,
        total=len(search_results),
        query=req.query,
    )


@router.get("/corpus/documents", response_model=DocumentListResponse)
def tenant_corpus_list(
    tenant_id: Annotated[str | None, Header(alias="X-Agemem-Tenant-ID")] = None,
    org_id: Annotated[str | None, Header(alias="X-Agemem-Org-ID")] = None,
) -> DocumentListResponse:
    """List all documents in the tenant+org isolated corpus."""
    validated_tenant = _validate_tenant_id(tenant_id)
    validated_org = _validate_org_id(org_id, validated_tenant)
    corpus_dir = _get_org_corpus(validated_tenant, validated_org)

    import json as _json
    raw = _json.loads(list_documents(corpus_path=corpus_dir))
    docs = [
        DocumentInfo(
            doc_id=d["doc_id"],
            title=d["title"],
            type=d["type"],
            date=d.get("date") or "",
        )
        for d in raw.get("documents", [])
    ]
    return DocumentListResponse(documents=docs, count=len(docs))
