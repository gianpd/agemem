"""
api/v1/schemas.py
─────────────────
Pydantic request/response models for the V1 API.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class IngestRequest(BaseModel):
    """Request body for document ingestion."""

    path: str = Field(..., description="Absolute or relative path to the file (.md or .pdf)")
    doc_type: str = Field(default="document", description="Document type (PDF only, e.g. contract, research)")
    labels: str = Field(default="edilizia", description="NER label set for entity extraction (PDF only)")


class IngestResponse(BaseModel):
    """Response body for document ingestion."""

    success: bool
    doc_id: str | None = Field(default=None, description="Document ID assigned on success")
    message: str = Field(description="Human-readable result or error detail")


# ── Upload / Query Endpoints (per-user isolation) ───────────────────────────────


class UploadResponse(BaseModel):
    """Response body for multipart file upload."""

    success: bool
    doc_id: str | None = Field(default=None, description="Document ID assigned on success")
    filename: str = Field(description="Original filename uploaded")
    message: str = Field(description="Human-readable result or error detail")


class QueryRequest(BaseModel):
    """Request body for corpus query."""

    query: str = Field(..., min_length=1, description="Search query string")
    max_results: int = Field(default=10, ge=1, le=100, description="Maximum results to return")
    search_type: str = Field(
        default="keyword",
        description="Search type: 'keyword' (regex), 'semantic' (embedding), or 'hybrid'",
    )


class QueryResult(BaseModel):
    """A single ranked search result."""

    doc_id: str = Field(description="Document identifier")
    title: str | None = Field(default=None, description="Document title")
    snippet: str = Field(description="Relevant text snippet from the document")
    score: float = Field(default=0.0, description="Relevance score (higher = more relevant)")
    source_type: str = Field(
        default="keyword",
        description="How this result was found: 'keyword', 'semantic', or 'hybrid'",
    )


class QueryResponse(BaseModel):
    """Response body for corpus query."""

    results: list[QueryResult] = Field(default_factory=list, description="Ranked search results")
    total: int = Field(description="Total number of results found")
    query: str = Field(description="Original query string")
    search_type: str = Field(description="Search type used")


# ── Chat Endpoints (per-user Orchestrator sessions) ────────────────────────────


class ChatRequest(BaseModel):
    """Request body for orchestrator chat."""

    message: str = Field(..., min_length=1, description="User message to send to the orchestrator")
    images: list[str] = Field(
        default_factory=list,
        description="Optional base64-encoded images (data URI or raw base64). Supports JPEG, PNG, WebP, GIF.",
    )


class ToolCallDiag(BaseModel):
    """Diagnostic info for a single tool call within a turn."""

    name: str
    success: bool
    duration_ms: float
    result_preview: str | None = Field(default=None, description="First 200 chars of tool result")


class MemoryOpDiag(BaseModel):
    """Diagnostic info for a memory operation applied during a turn."""

    op: str
    detail: str | None = None


class Diagnostics(BaseModel):
    """Per-turn diagnostics returned alongside every chat response."""

    turn: int
    stm_tokens: int
    stm_utilisation: float
    stm_messages: int
    ltm_entries: int
    tool_calls: list[ToolCallDiag] = Field(default_factory=list)
    memory_ops: list[MemoryOpDiag] = Field(default_factory=list)
    learning_score: float | None = None
    latency_ms: float = 0.0


class ChatResponse(BaseModel):
    """Response body for orchestrator chat."""

    response: str
    diagnostics: Diagnostics


class StatusResponse(BaseModel):
    """Session status — whether an orchestrator exists for the user."""

    active: bool
    turn: int = 0
    stm_tokens: int = 0
    stm_utilisation: float = 0.0
    ltm_entries: int = 0


class StatsResponse(BaseModel):
    """Detailed STM stats."""

    tokens: int
    utilisation: float
    messages: int
    pinned: int
    overflow_risk: bool


class MemoryEntryResponse(BaseModel):
    """Single LTM entry for the memory listing endpoint."""

    entry_id: str
    content: str
    learning_score: float
    source_turn: int
    tags: list[str] = Field(default_factory=list)


class MemoryListResponse(BaseModel):
    """Response body for the LTM memory listing endpoint."""

    entries: list[MemoryEntryResponse]
    total: int


class DocumentInfo(BaseModel):
    """Single document in a corpus listing."""

    doc_id: str
    title: str
    type: str
    date: str = ""


class DocumentResponse(BaseModel):
    """Full document content returned by GET /api/v1/documents/{doc_id}."""

    doc_id: str = Field(description="Document identifier")
    title: str = Field(description="Document title (from frontmatter or filename)")
    doc_type: str = Field(description="Document type/category")
    doc_date: str = Field(default="", description="Document date (ISO format)")
    markdown_text: str = Field(description="Full markdown body (YAML frontmatter stripped)")


class DocumentListResponse(BaseModel):
    """Response body for the document listing endpoint."""

    documents: list[DocumentInfo]
    count: int


class ToolInfo(BaseModel):
    """Info about a single available tool."""

    name: str
    description: str


class ToolsResponse(BaseModel):
    """Response body for the tools listing endpoint."""

    tools: list[ToolInfo]


# ── Tenant LTM Search Endpoints ───────────────────────────────────────────────


class LTMSearchRequest(BaseModel):
    """Request body for tenant LTM search."""

    query: str = Field(..., min_length=1, description="Search query string")
    top_k: int = Field(default=5, ge=1, le=50, description="Maximum results to return")
    expand_query: bool = Field(default=False, description="Enable query expansion for better coverage")


class LTMSearchResult(BaseModel):
    """A single LTM search result."""

    entry_id: str = Field(description="Memory entry identifier")
    content: str = Field(description="Memory content")
    learning_score: float = Field(description="Learning score (higher = more important)")
    source_turn: int = Field(description="Turn index when this memory was stored")
    updated_at: float = Field(description="Timestamp of last update")
    access_count: int = Field(default=0, description="Number of times accessed")
    tags: list[str] = Field(default_factory=list, description="Memory tags")


class LTMSearchResponse(BaseModel):
    """Response body for tenant LTM search."""

    results: list[LTMSearchResult] = Field(default_factory=list, description="Ranked search results")
    total: int = Field(description="Total number of results found")
    query: str = Field(description="Original query string")
    search_type: str = Field(description="Search type used: 'semantic' or 'keyword'")


# ── Quick Chat Endpoints (stateless, low-latency) ──────────────────────────────


class CorpusSearchRequest(BaseModel):
    """Request body for tenant corpus search."""

    query: str = Field(..., min_length=1, description="Search query string")
    max_results: int = Field(default=10, ge=1, le=100, description="Maximum results to return")


class CorpusSearchResult(BaseModel):
    """A single corpus search result."""

    doc_id: str = Field(description="Document identifier")
    snippet: str = Field(description="Matching text snippet")
    score: float = Field(default=0.0, description="Relevance score")


class CorpusSearchResponse(BaseModel):
    """Response body for tenant corpus search."""

    results: list[CorpusSearchResult] = Field(default_factory=list)
    total: int
    query: str


class QuickContextMessage(BaseModel):
    """A single message in the client-provided context for quick chat."""

    role: str = Field(..., description="Message role: 'user' or 'assistant'")
    content: str = Field(..., min_length=1, description="Message content")


class QuickChatRequest(BaseModel):
    """Request body for stateless low-latency chat."""

    message: str = Field(..., min_length=1, description="User message")
    context: list[QuickContextMessage] = Field(
        default_factory=list,
        description="Recent conversation messages for continuity (max 10). Oldest first.",
    )
    corpus_search: bool = Field(
        default=True,
        description="Whether to search the user's corpus before generating.",
    )
    max_results: int = Field(
        default=3, ge=1, le=5, description="Corpus results to inject (1-5)."
    )
    max_tokens: int = Field(
        default=512, ge=128, le=1024, description="Max LLM output tokens."
    )
    temperature: float = Field(
        default=0.2, ge=0.0, le=1.0, description="LLM sampling temperature."
    )


class QuickSource(BaseModel):
    """A corpus snippet used to ground a quick chat response."""

    doc_id: str = Field(description="Document identifier")
    snippet: str = Field(description="Relevant text snippet")
    score: float = Field(description="Relevance score (higher = more relevant)")


class QuickChatResponse(BaseModel):
    """Response body for stateless low-latency chat."""

    response: str = Field(description="Agent reply")
    sources: list[QuickSource] = Field(
        default_factory=list,
        description="Corpus snippets used to ground the response.",
    )
    latency_ms: float = Field(description="End-to-end latency in milliseconds")


# ── Embed / Prezziari Search Endpoints ──────────────────────────────────────────


class EmbedRequest(BaseModel):
    """Request body for embedding-based prezziari search."""

    text: str = Field(..., min_length=1, description="Natural-language description to match")
    top_k: int = Field(default=3, ge=1, le=20, description="Number of results to return")
    prezziario_path: str | None = Field(
        default=None,
        description="Optional path to prezziari parquet file (defaults to PREZZIARI_PARQUET_PATH env var)",
    )


class EmbedResult(BaseModel):
    """A single prezziari match result."""

    rank: int = Field(description="Result rank (1-based)")
    index: int = Field(description="Row index in the prezziari parquet")
    tariff_code: str = Field(description="Tariff code (e.g. CAM26_A00.010.100.A)")
    description: str = Field(description="Item description")
    unit: str = Field(description="Unit of measure")
    price: float = Field(description="Unit price in euros")
    score: float = Field(description="Cosine similarity score (0-1)")
    score_pct: str = Field(description="Cosine similarity as percentage")
    is_section_header: bool = Field(default=False, description="True if this is a section header, not a priced item")


class EmbedResponse(BaseModel):
    """Response body for embedding-based prezziari search."""

    query: str = Field(description="Original query text")
    results: list[EmbedResult] = Field(default_factory=list, description="Ranked search results")
    index_size: int = Field(description="Total vectors in the FAISS index")
