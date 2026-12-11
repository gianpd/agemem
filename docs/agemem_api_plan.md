# Agemem API Plan — /chat Endpoint

## Context

Agemem's backend (Orchestrator, LTM/STM, tools, skills) is only reachable through a terminal REPL (`main.py`). There's already a FastAPI skeleton in `api/` with a single document-ingestion endpoint. This plan describes how to expose the core chat capability over HTTP so that any frontend (browser SPA, mobile app, third-party integration) can talk to agemem.

Two transport modes are needed:

- **Single-turn REST** — `POST /api/v1/chat/`. Request in, response out. Stateless from the client's perspective, but the server keeps an Orchestrator session alive behind a `session_id`.
- **WebSocket** — `WS /api/v1/chat/ws`. Persistent connection, streaming responses token-by-token. Same session semantics underneath.

Context injection (previously conceived as a separate `/context-qa` endpoint) is folded directly into chat: the client optionally sends a `context` payload alongside any message, and the Orchestrator injects it into STM before processing.

---

## What Already Exists

| Piece | Location | Status |
|-------|----------|--------|
| FastAPI app factory | `api/app.py` | Working. CORS, health check, mounts `v1_router`. |
| V1 router | `api/v1/router.py` | Aggregates sub-routers. Only `documents` today. |
| Pydantic schemas | `api/v1/schemas.py` | Only `IngestRequest` / `IngestResponse`. |
| Doc ingestion endpoint | `api/v1/documents.py` | Working. |
| Orchestrator | `agents/orchestrator.py` | `chat(user_input) → str`. Stateful, owns STM+LTM. |
| Orchestrator factory | `core/factory.py` | `OrchestratorFactory.build()` creates a fully wired instance with tools, LLM clients, persistence. |
| LLM client | `agents/llm_client.py` | OpenAI-compatible. Supports tool calling. |
| Response handler | `agents/response_handler.py` | Retries, validation, JSON recovery. |
| Tools | `tools/web_tools.py`, `tools/corpus.py` | MCP uwot search, fetch_url, write_file, corpus search/read, browser. All registered via factory. |
| Skills system | `skills/manager.py`, `skills/loader.py` | Auto-detects skills from corpus. |
| Prompt system | `prompts/registry.py`, `prompts/prompts/main-system.md` | Versioned, reloadable. |
| Dependencies | `pyproject.toml` | FastAPI + uvicorn already listed. `python-dotenv`, `openai`, `httpx` all present. |

---

## New Components

### 1. Session Manager — `api/session.py`

The Orchestrator is stateful. STM accumulates messages across turns. Each logical user session needs its own Orchestrator instance with its own STM/LTM persistence directory.

```python
class SessionManager:
    """Creates and recycles per-session Orchestrator instances."""

    def get_or_create(self, session_id: str) -> Orchestrator:
        """
        Return an existing Orchestrator for session_id,
        or create one with an isolated persist_dir.
        """

    def cleanup_idle(self, max_idle_seconds: int = 1800) -> int:
        """
        Remove sessions idle beyond the threshold.
        Called periodically (e.g., every 5 minutes).
        """

    def destroy(self, session_id: str) -> bool:
        """Explicitly tear down a session and its persisted data."""
```

Key design decisions:

- **Persist dir per session:** `sessions/{session_id}/` under the base `PERSIST_DIR`. This keeps LTM/STM isolated between users and makes cleanup trivial (delete the directory).
- **Lazy creation:** No upfront cost. The Orchestrator is built on first message.
- **Idle cleanup:** Background task via FastAPI's lifespan. Uses `last_activity` timestamp stored alongside each session.
- **Thread safety:** A `threading.Lock` around the session dict. FastAPI runs async, but the Orchestrator's `chat()` is synchronous, so each call needs to be offloaded to a thread pool (see transport layer below).

Storage shape:

```python
@dataclass
class SessionEntry:
    orchestrator: Orchestrator
    persist_dir: Path
    created_at: datetime
    last_activity: datetime
```

Session IDs are client-generated UUIDs. No auth for now (local-first). The manager is a singleton instantiated once in `app.py` lifespan.

---

### 2. Request / Response Schemas — `api/v1/schemas.py`

Add to the existing file:

```python
class ChatRequest(BaseModel):
    """Single-turn chat request."""
    session_id: str = Field(..., description="Client-generated session identifier (UUID)")
    message: str = Field(..., min_length=1, description="User message")
    context: str | None = Field(
        default=None,
        description=(
            "Optional context to inject before processing. "
            "Can be text, JSON rows, document excerpts — anything the LLM should "
            "consider alongside its existing knowledge for this turn."
        ),
    )

class ToolCallInfo(BaseModel):
    """Summary of one tool invocation during the turn."""
    name: str
    arguments: dict
    success: bool
    duration_ms: float
    result_preview: str  # First ~200 chars

class ChatResponse(BaseModel):
    """Response from a single chat turn."""
    session_id: str
    response: str
    tool_calls: list[ToolCallInfo] = Field(default_factory=list)
    stm_tokens: int = Field(description="Current STM token count")
    stm_utilisation: float = Field(description="STM usage ratio (0.0 - 1.0)")
    ltm_entries: int = Field(description="Number of LTM entries in this session")
    turn_index: int

class ChatMessage(BaseModel):
    """A single message in the WebSocket stream."""
    type: Literal["token", "tool_start", "tool_end", "done", "error"]
    # For type="token": partial response text
    content: str | None = None
    # For type="tool_start" / "tool_end": tool info
    tool_name: str | None = None
    # For type="done": full metadata
    metadata: ChatResponse | None = None
```

---

### 3. Chat Endpoint (REST) — `api/v1/chat.py`

```python
router = APIRouter(prefix="/chat", tags=["chat"])

@router.post("/", response_model=ChatResponse)
async def chat(req: ChatRequest, manager: SessionManager = Depends(get_session_manager)):
    """Process one chat turn. Creates session on first use."""
    ...
```

Flow:

1. `manager.get_or_create(req.session_id)` → Orchestrator
2. If `req.context` is provided, inject it into STM as a system message:

```python
if req.context:
    orch._stm.add_message(
        role="system",
        content=f"[PROVIDED CONTEXT]\n{req.context}",
        relevance_score=0.9,
        is_pinned=False,
    )
```

3. Run `orch.chat(req.message)` in a thread pool (it's synchronous):

```python
response = await asyncio.to_thread(orch.chat, req.message)
```

4. Extract trace data from `orch.last_trace()` (tool calls, STM stats, LTM count)
5. Return `ChatResponse`

Error handling:
- If Orchestrator creation fails → 503 with error detail
- If `chat()` raises → 500 with truncated error. Session is kept alive (may be transient).
- Invalid request (empty message) → 422 (handled by Pydantic)

---

### 4. Chat Endpoint (WebSocket) — same file `api/v1/chat.py`

```python
@router.websocket("/ws")
async def chat_ws(websocket: WebSocket, manager: SessionManager = Depends(get_session_manager)):
    ...
```

Protocol:

```
Client connects → WS /api/v1/chat/ws?session_id=abc123

Client sends JSON messages:
    { "message": "...", "context": "..." }   # context optional, only on first or any message

Server sends back a stream of ChatMessage frames:
    { "type": "token", "content": "The" }
    { "type": "token", "content": " answer" }
    { "type": "token", "content": " is..." }
    { "type": "tool_start", "tool_name": "mcp__uwot__search_web" }
    { "type": "tool_end", "tool_name": "mcp__uwot__search_web" }
    ...
    { "type": "done", "metadata": { full ChatResponse object } }
```

Streaming implementation:

The current `Orchestrator.chat()` returns a complete string, not a stream. There are two approaches:

**Option A — Token-emitting wrapper (recommended for v1):**
Run `orch.chat()` in a thread. The Orchestrator internally calls the LLM, which returns the full response. We can't stream tokens without modifying the LLM client. For v1, we send the complete response as a single `"done"` frame. Tool calls are detectable from the trace. This is honest about what's happening and requires zero changes to the Orchestrator.

**Option B — True streaming (future):**
Modify `LLMClient` and `ResponseHandler` to yield tokens via an async generator. This requires changes deep in the stack and is not part of this plan.

For v1, the WebSocket still has advantages over REST:
- Connection persistence (no HTTP overhead per turn)
- Future-proof: drop-in true streaming later
- Cleaner multi-turn UX for the frontend

Implementation:

```python
@router.websocket("/ws")
async def chat_ws(websocket: WebSocket, ...):
    await websocket.accept()
    session_id = websocket.query_params.get("session_id", str(uuid4()))
    orch = manager.get_or_create(session_id)

    try:
        while True:
            data = await websocket.receive_json()
            message = data.get("message", "").strip()
            if not message:
                await websocket.send_json({"type": "error", "content": "Empty message"})
                continue

            context = data.get("context")
            if context:
                # Inject context
                orch._stm.add_message(
                    role="system",
                    content=f"[PROVIDED CONTEXT]\n{context}",
                    relevance_score=0.9,
                    is_pinned=False,
                )

            # Run in thread pool
            response = await asyncio.to_thread(orch.chat, message)

            # Send response as single "done" frame (v1)
            trace = orch.last_trace()
            chat_response = _build_chat_response(session_id, response, orch, trace)
            await websocket.send_json({
                "type": "done",
                "content": response,
                "metadata": chat_response.model_dump(),
            })

    except WebSocketDisconnect:
        pass  # Session stays alive for reconnect
    except Exception as e:
        await websocket.send_json({"type": "error", "content": str(e)[:500]})
```

---

### 5. Context Injection — How It Works

Both REST and WebSocket accept an optional `context` field. This is not a separate endpoint — it's just a parameter on any chat message.

What happens when context is sent:

1. The context string is injected into STM as a `system` message tagged `[PROVIDED CONTEXT]`
2. It has high relevance (0.9) so it survives filtering
3. It's **not pinned** — it will eventually age out of STM as the conversation grows
4. The MemoryAgent may promote key facts from it into LTM if the learning scorer deems them important

This means a client can:

- Send database rows as JSON text on the first message → LLM uses them for the whole session
- Send a document excerpt with each question → LLM answers based on that specific excerpt
- Send nothing → LLM works with its corpus, LTM, and general knowledge (normal mode)

The context field accepts free-form text. The client is responsible for formatting it clearly (JSON rows, markdown tables, plain text, etc.). The LLM is smart enough to interpret the format.

---

### 6. Session Cleanup — Background Task

Registered in `app.py` lifespan:

```python
@asynccontextmanager
async def lifespan(app: FastAPI):
    manager = SessionManager()
    app.state.session_manager = manager

    # Start cleanup task
    async def cleanup_loop():
        while True:
            await asyncio.sleep(300)  # Every 5 minutes
            removed = manager.cleanup_idle(max_idle_seconds=1800)  # 30 min idle
            if removed:
                logger.info(f"Cleaned up {removed} idle sessions")

    task = asyncio.create_task(cleanup_loop())
    yield
    task.cancel()
    # Persist all active sessions on shutdown
    for sid in manager.active_session_ids():
        manager.get_or_create(sid)._persist_stm()
```

---

### 7. Wiring — `api/v1/router.py` and `api/app.py`

**router.py** — add the chat router:

```python
from api.v1.chat import router as chat_router

v1_router = APIRouter()
v1_router.include_router(documents_router)
v1_router.include_router(chat_router)  # NEW
```

**app.py** — add lifespan, expose session manager via dependency:

```python
from contextlib import asynccontextmanager

def get_session_manager(request: Request) -> SessionManager:
    return request.app.state.session_manager
```

---

## Files Summary

### New Files
| File | Lines (est.) | Purpose |
|------|------|---------|
| `api/session.py` | ~80 | Session manager: create/destroy/cleanup Orchestrator instances |
| `api/v1/chat.py` | ~120 | REST + WebSocket chat endpoints |

### Modified Files
| File | Change |
|------|--------|
| `api/v1/schemas.py` | Add `ChatRequest`, `ChatResponse`, `ChatMessage`, `ToolCallInfo` |
| `api/v1/router.py` | Import and include `chat_router` |
| `api/app.py` | Add lifespan for session manager, background cleanup, dependency |

### No Changes Needed
| File | Why |
|------|-----|
| `agents/orchestrator.py` | `chat()` already does everything we need |
| `core/factory.py` | `OrchestratorFactory.build()` creates instances perfectly |
| `tools/*` | All tools are already registered by the factory |
| `skills/*` | Skill detection works automatically |
| `prompts/*` | Prompt system works automatically |
| `pyproject.toml` | No new dependencies needed (FastAPI + uvicorn already listed) |

---

## Verification

```bash
# 1. Start the server
uvicorn api.app:app --reload

# 2. Health check
curl http://localhost:8000/health

# 3. Single-turn REST (no context)
curl -X POST http://localhost:8000/api/v1/chat/ \
  -H 'Content-Type: application/json' \
  -d '{"session_id":"test-1","message":"What are the key thresholds for D.Lgs. 36/2023?"}'

# 4. Single-turn REST (with context injection)
curl -X POST http://localhost:8000/api/v1/chat/ \
  -H 'Content-Type: application/json' \
  -d '{
    "session_id":"test-2",
    "message":"Is this steel price competitive for Lombardia?",
    "context":"Materiale: Acciaio tondo nervato B450C, Prezzo: 920 EUR/ton, Data: marzo 2026, Fornitore: Italcementi, Regione: Lombardia"
  }'

# 5. Multi-turn conversation (same session, context persists in STM)
curl -X POST http://localhost:8000/api/v1/chat/ \
  -H 'Content-Type: application/json' \
  -d '{"session_id":"test-2","message":"What about concrete readymix in the same region?"}'

# 6. WebSocket (using wscat or similar)
wscat -c 'ws://localhost:8000/api/v1/chat/ws?session_id=test-ws'
> {"message":"Explain the soglia di anomalia under Art.54"}
< {"type":"done","content":"...","metadata":{...}}

# 7. Existing tests still pass
python -m unittest test_agemem -v
```
