# Proposal: `/api/v1/quick/chat`

A stateless, low-latency chat endpoint designed for p99 < 8s, typical response in 2–5s.

---

## Problem

The current `/chat` endpoint runs the full orchestrator turn lifecycle per request:

| Phase | What happens | Typical cost |
|---|---|---|
| Pre-turn | STM force_fit, LTM search, corpus inject, skill detection | 200–800ms |
| Main turn | Build messages, LLM call (with up to 30 tool iterations) | 2–15s+ |
| Post-turn | Learning scorer (LLM call every N turns), SystemRules, MemoryAgent review, LTM writes | 1–5s |

A single turn can range from 3s (simple Q&A, no tools) to 20s+ (tool calls + learning scorer + memory agent). This is fine for deep agent sessions but too slow for quick client interactions.

## Target

- p50 < 3s
- p99 < 8s
- Stateless — no server-side session, no STM, no LTM writes
- Client controls context (passes recent messages if needed)

## Design

### Latency budget

| Phase | Budget | How |
|---|---|---|
| Request parsing + validation | < 10ms | FastAPI overhead |
| Corpus search (keyword only) | 100–500ms | `grep_corpus` with 3 results max |
| Build prompt | < 5ms | String concatenation, no token counting |
| LLM inference | 1.5–4s | Short prompt + `max_tokens=512` cap |
| Response formatting | < 5ms | Serialize JSON |
| **Total target** | **2–5s** | |

### What we cut (and why)

| Removed | Reason |
|---|---|
| STM management | Eliminates force_fit, token counting, overflow logic |
| LTM search + retrieval | Saves 200–500ms and the embedding/semantic search path |
| LTM writes / memory agent | Saves 1–5s from learning scorer + memory agent LLM calls |
| Skill detection | Minor, but unnecessary for quick Q&A |
| Tool loop (up to 30 iterations) | Biggest latency variance source — eliminates multi-tool chains |
| Context-aware retrieval | Saves the secondary retriever overhead |
| Learning scorer | Eliminates an entire extra LLM call |
| Response handler retries | Single LLM call, no retry loop |

### What we keep

- Corpus keyword search (client-controlled via `corpus_search` flag)
- Per-user corpus isolation via `X-Agemem-User-ID`
- Single LLM call with a compact system prompt
- Optional client-managed context window

---

## Endpoint Specification

### `POST /api/v1/quick/chat`

#### Request

```json
{
  "message": "What is the termination notice period in the lease?",
  "context": [
    {"role": "user", "content": "Show me the lease agreement"},
    {"role": "assistant", "content": "I found the lease agreement. What would you like to know?"}
  ],
  "corpus_search": true,
  "max_results": 3,
  "max_tokens": 512,
  "temperature": 0.2
}
```

| Field | Type | Default | Description |
|---|---|---|---|
| `message` | `string` | **required** | User message. Min 1 char. |
| `context` | `array` | `[]` | Recent conversation messages for continuity. Max 10 entries, max ~2000 tokens total. Oldest first. |
| `corpus_search` | `boolean` | `true` | Whether to search the user's corpus before generating. Set `false` for pure chit-chat or when context is already provided. |
| `max_results` | `integer` | `3` | Corpus results to inject (1–5). Fewer = faster. |
| `max_tokens` | `integer` | `512` | Max LLM output tokens (128–1024). Lower = faster. |
| `temperature` | `float` | `0.2` | LLM sampling temperature (0.0–1.0). |

#### Headers

```
X-Agemem-User-ID: alice  (required)
```

#### Response `200`

```json
{
  "response": "The lease agreement specifies a 30-day written notice period for termination by either party (Section 8.2).",
  "sources": [
    {
      "doc_id": "lease_2024_001",
      "snippet": "Section 8.2 — Either party may terminate this agreement with 30 days written notice...",
      "score": 0.82
    }
  ],
  "latency_ms": 2840.5
}
```

| Field | Type | Description |
|---|---|---|
| `response` | `string` | Agent's reply. |
| `sources` | `array` | Corpus snippets used to ground the response. Empty if `corpus_search=false` or no matches. |
| `latency_ms` | `float` | End-to-end latency including corpus search + LLM call. |

#### Error responses

Same as existing API:

| Code | Condition |
|---|---|
| `400` | Invalid user ID, bad parameters |
| `401` | Missing `X-Agemem-User-ID` |
| `422` | Validation error (context too long, max_tokens out of range) |
| `504` | LLM call exceeded 7s timeout (the response is abandoned, not retried) |

---

## Implementation sketch

```python
# api/v1/quick_chat.py

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field
from pathlib import Path
from typing import Annotated

from tools.corpus import _keyword_search_structured, _get_corpus_path
from agents.llm_client import LLMClient

router = APIRouter(prefix="/quick/chat", tags=["quick-chat"])

QUICK_SYSTEM_PROMPT = (
    "You are a concise assistant. Answer based only on the provided context. "
    "If the answer is not in the context, say so. Keep responses under 3 sentences."
)

# Shared LLM client (no orchestrator, no tools, no memory)
_llm_client: LLMClient | None = None


def _get_llm() -> LLMClient:
    global _llm_client
    if _llm_client is None:
        from core.llm_factory import LLMClientFactory
        _llm_client = LLMClientFactory().create()
    return _llm_client


class QuickChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    context: list[dict] = Field(default_factory=list)
    corpus_search: bool = True
    max_results: int = Field(default=3, ge=1, le=5)
    max_tokens: int = Field(default=512, ge=128, le=1024)
    temperature: float = Field(default=0.2, ge=0.0, le=1.0)


class QuickSource(BaseModel):
    doc_id: str
    snippet: str
    score: float


class QuickChatResponse(BaseModel):
    response: str
    sources: list[QuickSource] = Field(default_factory=list)
    latency_ms: float


@router.post("", response_model=QuickChatResponse)
async def quick_chat(
    req: QuickChatRequest,
    user_id: Annotated[str, Header(alias="X-Agemem-User-ID")],
) -> QuickChatResponse:
    import time

    t0 = time.time()

    # 1. Corpus search (optional, keyword-only, bounded)
    sources: list[QuickSource] = []
    corpus_context = ""
    if req.corpus_search:
        corpus_path = _get_user_corpus(user_id)
        raw = _keyword_search_structured(
            query=req.message,
            corpus_path=corpus_path,
            max_results=req.max_results,
        )
        for r in raw:
            sources.append(QuickSource(
                doc_id=r["doc_id"],
                snippet=r["snippet"],
                score=r["score"],
            ))
        if sources:
            corpus_context = "\n\n".join(
                f"[{s.doc_id}] {s.snippet}" for s in sources
            )

    # 2. Build prompt
    messages = [{"role": "system", "content": QUICK_SYSTEM_PROMPT}]
    if corpus_context:
        messages.append({
            "role": "system",
            "content": f"Retrieved documents:\n{corpus_context}",
        })
    # Client-provided context (capped at 10 messages)
    for msg in req.context[:10]:
        messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": req.message})

    # 3. Single LLM call — no tools, no retry loop, hard timeout
    llm = _get_llm()
    try:
        response_text = await _llm_call_with_timeout(
            llm, messages, req.max_tokens, req.temperature, timeout_s=7.0
        )
    except TimeoutError:
        raise HTTPException(status_code=504, detail="LLM response timed out")

    elapsed_ms = (time.time() - t0) * 1000
    return QuickChatResponse(
        response=response_text,
        sources=sources,
        latency_ms=elapsed_ms,
    )
```

### Key implementation details

**Shared LLM client, no orchestrator.** The endpoint creates a single `LLMClient` instance (no `Orchestrator`, no `STMContext`, no `LTMStore`, no `MemoryAgent`). This avoids the entire memory subsystem overhead.

**Keyword-only corpus search.** Uses `_keyword_search_structured` directly — the same function the retrieval endpoint uses. No embeddings, no semantic search, no query expansion. O(n) scan over user's markdown files, bounded to 5 results max.

**Hard LLM timeout at 7s.** If the LLM doesn't respond in 7 seconds, the request fails with `504` instead of hanging. This guarantees the p99 stays under 8s even under load.

**No tool loop.** The LLM gets no tool definitions. It answers from the corpus context injected into the prompt, or says it doesn't know.

**Client-managed context.** The `context` field lets the client pass recent messages for multi-turn continuity without any server-side state. Max 10 messages to keep the prompt small.

---

## Router integration

Add to `api/v1/router.py`:

```python
from api.v1.quick_chat import router as quick_chat_router
v1_router.include_router(quick_chat_router)
```

---

## Comparison with `/chat`

| | `/chat` | `/quick/chat` |
|---|---|---|
| Session state | Server-side (STM + LTM) | None (client passes context) |
| Tool calls | Up to 30 iterations | None |
| Memory operations | Full lifecycle (promote, compress, score) | None |
| Corpus access | Via agent tools (multi-step) | Direct keyword search, 1 hop |
| Learning scorer | Every N turns | Disabled |
| System prompt | Full agent prompt (~2k tokens) | Compact (~80 tokens) |
| Max output tokens | Config default (~12k) | 512 (cap 1024) |
| LLM calls per request | 1–5+ (tools + scoring + memory) | Exactly 1 |
| Typical latency | 3–20s | 2–5s |
| p99 target | None | < 8s |
| Use case | Deep research, multi-step tasks | Quick Q&A, document lookups, chat |

---

## When to use which

Use `/quick/chat` when:
- The client needs a fast, bounded response time
- The query is a straightforward question over ingested documents
- No multi-step reasoning or tool chains are needed
- The client wants to manage its own conversation context

Use `/chat` when:
- The task requires multi-step tool use (web search → fetch → synthesize)
- The agent should learn and accumulate memory across turns
- Complex reasoning over large document sets is needed
- Latency tolerance is higher and depth matters more than speed
