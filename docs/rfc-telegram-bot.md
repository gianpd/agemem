# RFC: Telegram Bot Integration for AgeMem

**Status:** Draft  
**Date:** 2026-05-16  
**Author:** System  
**Target:** v0.2.0

---

## 1. Problem Statement

AgeMem currently exposes its inference-only, privacy-first memory system exclusively
through a REPL (`main.py`) and a FastAPI REST server (`api/app.py`). There is no
Telegram bot integration, which means users cannot interact with AgeMem naturally
from mobile devices or messaging-first workflows.

The chat API endpoint (`POST /api/v1/chat`) is fully functional — it does per-user
orchestrator session management, STM/LTM retrieval, tool execution, post-turn memory
triggers, and returns full diagnostics. A Telegram bot should consume this endpoint
**as-is** rather than duplicate the orchestrator lifecycle.

Additional challenges for Telegram:
- The orchestrator's `chat()` is synchronous and can take **30+ seconds** during
  complex multi-turn tool loops. Telegram webhooks time out at ~30s.
- No streaming endpoint exists. The current API returns the full response text
  only after all tool calls and post-turn processing complete.
- Telegram message length limit is 4096 UTF-8 characters.

---

## 2. Proposed Solution

### 2.1 Architecture Overview

```
┌──────────────────────────────────────────────────────────────────┐
│                        Telegram Cloud                             │
│  ┌─────────┐    ┌─────────┐    ┌─────────┐                       │
│  │ User A  │    │ User B  │    │ User C  │     ...               │
│  └────┬────┘    └────┬────┘    └────┬────┘                       │
│       │  long-poll    │             │                             │
│       │  or webhook   │             │                             │
└───────┼───────────────┼─────────────┼────────────────────────────┘
        │               │             │
        ▼               ▼             ▼
┌───────────────────────────────────────────────────────────────────┐
│                     telegram/bot.py                                │
│  ┌───────────────────────────────────────────────────────────────┐│
│  │  python-telegram-bot Application                              ││
│  │                                                               ││
│  │  /start, /help, /clear, /forget, /memory, /stats handlers     ││
│  │  text handler  → POST /api/v1/chat (with message)             ││
│  │  photo handler → POST /api/v1/chat (with message + images)    ││
│  │  typing-indicator loop: sendChatAction every 5s               ││
│  │  streaming response: listen to SSE, edit message live         ││
│  │  long-response splitter: break >4096 chars into chunks        ││
│  └───────────────────────────────────────────────────────────────┘│
│        │                                                          │
│        │  HTTP (localhost:8010)                                    │
│        ▼                                                          │
│  ┌───────────────────────────────────────────────────────────────┐│
│  │                     api/app.py (FastAPI)                       ││
│  │                                                               ││
│  │  POST /api/v1/chat           ← existing, synchronous          ││
│  │  POST /api/v1/chat/stream    ← NEW, SSE streaming endpoint    ││
│  │  GET  /api/v1/chat/status    ← existing                       ││
│  │  POST /api/v1/chat/clear     ← existing                       ││
│  │  POST /api/v1/chat/forget    ← existing                       ││
│  │  GET  /api/v1/chat/memory    ← existing                       ││
│  │  GET  /api/v1/chat/stats     ← existing                       ││
│  │  GET  /api/v1/chat/tools     ← existing                       ││
│  └───────────────────────────────────────────────────────────────┘│
│        │                                                          │
│        ▼                                                          │
│  ┌───────────────────────────────────────────────────────────────┐│
│  │              agents/orchestrator.py                            ││
│  │                                                               ││
│  │  chat(user_input, images)  ← existing, synchronous            ││
│  │  chat_stream(user_input, images) → Generator[str]  ← NEW      ││
│  │    yields:                                                    ││
│  │      {"type": "thinking", "data": None}                       ││
│  │      {"type": "tool_start", "data": {"name": "web_search"}}   ││
│  │      {"type": "tool_result", "data": {"name": "...", ...}}    ││
│  │      {"type": "token", "data": "Hello"}                       ││
│  │      {"type": "done", "data": {"response": "...", "diag": ..}}││
│  └───────────────────────────────────────────────────────────────┘│
└───────────────────────────────────────────────────────────────────┘
```

### 2.2 Design Decisions

| Decision | Rationale |
|----------|-----------|
| **REST API approach** (not embedded orchestrator) | Leverages existing LRU registry, tenant isolation, and tool execution. Zero code duplication. |
| **SSE for streaming** | Server-Sent Events is native to FastAPI (`StreamingResponse`), simpler than WebSockets, supported by `httpx` on the client side. |
| **`chat_stream()` as new method** | The existing `chat()` is battle-tested. A new generator-based method adds streaming without touching the synchronous code path. |
| **Typing indicator loop** | `sendChatAction` must be renewed every 5s per Telegram API. A background asyncio task refreshes it while the orchestration runs. |
| **Polling, not webhooks** (default) | Simpler to deploy. Webhooks require a public HTTPS URL. Polling works locally. Both modes supported via config. |

---

## 3. Detailed Design

### 3.1 SSE Streaming Endpoint — `POST /api/v1/chat/stream`

#### 3.1.1 Why SSE is Needed

The current `POST /api/v1/chat` is a blocking endpoint:
1. It runs the full turn lifecycle (STM overflow guard → LTM retrieval → tool loop → post-turn processing)
2. It returns the complete response text + diagnostics in a single JSON body
3. Total latency can exceed 30 seconds when multiple tool calls are involved

For Telegram:
- Webhooks time out at ~30s (Telegram will retry, causing duplicate processing)
- Users want to see partial responses streaming in (better UX)
- The bot needs to know when tool calls start/stop for status messages

#### 3.1.2 SSE Event Types

```
event: thinking
data: {}

event: tool_start
data: {"name": "web_search", "arguments": {"query": "Python 3.13 release date"}}

event: tool_result
data: {"name": "web_search", "success": true, "duration_ms": 845.2, "result_preview": "Python 3.13 was released..."}

event: token
data: "Python"

event: token
data: " "

event: token
data: "3.13"

...

event: done
data: {"response": "Python 3.13 was released on...", "turn": 5, "stm_tokens": 3200, "stm_utilisation": 0.53, "ltm_entries": 12, "learning_score": 0.72, "latency_ms": 12345.6}
```

| Event | Trigger | TG Bot Action |
|-------|---------|---------------|
| `thinking` | Orchestration started, LLM call in progress | Show "Thinking..." status |
| `tool_start` | A tool is about to be executed | Show "🔧 Running {name}..." |
| `tool_result` | Tool completed | Show brief result (or skip for typing) |
| `token` | LLM response token (streaming from LLM) | Append to in-progress message, edit live |
| `done` | Full turn complete with diagnostics | Finalize message, show diagnostics if requested |
| `error` | Something failed | Show error message to user |

#### 3.1.3 Implementation: Orchestrator `chat_stream()`

New method on `Orchestrator` that is a generator yielding SSE dicts:

```python
def chat_stream(self, user_input: str, images: Optional[list[str]] = None) -> Generator[dict, None, None]:
    """
    Streaming variant of chat(). Yields SSE event dicts as the turn progresses.
    
    Yields:
        {"type": "thinking", "data": None}
        {"type": "tool_start", "data": {"name": str, "arguments": dict}}
        {"type": "tool_result", "data": {...}}
        {"type": "token", "data": str}
        {"type": "done", "data": {"response": str, "turn": int, ...}}
        {"type": "error", "data": {"message": str}}
    """
```

Key differences from `chat()`:
1. Pre-turn processing (overflow guard, LTM retrieval, skill injection) same as synchronous path
2. LLM calls use **streaming mode**: `self._llm.chat_stream(...)` which sets `stream=True` on the OpenAI client and yields tokens
3. Tool calls are yielded as `tool_start`/`tool_result` events
4. Post-turn processing still runs in background daemon thread (unchanged)
5. Final `done` event includes the same `Diagnostics` as the synchronous endpoint

#### 3.1.4 LLM Client Streaming Support

New method on `LLMClient`:

```python
def chat_stream(
    self,
    messages: list[dict],
    model: Optional[str] = None,
    max_tokens: int = 1024,
    temperature: Optional[float] = None,
    tools: Optional[list[dict]] = None,
    timeout: float = 300.0,
) -> Generator[Union[str, ToolCallResponse, TextToolCallResponse], None, None]:
    """
    Streaming chat completion. Yields:
    - str chunks for text tokens
    - ToolCallResponse when a tool call is detected
    - TextToolCallResponse for text-based tool calls
    """
```

This wraps `openai.OpenAI().chat.completions.create(stream=True, ...)` and yields tokens. When a tool call is detected (the API returns it in the streamed response), it raises like the synchronous version.

#### 3.1.5 FastAPI SSE Endpoint

```python
@router.post("/stream")
async def chat_stream(req: ChatRequest, user_id: ...):
    """Streaming chat via Server-Sent Events."""
    orch = _get_orchestrator(user_id)

    async def event_generator():
        loop = asyncio.get_running_loop()
        # Run orchestration in thread, collect events via queue
        queue = asyncio.Queue()

        def run():
            try:
                for event in orch.chat_stream(req.message, req.images):
                    asyncio.run_coroutine_threadsafe(queue.put(event), loop)
            except Exception as e:
                asyncio.run_coroutine_threadsafe(
                    queue.put({"type": "error", "data": {"message": str(e)}}), loop
                )

        executor = ThreadPoolExecutor(max_workers=1)
        executor.submit(run)

        while True:
            event = await queue.get()
            event_type = event["type"]
            data = json.dumps(event.get("data"))
            yield f"event: {event_type}\ndata: {data}\n\n"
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
```

### 3.2 Telegram Bot — `telegram/bot.py`

#### 3.2.1 Dependencies

Add to `pyproject.toml`:
```toml
dependencies = [
    ...
    "python-telegram-bot[job-queue]>=22.0",   # PTB v22.7 current; async since v20; job-queue extra for APScheduler typing loop
    "httpx>=0.27.0",                           # Required by PTB v22; already present
]
```

Library choice rationale: `python-telegram-bot` (29K+ GitHub stars, v22.7 as of 2026-05)
dominates the Python Telegram bot ecosystem. It requires only `httpx` as a mandatory
dependency (vs aiogram's aiohttp + pydantic + 4 more). The `[job-queue]` extra pulls in
`APScheduler` for the typing indicator renewal loop (every 4.5s via `JobQueue`).
Fully async since v20.0, production-proven, and listed on Telegram's official
[Bot API Library Examples](https://core.telegram.org/bots/samples).

#### 3.2.2 Configuration

Environment variables:
```bash
TELEGRAM_BOT_TOKEN=123456:ABC-DEF1234ghIkl-zyx57W2v1u123ew11   # from @BotFather
TELEGRAM_MODE=polling                                             # "polling" or "webhook"
TELEGRAM_WEBHOOK_URL=https://example.com/telegram/webhook         # only for webhook mode
TELEGRAM_WEBHOOK_PORT=8443                                        # only for webhook mode
AGEMEM_API_BASE=http://localhost:8010/api/v1                      # API server URL
```

#### 3.2.3 Message Handler Flow

```
User sends message
    │
    ▼
TextHandler / PhotoHandler
    │
    ├── Extract: chat_id → user_id = f"tg_{chat_id}"
    ├── Extract: text (caption for photos)
    ├── Extract: images (base64 JPEG from photo downloads)
    │
    ▼
TypingIndicator.start(chat_id)
    │  (asyncio.Task that sends sendChatAction every 4.5s)
    │
    ▼
POST /api/v1/chat/stream  (with httpx streaming client)
    │
    ├── Parse SSE events
    ├── On "token": accumulate text, edit_message_text every 500ms or on punctuation
    ├── On "tool_start": edit message to show "🔧 Running {name}..."
    ├── On "done": finalize message, stop typing indicator
    ├── On "error": show error, stop typing indicator
    │
    ▼
TypingIndicator.stop(chat_id)
    │
    ▼
If response > 4096 chars: split into chunks, send as separate messages
```

#### 3.2.4 Typing Indicator Loop

```python
class TypingIndicator:
    """Manages the Telegram 'typing...' action with periodic refresh."""

    def __init__(self, bot: "telegram.Bot"):
        self._bot = bot
        self._tasks: dict[int, asyncio.Task] = {}

    async def _keep_typing(self, chat_id: int):
        """Renew typing indicator every 4.5 seconds (< Telegram 5s expiry)."""
        while True:
            await self._bot.send_chat_action(chat_id=chat_id, action="typing")
            await asyncio.sleep(4.5)

    def start(self, chat_id: int):
        if chat_id not in self._tasks:
            self._tasks[chat_id] = asyncio.create_task(self._keep_typing(chat_id))

    def stop(self, chat_id: int):
        task = self._tasks.pop(chat_id, None)
        if task:
            task.cancel()
```

#### 3.2.5 Long Message Splitting

```python
TELEGRAM_MAX_MESSAGE_LENGTH = 4096

def split_long_message(text: str, max_len: int = TELEGRAM_MAX_MESSAGE_LENGTH) -> list[str]:
    """Split text at paragraph/sentence boundaries, falling back to word boundaries."""
    if len(text) <= max_len:
        return [text]

    chunks = []
    while len(text) > max_len:
        # Prefer paragraph break
        split_at = text.rfind("\n\n", 0, max_len)
        if split_at == -1 or split_at < max_len // 2:
            # Fall back to sentence break
            split_at = max(
                text.rfind(". ", 0, max_len),
                text.rfind("! ", 0, max_len),
                text.rfind("? ", 0, max_len),
                text.rfind("\n", 0, max_len),
            )
        if split_at == -1 or split_at < max_len // 3:
            # Last resort: word boundary
            split_at = text.rfind(" ", 0, max_len)
        if split_at == -1:
            split_at = max_len

        chunks.append(text[: split_at + 1].strip())
        text = text[split_at + 1 :].strip()
    if text:
        chunks.append(text)
    return chunks
```

#### 3.2.6 Command Handlers

| Command | API Call | Description |
|---------|----------|-------------|
| `/start` | — | Welcome message: "I'm AgeMem, an AI assistant with long-term memory. Just chat with me!" |
| `/help` | — | List available commands and basic usage |
| `/clear` | `POST /api/v1/chat/clear` + `X-Agemem-User-ID` | Reset STM context. Reply: "Short-term memory cleared. I still remember our past conversations." |
| `/forget` | `POST /api/v1/chat/forget` + `X-Agemem-User-ID` | Wipe LTM. Reply: "All memories erased. Starting fresh." |
| `/memory` | `GET /api/v1/chat/memory` + `X-Agemem-User-ID` | List LTM entries (truncated to first 5, with count). Reply as formatted message. |
| `/stats` | `GET /api/v1/chat/stats` + `X-Agemem-User-ID` | Show STM stats (tokens, utilisation, messages, pinned). Reply as formatted message. |
| `/tools` | `GET /api/v1/chat/tools` + `X-Agemem-User-ID` | List available tools. |

#### 3.2.7 User Isolation

Each Telegram user gets an isolated orchestrator. The `chat_id` is an Integer that uniquely identifies the user+bot pair.

```python
def tg_user_id(chat_id: int) -> str:
    """Map Telegram chat_id to Agemem user_id."""
    return f"tg_{chat_id}"
```

This maps to `agent_memory/users/tg_123456789/` on disk, giving each Telegram user their own LTM and STM persistence.

#### 3.2.8 Photo Handling

When a user sends a photo:
1. Download the highest-resolution version via `file.download_to_memory()`
2. Encode as base64 JPEG
3. Pass as `images=[base64_str]` to `orch.chat(text, images)`

```python
async def handle_photo(update, context):
    photo = update.message.photo[-1]  # Highest resolution
    file = await context.bot.get_file(photo.file_id)
    img_bytes = await file.download_as_bytearray()
    img_b64 = base64.b64encode(img_bytes).decode("utf-8")

    caption = update.message.caption or "Describe this image"

    user_id = tg_user_id(update.effective_chat.id)
    # Send to API with images
    ...
```

### 3.3 DB Schema / Storage

No new database tables. The existing per-user storage is used:

```
agent_memory/
  users/
    tg_123456789/          # Telegram user's isolated storage
      ltm_store.json        # Long-term memory entries
      stm_context.json      # Short-term memory context
      ltm_semantic.db       # Vector index (if semantic search enabled)
```

### 3.4 Security Considerations

| Concern | Mitigation |
|---------|-----------|
| Bot token leak | Loaded from environment variable only, never logged |
| Unauthorized access | Telegram's built-in auth — only the bot owner and authorized users can message the bot (configurable via `allowed_user_ids`) |
| Rate limiting | `python-telegram-bot` handles flood control internally. API server's LRU registry caps at 50 concurrent users. |
| Long-running chats | SSE endpoint ensures HTTP connections don't hang indefinitely. Telegram's `sendChatAction` keeps the connection alive. |
| User isolation | `chat_id` is globally unique and maps 1:1 to Agemem `user_id`. No cross-user data leakage. |

### 3.5 Error Handling

| Scenario | Handling |
|----------|----------|
| API server not running | Bot responds: "⚠️ The AgeMem server is not available right now. Please try again in a moment." |
| Orchestration timeout (>120s) | SSE sends `error` event; bot shows: "⏰ The request took too long. Please try again with a simpler query." |
| LLM returns empty response | SSE sends `done` with empty response; bot shows: "I couldn't generate a response. Could you rephrase?" |
| Tool execution failure | Logged; SSE sends `tool_result` with `success: false`; orchestration continues with next step |
| Telegram API error (e.g., blocked by user) | Caught by PTB error handler; logged; no retry |
| Message > 4096 chars | Split into chunks automatically; send as separate messages |
| Image too large (>20MB) | Telegram's own limit (20MB/file). Bot responds with explanation. |

### 3.6 Rate Limiting

| Limit | Value | Source |
|-------|-------|--------|
| Messages per second per chat | 1 (burst: 3) | Telegram API limit |
| Orchestrator LRU registry | 50 concurrent users | Existing `_MAX_USERS` in `chat.py` |
| SSE stream timeout | 120s | Configurable; closes connection gracefully |
| Typing indicator renewal | Every 4.5s | Telegram's 5s expiry |

---

## 4. File Changes Checklist

### New Files

| File | Purpose |
|------|---------|
| `telegram/__init__.py` | Package marker |
| `telegram/bot.py` | Main bot application (~400 lines) |
| `telegram/handlers.py` | Command and message handlers (~250 lines) |
| `telegram/streaming.py` | SSE client + typing indicator loop (~150 lines) |
| `api/v1/chat_stream.py` | SSE streaming endpoint (~120 lines) |

### Modified Files

| File | Change |
|------|--------|
| `pyproject.toml` | Add `python-telegram-bot[job-queue]>=22.0` dependency; add `agemem-tgbot` script entry |
| `agents/orchestrator.py` | Add `chat_stream()` generator method (~150 lines added) |
| `agents/llm_client.py` | Add `chat_stream()` streaming method (~80 lines added) |
| `api/v1/router.py` | Include `chat_stream` router |
| `api/v1/schemas.py` | Add `StreamEvent` model (unless using plain dicts) |
| `config.yaml` | Add `telegram:` config section |

---

## 5. Implementation Plan

### Phase 1: Foundation (enables streaming for all clients)

1. **LLM Client streaming** — `LLMClient.chat_stream()`
   - Wrap `openai.chat.completions.create(stream=True)`
   - Handle tool call detection in streaming mode
   - Handle text-based tool calls in streaming mode
   - Tests: emit tokens, detect tool calls mid-stream

2. **Orchestrator streaming** — `Orchestrator.chat_stream()`
   - Clone `chat()` but yield SSE dicts instead of returning string
   - Pre-turn: same as `chat()` (overflow guard, LTM retrieval, skill injection) — yield `thinking`
   - Tool loop: yield `tool_start`, `tool_result` for each tool
   - LLM call: use `LLMClient.chat_stream()`, yield `token` events
   - Post-turn: still background thread (unchanged)
   - Yield `done` with full diagnostics
   - Tests: verify all event types emitted in order

3. **SSE endpoint** — `POST /api/v1/chat/stream`
   - FastAPI `StreamingResponse` with `text/event-stream`
   - Run `chat_stream()` in thread, bridge to asyncio queue
   - Tests: verify SSE event format, timeout behavior

### Phase 2: Telegram Bot

4. **Telegram bot scaffolding** — `telegram/bot.py`
   - `python-telegram-bot` Application setup
   - /start, /help command handlers
   - User ID mapping (`tg_{chat_id}`)
   - Environment config loading

5. **Message handlers** — `telegram/handlers.py`
   - Text handler → SSE stream consumer
   - Photo handler → base64 encode + SSE stream consumer
   - /clear, /forget, /memory, /stats command handlers
   - Error handler (API unavailable, timeouts)

6. **Typing + streaming** — `telegram/streaming.py`
   - `TypingIndicator` class with periodic refresh
   - SSE client using `httpx.stream()`
   - Live message editing with token accumulation
   - Long message splitting

### Phase 3: Polish

7. **Webhook mode support** (optional, config-driven)
8. **Allowed users list** (optional, security)
9. **/tools command + inline keyboard** (optional, nice-to-have)
10. **Integration tests** with mock Telegram API + mock Agemem API

---

## 6. Acceptance Criteria

| # | Criterion | Verification |
|---|-----------|-------------|
| AC-1 | User sends text to TG bot → gets orchestrated response from AgeMem | Send "What's the capital of France?" → bot replies with Paris (or contextual response) |
| AC-2 | TG user gets isolated LTM/STM | User A's memories don't appear in User B's `/memory` listing |
| AC-3 | TG user's STM/LTM persists across bot restarts | Send 3 messages, restart bot, `/memory` shows entries |
| AC-4 | Typing indicator shows during long orchestration | Send query that triggers web_search → "typing..." visible in TG client |
| AC-5 | Response streams token-by-token | Response text appears incrementally as tokens arrive |
| AC-6 | Commands work: `/clear`, `/forget`, `/memory`, `/stats` | Each command returns correct response |
| AC-7 | Photo with caption triggers vision-aware chat | Send photo → bot describes it (if model supports vision) |
| AC-8 | Long responses (>4096 chars) split into multiple messages | Send "write a 5000-word essay" → multiple TG messages, each <4096 chars |
| AC-9 | API server down → graceful error message | Stop API server, send message → "server not available" |
| AC-10 | Orchestration >120s → graceful timeout | Force slow tool, wait >120s → timeout message, no hang |
| AC-11 | Multiple TG users concurrently → no cross-talk | 10 users send messages simultaneously → each gets isolated responses |
| AC-12 | Existing `/api/v1/chat` endpoint unchanged | HTTP REPL and UI still work identically |

---

## 7. Open Questions

1. **Fallback to non-streaming?** Should the bot fall back to `POST /api/v1/chat` (synchronous) if streaming fails? Proposed: yes, with a config flag `TELEGRAM_STREAMING_ENABLED=true`.

2. **Tool call visibility in TG?** Should the bot show which tools are running? Proposed: yes for the first tool call ("🔧 Searching the web..."), then revert to typing indicator to avoid message spam.

3. **Inline mode?** Should the bot support Telegram inline queries (`@agemem_bot query`)? Proposed: out of scope for v0.2.0, revisit later.

4. **Group chat support?** Should the bot work in group chats? Proposed: risky because LTM would mix multiple users' context. Limit to private chats initially. If enabled, use `chat_id` + `user_id` for isolation.

5. **Message editing?** If a user edits a message in Telegram, should the bot reprocess? Proposed: out of scope for v0.2.0. Telegram edit events are unreliable for this use case.

---

## 8. References

- [Telegram Bot API](https://core.telegram.org/bots/api)
- [python-telegram-bot v22 docs](https://docs.python-telegram-bot.org/en/stable/)
- [FastAPI SSE / StreamingResponse](https://fastapi.tiangolo.com/advanced/custom-response/#streamingresponse)
- [OpenAI Streaming API](https://platform.openai.com/docs/api-reference/streaming)
- AgeMem API: `api/v1/chat.py` — existing synchronous endpoint
- AgeMem Orchestrator: `agents/orchestrator.py` — `chat()` method
- AgeMem LLM Client: `agents/llm_client.py` — `chat()` method
