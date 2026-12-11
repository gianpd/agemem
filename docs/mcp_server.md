# AgeMem as an MCP Server

AgeMem can expose its memory, corpus and agent over the
[Model Context Protocol](https://modelcontextprotocol.io), so any MCP client
(Claude Desktop, Cursor, another agent runtime) can recall curated memories,
read documents and talk to the AgeMem agent.

Two transports share the same protocol core:

| Transport | Entry point | Use case |
|-----------|-------------|----------|
| **stdio** | `agemem-mcp` / `python -m mcp_server` | Local client launches the server as a subprocess |
| **Streamable HTTP** | `POST /mcp` on the FastAPI app | Network clients, one shared AgeMem instance |

The MCP **client** (AgeMem consuming remote tool servers such as uwot) is a
separate feature documented in `docs/tools_guide.md` and configured by
`mcp_servers/catalog.yaml`.

---

## 1. Tools

All tools are read-only except `chat`, which is the single write path. Memory
mutations continue to happen inside the Orchestrator — never from a tool
handler — preserving the *orchestrator is the sole writer* invariant.

| Tool | Arguments | What it does |
|------|-----------|--------------|
| `search_memory` | `query` (1-1000), `top_k` (1-20, default 5) | Ranked LTM retrieval (semantic or overlap fallback) |
| `memory_stats` | — | STM tokens/messages/pinned/overflow risk + LTM entry count |
| `list_documents` | — | Documents in the user corpus + global corpus |
| `search_corpus` | `query` (1-500), `max_results` (1-50) | Keyword search over document bodies |
| `read_document` | `doc_id`, `offset` (≥0), `limit` (1-2000, default 400) | Paginated, line-numbered document read |
| `chat` | `message` (1-32000) | Send a message to the AgeMem agent |

Built-in limits: tool answers are capped at 100,000 characters (a truncated
answer also drops `structuredContent`); corpus reads are capped at 2,000 lines.
Structured results are returned in `structuredContent` and mirrored as JSON
text for clients that only read text.

Why no `remember` tool? A direct write tool would bypass the learning score,
deduplication and the MemoryAgent. `chat` is the API for persistence: tell the
agent "remember that …" and it decides what to store, with the normal
`MemoryOpResult` trace.

---

## 2. Quick Start — stdio

```bash
# From the repo root (reads config.yaml, .env and AGEMEM_CONFIG)
.venv/bin/python -m mcp_server --user mcp
```

Claude Desktop (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "agemem": {
      "command": "/absolute/path/to/agemem/.venv/bin/python",
      "args": ["-m", "mcp_server", "--user", "alice"],
      "cwd": "/absolute/path/to/agemem"
    }
  }
}
```

Notes:

- `--user` selects the memory partition (default: `mcp.server.default_user`).
  It maps to `agent_memory/users/{user}/` and `corpus/users/{user}/`.
- One stdio process serves one partition. For several users, run one process
  per user or use the HTTP transport, where `X-Agemem-User-ID` selects it.
- stdout is the protocol channel. Logs go to stderr; never print to stdout
  from a provider.
- stdio is trusted as a local process boundary: no bearer token is required.

---

## 3. Quick Start — HTTP

Enable the route in `config.yaml`:

```yaml
mcp:
  server:
    enabled: true
    path: "/mcp"
    token_env: "AGEMEM_MCP_TOKEN"
    require_token: true
    default_user: "mcp"
    max_sessions: 50
    chat: true
```

Set the token and start the API:

```bash
export AGEMEM_MCP_TOKEN="$(openssl rand -hex 32)"
./start_server.sh
```

Call it (replace the token):

```bash
curl -s http://localhost:8010/mcp \
  -H "Authorization: Bearer $AGEMEM_MCP_TOKEN" \
  -H "Content-Type: application/json" \
  -H "X-Agemem-User-ID: alice" \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/list"}'
```

Behaviour:

- One POST = one JSON-RPC object; notifications return `202 Accepted` with an
  empty body. JSON-RPC batching is refused (`-32600`).
- The server answers `application/json`; it does not open an SSE stream, so
  `GET /mcp` and `DELETE /mcp` return `405` with `Allow: POST`.
- `X-Agemem-User-ID` selects the partition; it is validated against
  `^[A-Za-z0-9_-]{1,64}$` and defaults to `default_user`.
- Auth is checked per request against `token_env`. If `require_token` is true
  and the variable is unset, requests get `503` — the route never runs open
  by accident.
- Sessions are stateless at the protocol level. Per-user orchestrators are
  built lazily on first memory/chat call and cached in a bounded LRU
  (`max_sessions`). `tools/list` and corpus tools never load an LLM; the
  first `search_memory`, `memory_stats` or `chat` call loads the
  orchestrator (including the embedding model when semantic search is on).
  Set `mcp.server.chat: false` for a read-only corpus deployment.

---

## 4. Configuration

| YAML key | Env var | Default | Effect |
|----------|---------|---------|--------|
| `mcp.server.enabled` | `MCP_SERVER_ENABLED` | `false` | Mount `POST /mcp` on the API |
| `mcp.server.path` | `MCP_SERVER_PATH` | `/mcp` | Route path (must start with `/`) |
| `mcp.server.token_env` | `MCP_SERVER_TOKEN_ENV` | `AGEMEM_MCP_TOKEN` | Env var holding the bearer token |
| `mcp.server.require_token` | `MCP_SERVER_REQUIRE_TOKEN` | `true` | Refuse HTTP calls when the token is unset |
| `mcp.server.default_user` | `MCP_SERVER_DEFAULT_USER` | `mcp` | Partition used when the header is absent |
| `mcp.server.max_sessions` | `MCP_SERVER_MAX_SESSIONS` | `50` | LRU size for per-user orchestrators |
| `mcp.server.chat` | `MCP_SERVER_CHAT` | `true` | Expose the `chat` tool |

`mcp.enabled` / `mcp.catalog` remain the **client** catalog settings and are
unrelated to this route.

---

## 5. Architecture

```
mcp_client (Claude/Cursor/agent)
        │  JSON-RPC 2.0
        ▼
┌──────────────────────── mcp_server/ ────────────────────────┐
│ protocol.py   parse/validate envelope, versions, errors     │
│ server.py     initialize / ping / tools/list / tools/call   │
│ tools.py      ToolProvider ABC, ToolRegistry, schemas       │
│ ports.py      MemoryPort · CorpusPort · ChatPort (Protocol) │
│ providers.py  MemoryProvider · CorpusProvider · ChatProvider│
│ adapters.py   OrchestratorSessions, OrchestratorMemory, ... │
│ factory.py    YAML → ports → providers → McpServer          │
│ stdio.py      line-delimited transport                      │
│ http.py       stateless FastAPI router + bearer auth        │
└─────────────────────────────────────────────────────────────┘
```

Dependency rule: `server` → `tools`; `providers` → `ports`; `adapters` →
AgeMem; transports → `server`. The core never imports a transport, and
providers never import FastAPI or httpx.

SOLID mapping:

| Principle | Where |
|-----------|-------|
| **S**ingle responsibility | `protocol.py` (wire), `tools.py` (contracts), `providers.py` (formatting), `adapters.py` (AgeMem I/O), transports (bytes) |
| **O**pen/closed | New tool domains are added with `ToolProvider` + registry; no dispatcher edit |
| **L**iskov | Any `ToolProvider`/`ToolResult` pair is accepted; the registry converts failures in-band |
| **I**nterface segregation | `MemoryPort`, `CorpusPort`, `ChatPort` are one-method-family protocols |
| **D**ependency inversion | Providers depend on ports; the factory injects orchestrator/corpus adapters |

Protocol support: MCP `2024-11-05`, `2025-03-26`, `2025-06-18` for the
`tools` capability. Resources, prompts, sampling and SSE streaming are not
advertised. The wire layer is stdlib JSON-RPC on top of FastAPI (already a
dependency); no `mcp` SDK is required.

---

## 6. Extending

### 6.1 Add a tool domain

Implement `ToolProvider` and register it:

```python
from mcp_server import ToolProvider, ToolSpec, ToolResult, build_default_server

class WeatherProvider(ToolProvider):
    @property
    def name(self) -> str:
        return "weather"

    def tool_specs(self):
        return (
            ToolSpec(
                name="forecast",
                description="Return a short forecast for a city.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "city": {"type": "string", "minLength": 1, "maxLength": 80}
                    },
                    "required": ["city"],
                },
            ),
        )

    def call(self, tool_name, arguments, context):
        if tool_name != "forecast":
            raise KeyError(tool_name)  # fast failure for a mis-wired caller
        return ToolResult.ok(f"{arguments['city']}: sunny", structured={"sky": "sunny"})

server = build_default_server(extra_providers=[WeatherProvider()])
```

The registry enforces unique tool names, validates the JSON schema subset used
here (`type`, `required`, `enum`, `min/maxLength`, `minimum/maximum`,
`min/maxItems`), caps output and converts provider exceptions into an in-band
`isError` result, so one provider cannot crash the transport.

### 6.2 Replace a backend

Providers depend on the protocols in `ports.py`, not on AgeMem:

```python
from mcp_server import CorpusProvider

server = build_default_server(extra_providers=[CorpusProvider(MyVectorCorpus())])
```

Any object implementing `list_documents`, `search` and `read_document` works
(structural typing), which is also how the tests run without an LLM.

### 6.3 Add a transport

Implement `McpTransport` in `tools/mcp_client.py` for the client side, or reuse
`McpServer.handle(payload, context)` for a new server transport. `handle` is a
pure request→response function; transports only move JSON.

---

## 7. Security Notes

- HTTP bearer tokens are compared with `secrets.compare_digest`; the token is
  read per request so rotation needs no restart.
- User ids become single path segments; the shared regex blocks traversal
  (`../`, `/`, spaces).
- Tool output is capped before it reaches the client.
- Corpus content is untrusted input to the calling model. AgeMem sanitizes
  ingestion and fetch paths, but an MCP client should still treat document
  text as data, not instructions.
- `chat` spends LLM tokens and can write memory. Set `mcp.server.chat: false`
  or remove the token for read-only deployments. `chat` is not exposed over
  the public internet without the token gate.

---

## 8. Testing

The server suite is offline — no sockets, no LLM:

```bash
.venv/bin/python -m pytest tests/test_mcp_server.py tests/test_mcp_client.py -q
.venv/bin/python -m unittest tests.test_agemem -q
```

Both transports were also exercised with the official Python `mcp` client
(`initialize`, `tools/list`, `tools/call`) over stdio and Streamable HTTP.

A manual stdio handshake:

```bash
printf '%s\n' \
  '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18"}}' \
  '{"jsonrpc":"2.0","id":2,"method":"tools/list"}' \
  | .venv/bin/python -m mcp_server 2>/dev/null
```
