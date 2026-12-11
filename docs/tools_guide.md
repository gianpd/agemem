# AgeMem Tools Mechanism Technical Documentation

## Overview

The AgeMem system implements a sophisticated multi-modal tool framework that enables LLM agents to interact with external systems, manage memory, and execute complex workflows. The tools architecture supports both OpenAI-compatible function calling and text-based tool invocation for broader model compatibility.

## 1. Tool Categories

### 1.1 Web Tools (`tools/web_tools.py`)

External interaction tools for web access and file operations:

| Tool Name | Purpose | Execution Model |
|-----------|---------|-----------------|
| `mcp__uwot__search_web` | Search the web via the uwot MCP server | MCP (Streamable HTTP) |
| `fetch_url` | Retrieve and sanitize web content | Async HTTP with security validation |
| `write_file` | Persist content to filesystem | Synchronous |
| `ingest_document` | Import documents into corpus | Synchronous with processing |

**Security Features:**
- IP address blocking (private ranges, metadata endpoints)
- Hostname blacklist (localhost, cloud metadata services)
- Content length limits (1.5MB max)
- Redirect limit enforcement (max 3)
- HTML sanitization via BeautifulSoup

### 1.2 Corpus Tools (`tools/corpus.py`)

Document corpus management tools:

| Tool Name | Purpose | Parameters |
|-----------|---------|------------|
| `list_documents` | Enumerate ingested documents | None |
| `search_metadata` | Search document frontmatter | `keyword` |
| `grep_corpus` | Regex search in document bodies | `pattern`, `context_lines` |
| `read_document` | Full document retrieval | `doc_id` |
| `read_lines` | Partial document read | `doc_id`, `start_line`, `end_line` |

**Pattern Matching:**
- Supports pipe-separated OR patterns: `"term1|term2|term3"`
- Auto-fixes space-separated queries to pipe format
- Context line grouping (max 5 lines)
- Results capped at 4000 characters

### 1.3 LTM Introspection Tools (`memory/ltm_introspection_tools.py`)

Self-management toolkit organized in capability tiers:

**Tier 1: State Assessment**
- `assess_conversation_drift` - Detect topic shifts from anchor
- `are_you_ready_to_get_in_context_ltm` - Pre-flight retrieval validation

**Tier 2: Retrieval Orchestration**
- `paraphrase_for_coverage` - Generate semantic query variants
- `trigger_contextual_ltm_retrieval` - Execute context-aware retrieval

**Tier 3: Validation & Refinement**
- `validate_ltm_relevance` - Check retrieved memory quality
- `refine_retrieval_target` - Generate refined queries on failure

**Tier 4: Meta-Cognitive**
- `log_retrieval_decision` - Record decision chains for calibration

**Tier 5: Persistence Assurance**
- `assess_persistence_need` - Detect explicit memory commands
- `force_memory_persistence` - Immediate LTM storage bypassing gating
- `validate_memory_commit` - Verify successful persistence
- `log_persistence_failure` - Record failure telemetry

## 2. Tool Schema Definition

### 2.1 OpenAI-Compatible Schema Format

All tools follow the OpenAI function calling schema specification:

```python
{
    "type": "function",
    "function": {
        "name": "tool_name",
        "description": "Human-readable tool purpose and usage guidance",
        "parameters": {
            "type": "object",
            "properties": {
                "param_name": {
                    "type": "string|integer|boolean|array|object",
                    "description": "Parameter description",
                    "enum": ["optional", "constrained", "values"]
                }
            },
            "required": ["param_name"]
        }
    }
}
```

### 2.2 Schema Aggregation

Tool schemas are aggregated in `main.py`:

```python
all_tools = (
    WEB_TOOL_DEFINITIONS +
    CORPUS_TOOL_DEFINITIONS +
    introspection_tool_definitions
)
orth.set_tools(all_tools)
```

## 3. Tool Registration and Provision

### 3.1 Orchestrator Tool Registration

The `Orchestrator` class manages tool availability:

```python
class Orchestrator:
    def __init__(self, llm: LLMClient, config: AgememConfig, tools: Optional[list] = None):
        self._tools = tools
        # ... initialization

    def set_tools(self, tools: list[dict]) -> None:
        """Register available tools for the agent."""
        self._tools = tools

    def get_available_tools(self) -> list[dict]:
        """Retrieve registered tool definitions."""
        return self._tools or []
```

### 3.2 LLM Client Tool Passing

Tools are passed to the LLM via the `LLMClient.chat()` method:

```python
def chat(
    self,
    messages: list[dict],
    tools: Optional[list[dict]] = None,
    # ... other params
) -> str:
    kwargs = {
        "model": model,
        "messages": messages,
        # ...
    }
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"
    # Execute LLM call
```

## 4. Tool Call Handling

### 4.1 Dual-Mode Tool Detection

The system supports two tool calling mechanisms:

#### A. Native API Tool Calls (OpenAI-compatible)

Detected via `message.tool_calls` attribute:

```python
tool_calls = getattr(message, "tool_calls", None)
if isinstance(tool_calls, list) and len(tool_calls) > 0:
    raise ToolCallResponse(tool_calls[0])
```

#### B. Text-Based Tool Calls (Legacy Model Support)

For models without native tool support, JSON in text is parsed:

```python
if tools:
    text_tool_calls = detect_text_tool_calls(content)
    if text_tool_calls:
        raise TextToolCallResponse(text_tool_calls[0])
```

**Supported Text Formats:**
```json
{"tool": "name", "args": {...}}
{"name": "tool_name", "arguments": {...}}
{"function": {"name": "...", "arguments": {...}}}
{"tool_name": {...}}  # Direct key match
```

### 4.2 Tool Call Parsing (`agents/llm_client.py`)

The `parse_text_tool_call()` function handles multiple JSON formats:

```python
def parse_text_tool_call(text: str) -> TextToolCall | None:
    # Attempt JSON extraction
    data = json.loads(text)  # Direct parse
    # Or extract from markdown code blocks
    cleaned = strip_wrappers(text)
    json_str = find_json_string(cleaned)

    # Extract tool name and arguments
    if "tool" in data:
        tool_name = data.get("tool")
        tool_args = data.get("args") or data.get("arguments")
    elif "function" in data:
        func = data["function"]
        tool_name = func.get("name")
        tool_args = func.get("arguments")
    # ... additional format handlers
```

**Known Tool Registry:**
```python
KNOWN_TOOL_NAMES = {
    "mcp__uwot__search_web", "mcp__uwot__scrape_url", "fetch_url", "write_file", "ingest_document",
    "list_documents", "search_metadata", "grep_corpus", "read_document", "read_lines"
}
```

## 5. Tool Execution Flow

### 5.1 Execution Loop (`agents/orchestrator.py`)

The orchestrator implements an iterative tool execution loop:

```python
def chat(self, user_input: str) -> str:
    # ... setup
    tool_iterations = 0
    max_tool_iterations = 10

    while tool_iterations < max_tool_iterations:
        tool_iterations += 1

        try:
            assistant_text, metrics = self._response_handler.chat_with_recovery(
                messages=messages,
                tools=self._tools if self._tools else None,
            )
            # No tool call - break with text response
            break

        except ToolCallResponse as e:
            # Handle native API tool call
            tool_result = self._execute_tool(tool_name, tool_args)
            # Add tool result to context, continue loop

        except TextToolCallResponse as e:
            # Handle text-based tool call
            tool_result = self._execute_tool(tool_name, tool_args)
            # Add tool result to context, continue loop
```

### 5.2 Tool Execution Dispatcher

The `_execute_tool()` method routes to specific handlers:

```python
def _execute_tool(self, name: str, arguments: dict) -> str:
    # MCP catalog tools (operator-managed in mcp_servers/catalog.yaml)
    if name.startswith("mcp__"):
        return self._execute_mcp(name, arguments)

    if name == "fetch_url":
        from tools.web_tools import fetch_url_tool
        return fetch_url_tool(url, max_length)

    if name == "write_file":
        from tools.web_tools import write_file
        return write_file(path, content)

    # Corpus tools
    if name == "grep_corpus":
        from tools.corpus import grep_corpus
        return grep_corpus(pattern, context_lines)

    # Introspection tools
    if name == "assess_conversation_drift":
        return self._execute_assess_drift(arguments)

    return f"[TOOL ERROR] Unknown tool: {name}"
```

### 5.3 LoopGuard: Duplicate Detection

Prevents infinite tool call loops:

```python
# Check for duplicate calls
call = ToolCall(name=tool_name, arguments=tool_args)
if self._tool_tracker.record(call):
    # Duplicate detected
    self._stm.add_message(
        role="user",
        content="[SYSTEM] Duplicate tool call detected...",
    )
    continue
```

## 6. Tool Call Validation

### 6.1 Response Handler Validation (`agents/response_handler.py`)

```python
def validate_tool_call(self, tool_call: Any) -> ToolCallValidation:
    # Extract tool name
    tool_name = getattr(tool_call.function, 'name', None)
    if not tool_name:
        errors.append("Tool name is missing")

    # Extract and parse arguments
    raw_args = getattr(tool_call.function, 'arguments', None)
    if isinstance(raw_args, str):
        try:
            arguments = json.loads(raw_args)
        except json.JSONDecodeError:
            # Attempt repair
            repaired = self._repair_json_arguments(raw_args)
            arguments = json.loads(repaired)

    # Validate argument types
    for key, value in arguments.items():
        if not isinstance(key, str):
            errors.append(f"Argument key must be string")

    return ToolCallValidation(
        is_valid=len(errors) == 0,
        tool_name=tool_name,
        arguments=arguments,
        errors=errors,
        warnings=warnings,
    )
```

### 6.2 JSON Repair Mechanisms

The system attempts to repair malformed JSON arguments:

```python
def _repair_json_arguments(self, json_str: str) -> Optional[str]:
    # Strip wrappers (markdown code blocks)
    cleaned = strip_wrappers(json_str)
    # Find JSON object
    json_obj_str = find_json_string(cleaned)
    # Apply comprehensive repair
    repaired = repair_json(json_obj_str)
    return repaired.strip()
```

## 7. Message Context Management

### 7.1 Tool Call Message Structure

When a tool call is made, three messages are added to STM:

```python
# 1. Assistant message with tool_calls
tool_calls_data = [{
    "id": tool_call_id,
    "type": "function",
    "function": {
        "name": tool_name,
        "arguments": json.dumps(tool_args)
    }
}]
self._stm.add_message(
    role="assistant",
    content=None,
    tool_calls=tool_calls_data,
)

# 2. Tool result message
self._stm.add_message(
    role="tool",
    content=tool_result,
    tool_call_id=tool_call_id,
)
```

### 7.2 OpenAI-Compatible Message Format

The `ContextMessage.to_openai_dict()` method ensures compatibility:

```python
def to_openai_dict(self) -> dict:
    result = {"role": self.role}
    if self.content is not None:
        result["content"] = content
    if self.tool_call_id:
        result["tool_call_id"] = self.tool_call_id
    if self.tool_calls:
        result["tool_calls"] = self.tool_calls
    return result
```

## 8. Error Handling

### 8.1 Tool Execution Errors

All tool errors are caught and formatted:

```python
try:
    result = func(arguments)
except Exception as e:
    return f"[TOOL ERROR] {tool_name} failed: {e}"
```

### 8.2 Validation Failure Recovery

Invalid tool calls trigger retry with error context:

```python
if not validation.is_valid:
    if attempt < self._max_retries:
        error_msg = (
            f"[SYSTEM] Tool call validation failed: {'; '.join(validation.errors)}. "
            f"Please provide a valid tool call or respond with text."
        )
        messages.append({"role": "user", "content": error_msg})
        continue
```

## 9. Tracing and Observability

### 9.1 Tool Call Logging

Each tool call is logged to the tracing system:

```python
tracer.log_tool_call(
    tool_name=tool_name,
    arguments=tool_args,
    duration_ms=tool_duration,
    result=tool_result[:500],
    success=not tool_result.startswith("[TOOL ERROR]"),
)
```

### 9.2 Raw Response Logging

Raw LLM responses are logged before processing:

```python
tracer._debug_logger.debug(
    f"[RAW_RESPONSE_TOOL_CALL] type=ToolCallResponse\n"
    f"Tool name: {getattr(tool_calls[0].function, 'name', 'UNKNOWN')}\n"
    f"Tool args: {getattr(tool_calls[0].function, 'arguments', 'N/A')!r}\n"
    f"Full message content: {message.content!r}"
)
```

## 10. Configuration Parameters

Tool-related configuration in `AgememConfig`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `MAX_READ_LINES` | 75 | Maximum lines for `read_lines` tool |
| `MCP_ENABLED` | False | Offer the operator-managed MCP catalog tools |
| `MCP_CATALOG` | mcp_servers/catalog.yaml | MCP catalog path (relative to repo root) |
| `FETCH_ONLY_MENTIONED_URLS` | True | Restrict URL fetching |

### 10.1 AgeMem as an MCP server

The same catalog can point at AgeMem itself. AgeMem also exposes its own
server (`mcp_server/`) over stdio or HTTP: `search_memory`, `memory_stats`,
corpus tools and `chat`. Configuration lives under `mcp.server` and the full
guide is [`docs/mcp_server.md`](mcp_server.md).

## 11. Security Architecture

### 11.1 Domain and IP Blocking

```python
BLOCKED_HOSTNAMES = {
    "localhost", "127.0.0.1", "::1", "0.0.0.0",
    "169.254.169.254",  # AWS metadata
    "metadata.google.internal",
}

BLOCKED_IP_NETWORKS = [
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
]
```

### 11.2 Content Sanitization

```python
# Remove null bytes and control characters
content = ''.join(ch for ch in content if ch == '\n' or ch == '\t' or
                  (ord(ch) >= 32 and ord(ch) < 127) or ord(ch) > 159)
# Normalize line endings
content = content.replace('\r\n', '\n').replace('\r', '\n')
```

## 12. Expected Agent Behavior

### 12.1 Tool Request Format

The system expects the agent to produce tool requests in one of these formats:

**Native API (preferred):**
```json
{
  "tool_calls": [{
    "id": "call_123",
    "type": "function",
    "function": {
      "name": "mcp__uwot__search_web",
      "arguments": "{\"query\": \"Python asyncio\", \"num_results\": 5}"
    }
  }]
}
```

**Text-based (fallback):**
```json
{"tool": "mcp__uwot__search_web", "args": {"query": "Python asyncio"}}
```

### 12.2 Tool Response Handling

After tool execution, the agent receives:

```json
{
  "role": "tool",
  "content": "<tool execution result>",
  "tool_call_id": "call_123"
}
```

The agent should incorporate this result into its final response.

## 13. Extension Points

To add a new tool:

1. **Define the schema** in the appropriate tools module:
```python
NEW_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "new_tool",
        "description": "...",
        "parameters": {...}
    }
}
```

2. **Implement the handler** in `agents/orchestrator.py`:
```python
if name == "new_tool":
    return self._execute_new_tool(arguments)
```

3. **Add to KNOWN_TOOL_NAMES** if using text-based parsing:
```python
KNOWN_TOOL_NAMES = {
    # ... existing tools
    "new_tool",
}
```

4. **Register in main.py**:
```python
all_tools = (
    WEB_TOOL_DEFINITIONS +
    CORPUS_TOOL_DEFINITIONS +
    [NEW_TOOL_SCHEMA]
)
```

---

*Document Version: 1.0*
*Last Updated: 2026-03-16*
*System: AgeMem Hybrid Memory Architecture*
