"""MCP tools for AgeMem: memory, corpus and chat.

Each provider is a thin, independently testable adapter around one port.
Schemas are declared here and enforced by the registry before any backend is
touched.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from mcp_server.ports import ChatPort, CorpusPort, MemoryPort
from mcp_server.tools import (
    ToolArgumentError,
    ToolContext,
    ToolProvider,
    ToolResult,
    ToolSpec,
    UnknownToolError,
    json_text,
)

_OBJECT = {"type": "object", "properties": {}}


class MemoryProvider(ToolProvider):
    """Read-only long-term memory tools."""

    def __init__(self, memory: MemoryPort) -> None:
        self._memory = memory

    @property
    def name(self) -> str:
        return "memory"

    def tool_specs(self) -> Sequence[ToolSpec]:
        return (
            ToolSpec(
                name="search_memory",
                description=(
                    "Search this user's long-term memory (LTM) and return the most "
                    "relevant curated facts, ranked by semantic or keyword similarity. "
                    "Read-only: new memories are written by the agent during `chat`."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "What to recall (natural language or keywords).",
                            "minLength": 1,
                            "maxLength": 1000,
                        },
                        "top_k": {
                            "type": "integer",
                            "description": "Maximum number of memory entries (default 5).",
                            "minimum": 1,
                            "maximum": 20,
                            "default": 5,
                        },
                    },
                    "required": ["query"],
                },
            ),
            ToolSpec(
                name="memory_stats",
                description=(
                    "Return the memory footprint for this user: STM token usage, "
                    "overflow risk and the number of long-term entries."
                ),
                input_schema=dict(_OBJECT),
            ),
        )

    def call(
        self,
        tool_name: str,
        arguments: Mapping[str, Any],
        context: ToolContext,
    ) -> ToolResult:
        if tool_name == "search_memory":
            query = _required_str(arguments, "query")
            top_k = _bounded_int(arguments, "top_k", default=5, minimum=1, maximum=20)
            hits = self._memory.search(context.user_id, query, top_k)
            payload = {
                "query": query,
                "count": len(hits),
                "results": [hit.to_dict() for hit in hits],
            }
            return ToolResult.ok(json_text(payload), structured=payload)

        if tool_name == "memory_stats":
            stats = self._memory.stats(context.user_id)
            return ToolResult.ok(json_text(stats), structured=stats)

        raise UnknownToolError(tool_name)


class CorpusProvider(ToolProvider):
    """Read-only document corpus tools."""

    def __init__(self, corpus: CorpusPort) -> None:
        self._corpus = corpus

    @property
    def name(self) -> str:
        return "corpus"

    def tool_specs(self) -> Sequence[ToolSpec]:
        return (
            ToolSpec(
                name="list_documents",
                description=(
                    "List the documents available in the user's corpus plus the shared "
                    "global corpus, with doc_id, title and metadata."
                ),
                input_schema=dict(_OBJECT),
            ),
            ToolSpec(
                name="search_corpus",
                description=(
                    "Keyword search over document bodies. Returns doc_id, title, "
                    "snippet and a relevance score for the best matching documents."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Keywords to search; all tokens must appear.",
                            "minLength": 1,
                            "maxLength": 500,
                        },
                        "max_results": {
                            "type": "integer",
                            "description": "Maximum number of documents (default 10).",
                            "minimum": 1,
                            "maximum": 50,
                            "default": 10,
                        },
                    },
                    "required": ["query"],
                },
            ),
            ToolSpec(
                name="read_document",
                description=(
                    "Read paginated content of one corpus document by doc_id. "
                    "The answer is line-numbered and includes pagination hints."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "doc_id": {
                            "type": "string",
                            "description": "Document id, as returned by list_documents.",
                            "minLength": 1,
                            "maxLength": 256,
                        },
                        "offset": {
                            "type": "integer",
                            "description": "Zero-based first line (default 0).",
                            "minimum": 0,
                            "maximum": 10_000_000,
                            "default": 0,
                        },
                        "limit": {
                            "type": "integer",
                            "description": "Number of lines (default 400, max 2000).",
                            "minimum": 1,
                            "maximum": 2000,
                            "default": 400,
                        },
                    },
                    "required": ["doc_id"],
                },
            ),
        )

    def call(
        self,
        tool_name: str,
        arguments: Mapping[str, Any],
        context: ToolContext,
    ) -> ToolResult:
        if tool_name == "list_documents":
            payload = self._corpus.list_documents(context.user_id)
            return ToolResult.ok(json_text(payload), structured=payload)

        if tool_name == "search_corpus":
            query = _required_str(arguments, "query")
            max_results = _bounded_int(
                arguments, "max_results", default=10, minimum=1, maximum=50
            )
            results = self._corpus.search(context.user_id, query, max_results)
            payload = {
                "query": query,
                "count": len(results),
                "results": [dict(row) for row in results],
            }
            return ToolResult.ok(json_text(payload), structured=payload)

        if tool_name == "read_document":
            doc_id = _required_str(arguments, "doc_id")
            offset = _bounded_int(
                arguments, "offset", default=0, minimum=0, maximum=10_000_000
            )
            limit = _bounded_int(arguments, "limit", default=400, minimum=1, maximum=2000)
            text = self._corpus.read_document(context.user_id, doc_id, offset, limit)
            if text.startswith("Error"):
                return ToolResult.error(text)
            return ToolResult.ok(text)

        raise UnknownToolError(tool_name)


class ChatProvider(ToolProvider):
    """The AgeMem agent itself, exposed as one tool."""

    def __init__(self, chat: ChatPort) -> None:
        self._chat = chat

    @property
    def name(self) -> str:
        return "chat"

    def tool_specs(self) -> Sequence[ToolSpec]:
        return (
            ToolSpec(
                name="chat",
                description=(
                    "Send a message to the AgeMem agent for this user. The agent "
                    "retrieves relevant memories, may use its own tools and decides "
                    "what to persist. Use this for questions that need reasoning or "
                    "for facts the user wants remembered. This is the only write path."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "message": {
                            "type": "string",
                            "description": "The user message to send.",
                            "minLength": 1,
                            "maxLength": 32_000,
                        }
                    },
                    "required": ["message"],
                },
            ),
        )

    def call(
        self,
        tool_name: str,
        arguments: Mapping[str, Any],
        context: ToolContext,
    ) -> ToolResult:
        if tool_name != "chat":
            raise UnknownToolError(tool_name)
        message = _required_str(arguments, "message")
        answer = self._chat.chat(context.user_id, message)
        return ToolResult.ok(answer or "")


def _required_str(arguments: Mapping[str, Any], key: str) -> str:
    value = arguments.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ToolArgumentError(f"argument '{key}' must be a non-empty string")
    return value


def _bounded_int(
    arguments: Mapping[str, Any],
    key: str,
    *,
    default: int,
    minimum: int,
    maximum: int,
) -> int:
    value = arguments.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ToolArgumentError(f"argument '{key}' must be an integer")
    if not minimum <= value <= maximum:
        raise ToolArgumentError(
            f"argument '{key}' must be between {minimum} and {maximum} (got {value})"
        )
    return value
