"""Ports (narrow interfaces) consumed by the MCP providers.

Providers depend on these protocols, not on AgeMem internals. Production
implementations live in ``mcp_server.adapters``; tests inject fakes. This is
what keeps the server testable without an LLM, a database or a network.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class MemoryHit:
    """One ranked LTM entry."""

    entry_id: str
    content: str
    score: float = 0.0
    tags: tuple[str, ...] = ()
    source_turn: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "content": self.content,
            "score": round(float(self.score), 4),
            "tags": list(self.tags),
            "source_turn": self.source_turn,
        }


@runtime_checkable
class MemoryPort(Protocol):
    """Read-only view of one user's long-term memory."""

    def search(self, user_id: str, query: str, top_k: int) -> Sequence[MemoryHit]:
        ...

    def stats(self, user_id: str) -> Mapping[str, Any]:
        ...


@runtime_checkable
class CorpusPort(Protocol):
    """Read-only view of the document corpus."""

    def list_documents(self, user_id: str) -> Mapping[str, Any]:
        ...

    def search(
        self, user_id: str, query: str, max_results: int
    ) -> Sequence[Mapping[str, Any]]:
        ...

    def read_document(
        self, user_id: str, doc_id: str, offset: int, limit: int
    ) -> str:
        ...


@runtime_checkable
class ChatPort(Protocol):
    """The AgeMem agent. This is the only write path exposed over MCP."""

    def chat(self, user_id: str, message: str) -> str:
        ...
