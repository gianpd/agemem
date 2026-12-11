"""Production adapters: AgeMem orchestrators and corpus behind the ports.

The adapters own process-level concerns (lazy construction, bounded session
cache, path conventions) so providers stay pure formatters.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Generic, TypeVar

from mcp_server.ports import MemoryHit

if TYPE_CHECKING:
    from agents.orchestrator import Orchestrator
    from core.yaml_config import AgememYAMLConfig

logger = logging.getLogger(__name__)

T = TypeVar("T")

PARTITION_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
"""User/session key: safe as a single path segment (no traversal)."""

DEFAULT_MAX_SESSIONS = 50


def validate_partition(value: str) -> str:
    """Return ``value`` when it is a safe partition key, else raise ValueError."""
    if not isinstance(value, str) or not PARTITION_RE.match(value):
        raise ValueError(
            "user id must be 1-64 characters of letters, digits, '_' or '-'"
        )
    return value


class BoundedSessionPool(Generic[T]):
    """Thread-safe LRU of lazily built per-user objects."""

    def __init__(
        self, build: Callable[[str], T], max_sessions: int = DEFAULT_MAX_SESSIONS
    ):
        if max_sessions <= 0:
            raise ValueError("max_sessions must be positive")
        self._build = build
        self._max_sessions = max_sessions
        self._lock = threading.Lock()
        self._sessions: OrderedDict[str, T] = OrderedDict()

    def get(self, user_id: str) -> T:
        key = validate_partition(user_id)
        with self._lock:
            if key in self._sessions:
                self._sessions.move_to_end(key)
                return self._sessions[key]
            if len(self._sessions) >= self._max_sessions:
                evicted, _ = self._sessions.popitem(last=False)
                logger.info("[mcp-server] evicted session %s", evicted)
            session = self._build(key)
            self._sessions[key] = session
            return session

    def clear(self) -> None:
        with self._lock:
            self._sessions.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._sessions)


class OrchestratorSessions:
    """Per-user orchestrators plus the matching corpus paths.

    Partition convention matches the REST API and the Orchestrator:
    ``{persist_dir}/users/{user_id}`` and ``corpus/users/{user_id}``.
    """

    def __init__(
        self,
        config: "AgememYAMLConfig",
        max_sessions: int = DEFAULT_MAX_SESSIONS,
        yaml_path: Path | None = None,
    ) -> None:
        self._persist_root = Path(config.memory.persist_dir)
        self._corpus_root = Path(os.getenv("SKILL_CORPUS_PATH", "corpus"))
        self._yaml_path = yaml_path
        self._pool: BoundedSessionPool["Orchestrator"] = BoundedSessionPool(
            self._build_orchestrator, max_sessions=max_sessions
        )

    def get(self, user_id: str) -> "Orchestrator":
        return self._pool.get(user_id)

    def corpus_path(self, user_id: str) -> Path:
        return self._corpus_root / "users" / validate_partition(user_id)

    def global_corpus_path(self) -> Path:
        return self._corpus_root

    def _build_orchestrator(self, user_id: str) -> "Orchestrator":
        # Imported lazily: tools/list must stay fast and dependency-free.
        from core.factory import OrchestratorFactory

        persist_dir = self._persist_root / "users" / user_id
        logger.info("[mcp-server] building orchestrator for %s", user_id)
        return OrchestratorFactory.from_yaml(
            yaml_path=self._yaml_path, persist_dir=persist_dir
        )


class OrchestratorMemory:
    """``MemoryPort`` backed by the orchestrator's public read accessors."""

    def __init__(self, sessions: OrchestratorSessions) -> None:
        self._sessions = sessions

    def search(self, user_id: str, query: str, top_k: int) -> Sequence[MemoryHit]:
        entries = self._sessions.get(user_id).search_ltm(query=query, top_k=top_k)
        return tuple(
            MemoryHit(
                entry_id=entry.entry_id,
                content=entry.content,
                score=getattr(entry, "similarity_score", 0.0),
                tags=tuple(getattr(entry, "tags", ()) or ()),
                source_turn=getattr(entry, "source_turn", 0),
            )
            for entry in entries
        )

    def stats(self, user_id: str) -> Mapping[str, Any]:
        orchestrator = self._sessions.get(user_id)
        stm = orchestrator.stm_stats()
        return {
            "user_id": user_id,
            "ltm": {"entries": orchestrator.ltm_entry_count()},
            "stm": {
                "tokens": stm.total_tokens,
                "messages": stm.message_count,
                "pinned": stm.pinned_count,
                "utilisation": round(stm.utilisation_ratio, 4),
                "overflow_risk": stm.overflow_risk,
            },
        }


class CorpusFiles:
    """``CorpusPort`` backed by ``tools.corpus`` (user corpus + global fallback)."""

    def __init__(self, sessions: OrchestratorSessions) -> None:
        self._sessions = sessions

    def list_documents(self, user_id: str) -> Mapping[str, Any]:
        from tools.corpus import list_documents

        raw = list_documents(
            corpus_path=self._sessions.corpus_path(user_id),
            global_corpus_path=self._sessions.global_corpus_path(),
        )
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {"documents": [], "count": 0}

    def search(
        self, user_id: str, query: str, max_results: int
    ) -> Sequence[Mapping[str, Any]]:
        from tools.corpus import search_corpus_structured

        paths: list[Path] = []
        for path in (
            self._sessions.corpus_path(user_id),
            self._sessions.global_corpus_path(),
        ):
            if path not in paths and path.is_dir():
                paths.append(path)

        merged: dict[str, dict[str, Any]] = {}
        for path in paths:
            for row in search_corpus_structured(query, path, max_results=max_results):
                doc_id = str(row.get("doc_id", ""))
                current = merged.get(doc_id)
                if current is None or float(row.get("score", 0)) > float(
                    current.get("score", 0)
                ):
                    merged[doc_id] = dict(row)

        ranked = sorted(
            merged.values(), key=lambda row: float(row.get("score", 0)), reverse=True
        )
        return ranked[:max_results]

    def read_document(
        self, user_id: str, doc_id: str, offset: int, limit: int
    ) -> str:
        from tools.corpus import read_document

        return read_document(
            doc_id=doc_id,
            offset=offset,
            limit=limit,
            corpus_path=self._sessions.corpus_path(user_id),
            global_corpus_path=self._sessions.global_corpus_path(),
        )


class OrchestratorChat:
    """``ChatPort`` backed by ``Orchestrator.chat`` — the only write path."""

    def __init__(self, sessions: OrchestratorSessions) -> None:
        self._sessions = sessions

    def chat(self, user_id: str, message: str) -> str:
        return self._sessions.get(user_id).chat(message)
