"""Wiring: YAML config -> ports -> providers -> McpServer.

Embedders can inject their own ``sessions`` object (duck-typed) or append
providers. No orchestration is built here; memory/chat sessions are created on
first use by ``OrchestratorSessions``.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from mcp_server.adapters import (
    CorpusFiles,
    OrchestratorChat,
    OrchestratorMemory,
    OrchestratorSessions,
)
from mcp_server.providers import ChatProvider, CorpusProvider, MemoryProvider
from mcp_server.server import McpServer
from mcp_server.tools import ToolProvider, ToolRegistry

if TYPE_CHECKING:
    from core.yaml_config import AgememYAMLConfig


def build_default_server(
    config: Optional[AgememYAMLConfig] = None,
    *,
    sessions: Optional[OrchestratorSessions] = None,
    extra_providers: Sequence[ToolProvider] = (),
    yaml_path: Path | None = None,
) -> McpServer:
    """Build the AgeMem MCP server with its default tool set.

    Args:
        config: Parsed YAML config; loaded from the repo when omitted.
        sessions: Override the orchestrator session pool (embedding/tests).
        extra_providers: Additional providers registered after the defaults.
        yaml_path: Config the lazy orchestrators must use; None auto-discovers.
    """
    if config is None:
        from core.yaml_config import load_config

        config = load_config()

    if sessions is None:
        sessions = OrchestratorSessions(
            config,
            max_sessions=config.mcp.server.max_sessions,
            yaml_path=yaml_path,
        )

    registry = ToolRegistry()
    registry.register(MemoryProvider(OrchestratorMemory(sessions)))
    registry.register(CorpusProvider(CorpusFiles(sessions)))
    if config.mcp.server.chat:
        registry.register(ChatProvider(OrchestratorChat(sessions)))

    for provider in extra_providers:
        registry.register(provider)

    return McpServer(registry)
