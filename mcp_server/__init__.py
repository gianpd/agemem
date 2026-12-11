"""AgeMem as an MCP server.

Exposes memory, corpus and chat tools to any MCP client over stdio or
Streamable HTTP. Public surface:

    McpServer        protocol dispatcher (transport-agnostic)
    ToolProvider     extension point for new tool domains
    ToolRegistry     name resolution, schema validation, error isolation
    build_default_server(config)  default wiring
    create_router(...)            FastAPI mount for HTTP transport
    StdioTransport(...)           stdio loop

See ``docs/mcp_server.md`` for usage and extension recipes.
"""

from mcp_server.adapters import (
    BoundedSessionPool,
    CorpusFiles,
    OrchestratorChat,
    OrchestratorMemory,
    OrchestratorSessions,
    validate_partition,
)
from mcp_server.factory import build_default_server
from mcp_server.ports import ChatPort, CorpusPort, MemoryPort
from mcp_server.protocol import (
    LATEST_PROTOCOL_VERSION,
    SUPPORTED_PROTOCOL_VERSIONS,
    JsonRpcError,
)
from mcp_server.providers import ChatProvider, CorpusProvider, MemoryProvider
from mcp_server.server import McpServer
from mcp_server.stdio import StdioTransport
from mcp_server.tools import (
    ToolArgumentError,
    ToolContext,
    ToolProvider,
    ToolRegistry,
    ToolResult,
    ToolSpec,
    UnknownToolError,
)

__version__ = "0.1.0"

__all__ = [
    "BoundedSessionPool",
    "ChatPort",
    "ChatProvider",
    "CorpusFiles",
    "CorpusPort",
    "CorpusProvider",
    "JsonRpcError",
    "LATEST_PROTOCOL_VERSION",
    "McpServer",
    "MemoryPort",
    "MemoryProvider",
    "OrchestratorChat",
    "OrchestratorMemory",
    "OrchestratorSessions",
    "SUPPORTED_PROTOCOL_VERSIONS",
    "StdioTransport",
    "ToolArgumentError",
    "ToolContext",
    "ToolProvider",
    "ToolRegistry",
    "ToolResult",
    "ToolSpec",
    "UnknownToolError",
    "build_default_server",
    "validate_partition",
]
