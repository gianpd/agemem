"""Transport-agnostic MCP server core.

``McpServer.handle`` is a pure function of (decoded JSON payload, context):
transports only move bytes, so stdio and HTTP share exactly the same protocol
behaviour and tests run without sockets.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from mcp_server.protocol import (
    INTERNAL_ERROR,
    INVALID_PARAMS,
    INVALID_REQUEST,
    METHOD_NOT_FOUND,
    JsonRpcError,
    JsonRpcNotification,
    JsonRpcRequest,
    error_response,
    negotiate_protocol_version,
    parse_message,
    success_response,
)
from mcp_server.tools import (
    ToolArgumentError,
    ToolContext,
    ToolProvider,
    ToolRegistry,
    ToolSpec,
    UnknownToolError,
)

logger = logging.getLogger(__name__)

SERVER_NAME = "agemem"
SERVER_VERSION = "0.1.0"

DEFAULT_INSTRUCTIONS = (
    "AgeMem is a memory-augmented agent. It curates a per-user long-term memory "
    "(LTM) and a bounded short-term context (STM) instead of replaying raw chat "
    "history. Use search_memory to recall curated facts, corpus tools to read "
    "documents, and chat to reason with the agent or ask it to remember "
    "something. Memory writes happen only through chat, where AgeMem decides "
    "what is worth persisting."
)


class McpServer:
    """JSON-RPC/MCP dispatcher over a ``ToolRegistry``."""

    def __init__(
        self,
        registry: ToolRegistry,
        *,
        name: str = SERVER_NAME,
        version: str = SERVER_VERSION,
        instructions: str = DEFAULT_INSTRUCTIONS,
    ) -> None:
        self._registry = registry
        self._name = name
        self._version = version
        self._instructions = instructions

    def register(self, provider: ToolProvider) -> "McpServer":
        """Register another provider (fluent, used by factories/tests)."""
        self._registry.register(provider)
        return self

    @property
    def tool_count(self) -> int:
        return len(self._registry.specs())

    def tool_specs(self) -> tuple[ToolSpec, ...]:
        """Advertised tools, in registration order."""
        return self._registry.specs()

    def handle(
        self,
        payload: Any,
        context: ToolContext | None = None,
    ) -> dict[str, Any] | None:
        """Process one decoded JSON-RPC payload.

        Returns the response object, or ``None`` for notifications.
        Malformed input still produces a JSON-RPC error response.
        """
        if isinstance(payload, list):
            return error_response(
                None,
                JsonRpcError(
                    INVALID_REQUEST,
                    "batch requests are not supported; send one JSON-RPC object per POST",
                ),
            )

        try:
            message = parse_message(payload)
        except JsonRpcError as error:
            return error_response(None, error)

        request_context = context or ToolContext()

        if isinstance(message, JsonRpcNotification):
            self._on_notification(message)
            return None

        try:
            result = self._dispatch(message, request_context)
        except JsonRpcError as error:
            return error_response(message.id, error)
        except Exception:  # noqa: BLE001 - a bug must not kill the transport
            logger.exception("[mcp-server] unhandled error for %s", message.method)
            return error_response(
                message.id, JsonRpcError(INTERNAL_ERROR, "internal server error")
            )
        return success_response(message.id, result)

    def _dispatch(
        self, request: JsonRpcRequest, context: ToolContext
    ) -> Mapping[str, Any]:
        method = request.method
        if method == "initialize":
            return self._initialize(request.params)
        if method == "ping":
            return {}
        if method == "tools/list":
            return self._list_tools()
        if method == "tools/call":
            return self._call_tool(request.params, context)
        raise JsonRpcError(METHOD_NOT_FOUND, f"method not found: {method}")

    def _initialize(self, params: Mapping[str, Any]) -> Mapping[str, Any]:
        requested = params.get("protocolVersion")
        return {
            "protocolVersion": negotiate_protocol_version(requested),
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": self._name, "version": self._version},
            "instructions": self._instructions,
        }

    def _list_tools(self) -> Mapping[str, Any]:
        return {"tools": [spec.to_wire() for spec in self._registry.specs()]}

    def _call_tool(
        self, params: Mapping[str, Any], context: ToolContext
    ) -> Mapping[str, Any]:
        name = params.get("name")
        if not isinstance(name, str) or not name:
            raise JsonRpcError(INVALID_PARAMS, "tools/call requires a tool name")

        arguments = params.get("arguments")
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, Mapping):
            raise JsonRpcError(INVALID_PARAMS, "tools/call arguments must be an object")

        try:
            result = self._registry.call(name, arguments, context)
        except (UnknownToolError, ToolArgumentError) as error:
            raise JsonRpcError(INVALID_PARAMS, str(error)) from error
        return result.to_wire()

    @staticmethod
    def _on_notification(notification: JsonRpcNotification) -> None:
        # Initialized is the only notification we must accept. Unknown
        # notifications are ignored by spec; logging keeps them debuggable.
        if notification.method == "notifications/initialized":
            logger.debug("[mcp-server] client initialized")
        else:
            logger.debug("[mcp-server] ignored notification %s", notification.method)
