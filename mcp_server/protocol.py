"""JSON-RPC 2.0 wire protocol for the AgeMem MCP server.

This module knows *only* the wire format: it parses a decoded JSON payload
into a request/notification and builds responses. It has no knowledge of
tools, transports or AgeMem — that keeps it reusable and trivially testable.

MCP revision support: the server negotiates the revision the client asks for
when it is in ``SUPPORTED_PROTOCOL_VERSIONS``; otherwise it answers with the
latest revision it implements.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

JSONRPC_VERSION = "2.0"

# MCP revisions this server understands.  The protocol surface used here
# (initialize / tools/list / tools/call / ping) is unchanged across them.
SUPPORTED_PROTOCOL_VERSIONS: tuple[str, ...] = (
    "2024-11-05",
    "2025-03-26",
    "2025-06-18",
)
LATEST_PROTOCOL_VERSION = SUPPORTED_PROTOCOL_VERSIONS[-1]

# JSON-RPC 2.0 error codes.
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603


class JsonRpcError(Exception):
    """A JSON-RPC error that can be rendered as an ``error`` response."""

    def __init__(self, code: int, message: str, data: Any | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.data = data

    def to_dict(self) -> dict[str, Any]:
        error: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.data is not None:
            error["data"] = self.data
        return error


@dataclass(frozen=True)
class JsonRpcRequest:
    """A message that expects exactly one response."""

    id: str | int | float | None
    method: str
    params: Mapping[str, Any]


@dataclass(frozen=True)
class JsonRpcNotification:
    """A message that must never receive a response."""

    method: str
    params: Mapping[str, Any]


Message = JsonRpcRequest | JsonRpcNotification


def parse_message(payload: Any) -> Message:
    """Validate a decoded JSON value and classify it.

    Raises:
        JsonRpcError: with ``INVALID_REQUEST``/``INVALID_PARAMS`` for a
            malformed envelope.
    """
    if not isinstance(payload, dict):
        raise JsonRpcError(INVALID_REQUEST, "a JSON-RPC message must be an object")

    if payload.get("jsonrpc") != JSONRPC_VERSION:
        raise JsonRpcError(INVALID_REQUEST, 'jsonrpc must be "2.0"')

    method = payload.get("method")
    if not isinstance(method, str) or not method:
        raise JsonRpcError(INVALID_REQUEST, "method must be a non-empty string")

    params = payload.get("params", {})
    if params is None:
        params = {}
    if not isinstance(params, dict):
        raise JsonRpcError(INVALID_PARAMS, "params must be an object")

    if "id" not in payload:
        return JsonRpcNotification(method=method, params=params)

    request_id = payload["id"]
    # JSON-RPC allows string, number or null ids; booleans are not numbers here.
    if isinstance(request_id, bool) or not isinstance(
        request_id, (str, int, float, type(None))
    ):
        raise JsonRpcError(INVALID_REQUEST, "id must be a string, a number or null")

    return JsonRpcRequest(id=request_id, method=method, params=params)


def negotiate_protocol_version(requested: Any) -> str:
    """Return the client's revision when supported, else the latest one."""
    if isinstance(requested, str) and requested in SUPPORTED_PROTOCOL_VERSIONS:
        return requested
    return LATEST_PROTOCOL_VERSION


def success_response(request_id: Any, result: Mapping[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": JSONRPC_VERSION, "id": request_id, "result": dict(result)}


def error_response(request_id: Any, error: JsonRpcError) -> dict[str, Any]:
    return {"jsonrpc": JSONRPC_VERSION, "id": request_id, "error": error.to_dict()}
