"""Streamable HTTP transport for the MCP server (stateless POST).

Mounted by ``api.app.create_app`` when ``mcp.server.enabled`` is true. One POST
carries one JSON-RPC object and receives one JSON object; notifications get
``202 Accepted``. Only the JSON response mode is implemented — the server does
not open an SSE stream, so ``GET /mcp`` is refused.
"""

from __future__ import annotations

import os
import secrets
from collections.abc import Mapping
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response
from starlette.concurrency import run_in_threadpool

from mcp_server.adapters import validate_partition
from mcp_server.protocol import (
    INVALID_REQUEST,
    PARSE_ERROR,
    JsonRpcError,
    error_response,
)
from mcp_server.server import McpServer
from mcp_server.tools import ToolContext

USER_HEADER = "X-Agemem-User-ID"

DEFAULT_TOKEN_ENV = "AGEMEM_MCP_TOKEN"


class HttpAuthError(Exception):
    """Authentication failure with the HTTP status it maps to."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


class BearerTokenAuth:
    """Bearer token read from an env var on every request (rotation-friendly)."""

    def __init__(self, env_var: str = DEFAULT_TOKEN_ENV, required: bool = True) -> None:
        self._env_var = env_var
        self._required = required

    def authorize(self, authorization_header: str | None) -> None:
        token = (os.getenv(self._env_var) or "").strip()
        if not token:
            if self._required:
                raise HttpAuthError(
                    503,
                    f"MCP server is enabled but {self._env_var} is not set",
                )
            return

        provided = _bearer_value(authorization_header)
        if provided is None or not _tokens_match(provided, token):
            raise HttpAuthError(401, "invalid or missing bearer token")


def _tokens_match(provided: str, expected: str) -> bool:
    try:
        return secrets.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))
    except (TypeError, UnicodeError):
        return False


def _bearer_value(header: str | None) -> str | None:
    if not header:
        return None
    scheme, _, value = header.partition(" ")
    if scheme.lower() != "bearer":
        return None
    value = value.strip()
    return value or None


def create_router(
    server: McpServer,
    *,
    path: str = "/mcp",
    token_env: str = DEFAULT_TOKEN_ENV,
    require_token: bool = True,
    default_user: str = "mcp",
) -> APIRouter:
    if not path.startswith("/"):
        raise ValueError("MCP HTTP path must start with '/'")
    validate_partition(default_user)

    auth = BearerTokenAuth(token_env, required=require_token)
    router = APIRouter(tags=["mcp"])

    @router.post(path, summary="MCP Streamable HTTP (JSON-RPC 2.0)")
    async def mcp_endpoint(request: Request) -> Response:
        try:
            auth.authorize(request.headers.get("authorization"))
        except HttpAuthError as error:
            return JSONResponse(
                {"detail": error.detail}, status_code=error.status_code
            )

        user_id = request.headers.get(USER_HEADER) or default_user
        try:
            validate_partition(user_id)
        except ValueError as error:
            return _rpc_error_response(INVALID_REQUEST, str(error), status_code=400)

        try:
            payload: Any = await request.json()
        except ValueError as error:
            return _rpc_error_response(PARSE_ERROR, f"parse error: {error}", status_code=400)

        context = ToolContext(
            user_id=user_id,
            metadata=_request_metadata(request),
        )
        response = await run_in_threadpool(server.handle, payload, context)
        if response is None:
            # JSON-RPC notification: accepted, nothing to return.
            return Response(status_code=202)
        return JSONResponse(response)

    @router.get(path, include_in_schema=False)
    async def mcp_stream_not_supported() -> Response:
        return Response(status_code=405, headers={"Allow": "POST"})

    @router.delete(path, include_in_schema=False)
    async def mcp_session_not_supported() -> Response:
        return Response(status_code=405, headers={"Allow": "POST"})

    return router


def _request_metadata(request: Request) -> Mapping[str, Any]:
    client = request.client
    return {
        "transport": "http",
        "client": client.host if client else None,
    }


def _rpc_error_response(code: int, message: str, *, status_code: int) -> JSONResponse:
    return JSONResponse(
        error_response(None, JsonRpcError(code, message)),
        status_code=status_code,
    )
