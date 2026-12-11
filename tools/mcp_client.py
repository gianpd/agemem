"""MCP client for operator-managed remote tool servers.

Wire dialect (same as affido's MCP edge, RFC 0024/0025): one JSON-RPC 2.0
object per POST over Streamable HTTP, a JSON or SSE answer, and only the
event whose ``id`` this client issued is accepted. The catalog is committed
and operator-written, so a compromised server cannot inject tool
descriptions or schemas into the model's prompt.

Failure policy: every transport problem raises ``McpError``; the caller
(ToolExecutor) turns it into a ``[TOOL ERROR]`` string. Nothing falls back
to the server's own descriptions.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import httpx
import yaml

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CATALOG_PATH = PROJECT_ROOT / "mcp_servers" / "catalog.yaml"
DEFAULT_TIMEOUT_S = 60.0
DEFAULT_MAX_RESULT_BYTES = 131_072  # 128 KiB, ~32k tokens
TOOL_PREFIX = "mcp__"

_SERVER_ID_RE = re.compile(r"^[a-z][a-z0-9-]{0,31}$")
_TOOL_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_ERROR_TEXT_CAP = 300


class McpError(Exception):
    """A named MCP failure, safe to surface to the model as [TOOL ERROR]."""


@dataclass(frozen=True)
class McpToolSpec:
    name: str
    description: str
    parameters: dict
    formatter: Optional[str] = None


@dataclass(frozen=True)
class McpServer:
    id: str
    title: str
    url: str
    tools: tuple[McpToolSpec, ...]
    token_env: Optional[str] = None
    timeout_s: float = DEFAULT_TIMEOUT_S
    max_result_bytes: int = DEFAULT_MAX_RESULT_BYTES


@dataclass(frozen=True)
class McpCallResult:
    text: str
    structured: Optional[dict] = None
    is_error: bool = False


class McpTransport(ABC):
    """Wire transport for one MCP JSON-RPC request.

    The client is transport-agnostic: ``HttpMcpTransport`` covers Streamable
    HTTP, and embedders can add stdio/SSR transports by implementing this
    interface without touching the catalog or response parsing.
    """

    @abstractmethod
    def post(
        self, server: McpServer, payload: dict, token: str
    ) -> tuple[str, str]:
        """Send one request; return ``(body, content_type)``."""


class HttpMcpTransport(McpTransport):
    """One POST per JSON-RPC request over httpx (JSON or SSE answer)."""

    def __init__(self, base_transport: Optional[httpx.BaseTransport] = None):
        self._base_transport = base_transport

    def post(
        self,
        server: McpServer,
        payload: dict,
        token: str,
    ) -> tuple[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if token:
            headers["Authorization"] = f"Bearer {token}"

        deadline = time.monotonic() + server.timeout_s
        try:
            with httpx.Client(
                timeout=server.timeout_s,
                follow_redirects=False,
                transport=self._base_transport,
            ) as client:
                with client.stream(
                    "POST", server.url, json=payload, headers=headers
                ) as response:
                    if response.status_code in (401, 403):
                        raise McpError(
                            f"the server refused the credential (HTTP {response.status_code})"
                        )
                    if 300 <= response.status_code < 400:
                        raise McpError("the server answered a redirect")
                    if response.status_code >= 400:
                        raise McpError(f"the server answered HTTP {response.status_code}")

                    body = bytearray()
                    for chunk in response.iter_bytes():
                        if time.monotonic() > deadline:
                            raise McpError("the call exceeded its time budget")
                        body.extend(chunk)
                        if len(body) > server.max_result_bytes:
                            raise McpError(
                                f"the response body exceeds {server.max_result_bytes} bytes"
                            )
                    return (
                        bytes(body).decode("utf-8", errors="replace"),
                        response.headers.get("content-type", ""),
                    )
        except httpx.TimeoutException as e:
            raise McpError("the server did not answer within its time budget") from e
        except httpx.HTTPError as e:
            raise McpError(f"the server did not answer: {e}") from e


def _catalog_path(path: Optional[str] = None) -> Path:
    """Resolve the catalog path: arg > MCP_CATALOG env > repo default."""
    raw = path or os.getenv("MCP_CATALOG") or str(DEFAULT_CATALOG_PATH)
    p = Path(raw).expanduser()
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    return p


def _cap(text: str, cap: int = _ERROR_TEXT_CAP) -> str:
    single = re.sub(r"\s+", " ", text or "").strip()
    return single if len(single) <= cap else f"{single[:cap]}…"


@dataclass(frozen=True)
class McpCatalog:
    """Operator-managed server/tool manifest."""

    servers: tuple[McpServer, ...] = ()

    @classmethod
    def load(cls, path: Optional[str] = None) -> "McpCatalog":
        p = _catalog_path(path)
        try:
            raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        except OSError as e:
            raise McpError(f"cannot read MCP catalog {p}: {e}") from e
        except yaml.YAMLError as e:
            raise McpError(f"MCP catalog {p} is not valid YAML: {e}") from e

        if raw is None:
            raw = {}
        if not isinstance(raw, dict):
            raise McpError(f"MCP catalog {p}: the document must be a mapping")
        entries = raw.get("servers") or []
        if not isinstance(entries, list):
            raise McpError(f"MCP catalog {p}: 'servers' must be a list")

        servers: list[McpServer] = []
        seen_ids: set[str] = set()
        for index, entry in enumerate(entries):
            if not isinstance(entry, dict):
                raise McpError(f"MCP catalog {p}: server #{index} is not a mapping")
            if entry.get("enabled", True) is False:
                continue

            server_id = str(entry.get("id", "")).strip()
            if not _SERVER_ID_RE.match(server_id):
                raise McpError(
                    f"MCP catalog {p}: invalid server id {server_id!r} "
                    "(lowercase letters, digits, '-', max 32 chars)"
                )
            if server_id in seen_ids:
                raise McpError(f"MCP catalog {p}: duplicate server id {server_id!r}")
            seen_ids.add(server_id)

            url = str(entry.get("url", "")).strip()
            if not url.startswith(("https://", "http://")):
                raise McpError(f"MCP catalog {p}: server {server_id!r} has no http(s) url")

            auth = entry.get("auth") or {}
            limits = entry.get("limits") or {}
            token_env = auth.get("env") if isinstance(auth, dict) else None
            if token_env is not None and not isinstance(token_env, str):
                raise McpError(f"MCP catalog {p}: server {server_id!r} auth.env must be a string")

            tools: list[McpToolSpec] = []
            seen_tools: set[str] = set()
            for tool_entry in entry.get("tools") or []:
                if not isinstance(tool_entry, dict):
                    raise McpError(f"MCP catalog {p}: server {server_id!r} has a non-mapping tool")
                name = str(tool_entry.get("name", "")).strip()
                if not _TOOL_NAME_RE.match(name):
                    raise McpError(
                        f"MCP catalog {p}: server {server_id!r} has invalid tool name {name!r} "
                        "(letters, digits, '_', '-', max 64 chars)"
                    )
                if name in seen_tools:
                    raise McpError(
                        f"MCP catalog {p}: server {server_id!r} lists tool {name!r} twice"
                    )
                seen_tools.add(name)
                parameters = tool_entry.get("parameters") or {
                    "type": "object",
                    "properties": {},
                }
                if not isinstance(parameters, dict):
                    raise McpError(
                        f"MCP catalog {p}: server {server_id!r} tool {name!r} parameters "
                        "must be a JSON schema mapping"
                    )
                tools.append(
                    McpToolSpec(
                        name=name,
                        description=str(tool_entry.get("description", "") or name),
                        parameters=parameters,
                        formatter=tool_entry.get("format"),
                    )
                )
            if not tools:
                raise McpError(f"MCP catalog {p}: server {server_id!r} lists no tools")

            timeout_s = float(limits.get("timeout_s", DEFAULT_TIMEOUT_S))
            max_bytes = int(limits.get("max_result_bytes", DEFAULT_MAX_RESULT_BYTES))
            if timeout_s <= 0 or max_bytes <= 0:
                raise McpError(f"MCP catalog {p}: server {server_id!r} has non-positive limits")

            servers.append(
                McpServer(
                    id=server_id,
                    title=str(entry.get("title", server_id)),
                    url=url,
                    tools=tuple(tools),
                    token_env=token_env,
                    timeout_s=timeout_s,
                    max_result_bytes=max_bytes,
                )
            )

        return cls(servers=tuple(servers))

    def tool_definitions(self) -> list[dict]:
        """OpenAI-style function definitions, named ``mcp__<server>__<tool>``."""
        definitions: list[dict] = []
        for server in self.servers:
            for tool in server.tools:
                definitions.append(
                    {
                        "type": "function",
                        "function": {
                            "name": f"{TOOL_PREFIX}{server.id}__{tool.name}",
                            "description": tool.description,
                            "parameters": tool.parameters,
                        },
                    }
                )
        return definitions

    def resolve(self, model_name: str) -> tuple[McpServer, McpToolSpec]:
        """Map a model-facing name back to its catalog entry."""
        parts = (model_name or "").split("__")
        if len(parts) != 3 or parts[0] != "mcp":
            raise McpError(f"not an MCP tool name: {model_name!r}")
        server_id, tool_name = parts[1], parts[2]
        for server in self.servers:
            if server.id != server_id:
                continue
            for tool in server.tools:
                if tool.name == tool_name:
                    return server, tool
            raise McpError(f"MCP tool {model_name!r} is not in the catalog")
        raise McpError(f"MCP server {server_id!r} is not in the catalog")


def catalog_tool_definitions(path: Optional[str] = None) -> list[dict]:
    """Tool definitions from the catalog; a broken catalog degrades to none."""
    try:
        return McpCatalog.load(path).tool_definitions()
    except McpError as e:
        logger.warning("[mcp] %s — MCP tools disabled", e)
        return []


def _parse_response(body: str, content_type: str, request_id: str) -> dict:
    """Accept JSON or SSE; only the answer with our own id counts."""
    if "text/event-stream" in (content_type or "").lower() or body.lstrip().startswith("event:"):
        for event in re.split(r"\r?\n\r?\n", body):
            data_lines = [
                line[len("data:"):].lstrip()
                for line in event.splitlines()
                if line.startswith("data:")
            ]
            if not data_lines:
                continue
            try:
                parsed = json.loads("\n".join(data_lines))
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict) and parsed.get("id") == request_id:
                return parsed
        raise McpError("the server answered an SSE stream without a response for this request id")

    try:
        parsed = json.loads(body)
    except json.JSONDecodeError as e:
        raise McpError("the server answered a non-JSON body") from e
    if isinstance(parsed, list):
        raise McpError("the server answered a batch; one object per POST is required")
    if not isinstance(parsed, dict):
        raise McpError("the server answered an invalid JSON-RPC object")
    if parsed.get("id") != request_id:
        raise McpError("the server answered a different request id")
    return parsed


class McpClient:
    """Catalog-driven tool caller; transport errors are ``McpError``."""

    def __init__(
        self,
        catalog: McpCatalog,
        transport: Optional[McpTransport | httpx.BaseTransport] = None,
    ):
        self.catalog = catalog
        # Backward compatible: an httpx transport is wrapped, a McpTransport
        # is used as-is, so custom wires can be injected.
        if transport is None:
            self._transport: McpTransport = HttpMcpTransport()
        elif isinstance(transport, McpTransport):
            self._transport = transport
        elif isinstance(transport, httpx.BaseTransport):
            self._transport = HttpMcpTransport(transport)
        else:
            raise TypeError("transport must be an McpTransport or an httpx.BaseTransport")

    def call(
        self,
        server: McpServer,
        tool: McpToolSpec,
        arguments: dict,
    ) -> McpCallResult:
        token = ""
        if server.token_env:
            token = (os.getenv(server.token_env) or "").strip()
            if not token:
                raise McpError(
                    f"MCP server {server.id!r}: credential env {server.token_env} is not set"
                )

        request_id = uuid.uuid4().hex
        payload = {
            "jsonrpc": "2.0",
            "id": request_id,
            "method": "tools/call",
            "params": {"name": tool.name, "arguments": arguments or {}},
        }
        body, content_type = self._transport.post(server, payload, token)
        answer = _parse_response(body, content_type, request_id)

        error = answer.get("error")
        if isinstance(error, dict):
            code = error.get("code")
            message = _cap(str(error.get("message", "unknown error")))
            raise McpError(f"the server answered an error ({code}): {message}")

        result = answer.get("result")
        if not isinstance(result, dict):
            raise McpError("the server answered without a result object")

        texts = [
            item["text"]
            for item in (result.get("content") or [])
            if isinstance(item, dict)
            and item.get("type") == "text"
            and isinstance(item.get("text"), str)
        ]
        structured = result.get("structuredContent")
        if not isinstance(structured, dict):
            structured = None
        text = "\n".join(texts).strip()
        if not text and structured:
            text = json.dumps(structured, ensure_ascii=False)

        return McpCallResult(
            text=text,
            structured=structured,
            is_error=bool(result.get("isError")),
        )
