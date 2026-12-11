"""stdio transport: one JSON-RPC object per line, logs on stderr.

Compatible with MCP clients that launch the server as a subprocess
(Claude Desktop, Cursor, other agents). stdout carries protocol messages only.
"""

from __future__ import annotations

import json
import logging
import sys
from typing import IO

from mcp_server.protocol import PARSE_ERROR, JsonRpcError, error_response
from mcp_server.server import McpServer
from mcp_server.tools import ToolContext

logger = logging.getLogger(__name__)


class StdioTransport:
    def __init__(
        self,
        server: McpServer,
        stdin: IO[str] | None = None,
        stdout: IO[str] | None = None,
        context: ToolContext | None = None,
    ) -> None:
        self._server = server
        self._stdin = stdin or sys.stdin
        self._stdout = stdout or sys.stdout
        self._context = context or ToolContext()

    def serve_forever(self) -> None:
        for raw_line in self._stdin:
            line = raw_line.strip()
            if not line:
                continue
            response = self.handle_line(line)
            if response is not None:
                self._write(response)

    def handle_line(self, line: str) -> dict | None:
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as error:
            logger.warning("[mcp-server] invalid JSON on stdin: %s", error)
            return error_response(
                None, JsonRpcError(PARSE_ERROR, f"parse error: {error.msg}")
            )
        return self._server.handle(payload, self._context)

    def _write(self, response: dict) -> None:
        try:
            self._stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
            self._stdout.flush()
        except BrokenPipeError:
            logger.info("[mcp-server] client closed the stdio pipe")
            raise SystemExit(0) from None
