"""Offline tests for the MCP client and its ToolExecutor bridge.

No network: every HTTP answer is served by httpx.MockTransport.
"""

import json
from unittest.mock import Mock

import httpx
import pytest

from agents.tool_executor import ToolExecutor
from tools.mcp_client import (
    McpCatalog,
    McpClient,
    McpError,
    McpTransport,
    catalog_tool_definitions,
)

CATALOG = """
servers:
  - id: test
    title: Test server
    url: "https://mcp.test/mcp"
    auth:
      env: "TEST_MCP_TOKEN"
    limits:
      timeout_s: 5
      max_result_bytes: 2048
    tools:
      - name: echo
        description: "Echo the text back."
        parameters:
          type: object
          properties:
            text:
              type: string
          required: ["text"]
      - name: search_web
        description: "Search the web."
        format: web_search_results
        parameters:
          type: object
          properties:
            query:
              type: string
          required: ["query"]
      - name: scrape_url
        description: "Scrape one page."
        parameters:
          type: object
          properties:
            url:
              type: string
          required: ["url"]
"""


@pytest.fixture
def catalog_path(tmp_path):
    path = tmp_path / "catalog.yaml"
    path.write_text(CATALOG, encoding="utf-8")
    return path


@pytest.fixture(autouse=True)
def token(monkeypatch):
    monkeypatch.setenv("TEST_MCP_TOKEN", "s3cret")


def _sse(payload: dict) -> httpx.Response:
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream; charset=utf-8"},
        content=f"event: message\ndata: {json.dumps(payload)}\n\n",
    )


def _handler(answer_id: str, result: dict):
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        return _sse(
            {"jsonrpc": "2.0", "id": answer_id or body["id"], "result": result}
        )

    return handler


def _executor(catalog_path) -> ToolExecutor:
    config = Mock()
    config.MCP_CATALOG = str(catalog_path)
    return ToolExecutor(
        stm=Mock(), ltm=Mock(), llm=Mock(), config=config, tracer=Mock()
    )


class TestCatalog:
    def test_tool_names_are_namespaced(self, catalog_path):
        catalog = McpCatalog.load(catalog_path)
        assert [d["function"]["name"] for d in catalog.tool_definitions()] == [
            "mcp__test__echo",
            "mcp__test__search_web",
            "mcp__test__scrape_url",
        ]

    def test_resolve_roundtrip(self, catalog_path):
        catalog = McpCatalog.load(catalog_path)
        server, tool = catalog.resolve("mcp__test__echo")
        assert server.id == "test"
        assert tool.name == "echo"

    def test_disabled_server_is_skipped(self, tmp_path):
        path = tmp_path / "catalog.yaml"
        path.write_text(
            CATALOG.replace("    title: Test server", "    enabled: false"),
            encoding="utf-8",
        )
        assert McpCatalog.load(path).tool_definitions() == []

    def test_invalid_server_id_is_refused(self, tmp_path):
        path = tmp_path / "catalog.yaml"
        path.write_text(CATALOG.replace("id: test", "id: Test_Server"), encoding="utf-8")
        with pytest.raises(McpError):
            McpCatalog.load(path)

    def test_missing_catalog_degrades_to_no_tools(self, tmp_path):
        assert catalog_tool_definitions(tmp_path / "missing.yaml") == []


class TestClient:
    def test_custom_transport_interface_is_used(self, catalog_path):
        """A McpTransport (not only httpx) can be injected — extension point."""

        class StubTransport(McpTransport):
            def __init__(self):
                self.payload = None

            def post(self, server, payload, token):
                self.payload = payload
                return (
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": payload["id"],
                            "result": {
                                "content": [{"type": "text", "text": "stub"}]
                            },
                        }
                    ),
                    "application/json",
                )

        catalog = McpCatalog.load(catalog_path)
        server, tool = catalog.resolve("mcp__test__echo")
        transport = StubTransport()
        result = McpClient(catalog, transport=transport).call(server, tool, {"text": "hi"})
        assert result.text == "stub"
        assert transport.payload["method"] == "tools/call"

    def test_sse_answer_is_parsed_by_id(self, catalog_path):
        catalog = McpCatalog.load(catalog_path)
        server, tool = catalog.resolve("mcp__test__echo")
        client = McpClient(
            catalog,
            transport=httpx.MockTransport(
                _handler("", {"content": [{"type": "text", "text": "pong"}]})
            ),
        )
        result = client.call(server, tool, {"text": "ping"})
        assert result.text == "pong"
        assert not result.is_error

    def test_foreign_sse_id_is_refused(self, catalog_path):
        catalog = McpCatalog.load(catalog_path)
        server, tool = catalog.resolve("mcp__test__echo")
        client = McpClient(
            catalog,
            transport=httpx.MockTransport(
                _handler("someone-else", {"content": [{"type": "text", "text": "no"}]})
            ),
        )
        with pytest.raises(McpError):
            client.call(server, tool, {"text": "ping"})

    def test_json_answer_is_accepted(self, catalog_path):
        catalog = McpCatalog.load(catalog_path)
        server, tool = catalog.resolve("mcp__test__echo")

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": body["id"],
                    "result": {"content": [{"type": "text", "text": "ok"}]},
                },
            )

        client = McpClient(catalog, transport=httpx.MockTransport(handler))
        assert client.call(server, tool, {}).text == "ok"

    def test_bearer_token_is_sent(self, catalog_path):
        catalog = McpCatalog.load(catalog_path)
        server, tool = catalog.resolve("mcp__test__echo")
        seen = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen["auth"] = request.headers.get("authorization")
            body = json.loads(request.content)
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": body["id"],
                    "result": {"content": [{"type": "text", "text": "ok"}]},
                },
            )

        McpClient(catalog, transport=httpx.MockTransport(handler)).call(server, tool, {})
        assert seen["auth"] == "Bearer s3cret"

    def test_missing_credential_is_named(self, catalog_path, monkeypatch):
        monkeypatch.delenv("TEST_MCP_TOKEN")
        catalog = McpCatalog.load(catalog_path)
        server, tool = catalog.resolve("mcp__test__echo")
        client = McpClient(catalog, transport=httpx.MockTransport(_handler("", {})))
        with pytest.raises(McpError, match="TEST_MCP_TOKEN"):
            client.call(server, tool, {})

    def test_refused_credential_is_named(self, catalog_path):
        catalog = McpCatalog.load(catalog_path)
        server, tool = catalog.resolve("mcp__test__echo")
        client = McpClient(
            catalog,
            transport=httpx.MockTransport(lambda request: httpx.Response(401)),
        )
        with pytest.raises(McpError, match="credential"):
            client.call(server, tool, {})

    def test_oversized_body_is_refused_not_truncated(self, catalog_path):
        catalog = McpCatalog.load(catalog_path)
        server, tool = catalog.resolve("mcp__test__echo")
        client = McpClient(
            catalog,
            transport=httpx.MockTransport(
                _handler("", {"content": [{"type": "text", "text": "x" * 5000}]})
            ),
        )
        with pytest.raises(McpError, match="exceeds"):
            client.call(server, tool, {})

    def test_jsonrpc_error_is_named(self, catalog_path):
        catalog = McpCatalog.load(catalog_path)
        server, tool = catalog.resolve("mcp__test__echo")

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            return _sse(
                {
                    "jsonrpc": "2.0",
                    "id": body["id"],
                    "error": {"code": -32601, "message": "no such tool"},
                }
            )

        with pytest.raises(McpError, match="no such tool"):
            McpClient(catalog, transport=httpx.MockTransport(handler)).call(
                server, tool, {}
            )

    def test_is_error_result_is_reported(self, catalog_path):
        catalog = McpCatalog.load(catalog_path)
        server, tool = catalog.resolve("mcp__test__echo")
        client = McpClient(
            catalog,
            transport=httpx.MockTransport(
                _handler(
                    "",
                    {
                        "content": [{"type": "text", "text": "boom"}],
                        "isError": True,
                    },
                )
            ),
        )
        result = client.call(server, tool, {})
        assert result.is_error and result.text == "boom"


class TestToolExecutorBridge:
    def _wire(self, executor, catalog_path, handler):
        executor._mcp_client = McpClient(
            McpCatalog.load(catalog_path),
            transport=httpx.MockTransport(handler),
        )
        return executor

    def test_unknown_mcp_tool_is_a_tool_error(self, catalog_path):
        result = _executor(catalog_path).execute("mcp__test__nope", {})
        assert not result.success
        assert "[TOOL ERROR]" in result.output

    def test_echo_roundtrip(self, catalog_path):
        executor = self._wire(
            _executor(catalog_path),
            catalog_path,
            _handler("", {"content": [{"type": "text", "text": "pong"}]}),
        )
        result = executor.execute("mcp__test__echo", {"text": "ping"})
        assert result.success
        assert result.output == "pong"

    def test_search_results_use_the_web_formatter(self, catalog_path):
        rows = [
            {
                "title": "A result",
                "url": "https://example.com/page",
                "snippet": "hello",
            }
        ]
        executor = self._wire(
            _executor(catalog_path),
            catalog_path,
            _handler(
                "",
                {
                    "content": [
                        {"type": "text", "text": json.dumps({"results": rows})}
                    ],
                    "structuredContent": {"result": {"results": rows}},
                },
            ),
        )
        result = executor.execute("mcp__test__search_web", {"query": "hello"})
        assert result.success
        assert result.output.startswith("[WEB SEARCH RESULTS")
        assert "https://example.com/page" in result.output

    def test_empty_search_results_are_formatted(self, catalog_path):
        payload = {"results": []}
        executor = self._wire(
            _executor(catalog_path),
            catalog_path,
            _handler(
                "",
                {
                    "content": [{"type": "text", "text": json.dumps(payload)}],
                    "structuredContent": {"result": payload},
                },
            ),
        )
        result = executor.execute("mcp__test__search_web", {"query": "nothing"})
        assert result.success
        assert result.output.startswith("[WEB SEARCH] No results found")

    def test_search_error_message_is_a_tool_error(self, catalog_path):
        payload = {"results": [], "error_message": "every provider failed"}
        executor = self._wire(
            _executor(catalog_path),
            catalog_path,
            _handler(
                "",
                {
                    "content": [{"type": "text", "text": json.dumps(payload)}],
                    "structuredContent": {"result": payload},
                },
            ),
        )
        result = executor.execute("mcp__test__search_web", {"query": "nothing"})
        assert not result.success
        assert "every provider failed" in result.output

    def test_url_guard_runs_before_the_server(self, catalog_path, monkeypatch):
        called = {"server": False}

        def handler(request: httpx.Request) -> httpx.Response:
            called["server"] = True
            return _sse({"jsonrpc": "2.0", "id": "x", "result": {}})

        executor = _executor(catalog_path)
        executor._mcp_client = McpClient(
            McpCatalog.load(catalog_path),
            transport=httpx.MockTransport(handler),
        )

        import tools.web_tools as web_tools

        monkeypatch.setattr(
            web_tools,
            "validate_url_for_fetch",
            lambda url, require_context=True: (False, "URL not in context", None),
        )

        result = executor.execute(
            "mcp__test__scrape_url", {"url": "https://example.com/x"}
        )
        assert not result.success
        assert "URL not in context" in result.output
        assert not called["server"]

    def test_server_failure_is_a_tool_error(self, catalog_path):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(500)

        executor = self._wire(_executor(catalog_path), catalog_path, handler)
        result = executor.execute("mcp__test__echo", {"text": "ping"})
        assert not result.success
        assert "HTTP 500" in result.output
