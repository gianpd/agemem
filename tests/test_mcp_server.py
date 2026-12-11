"""Offline tests for the AgeMem MCP server.

No network, no LLM, no orchestrator: transports and providers are driven with
in-memory fakes, exactly like the rest of the suite.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from core.yaml_config import AgememYAMLConfig, load_config
from mcp_server.adapters import (
    BoundedSessionPool,
    CorpusFiles,
    OrchestratorChat,
    OrchestratorMemory,
    OrchestratorSessions,
    validate_partition,
)
from mcp_server.factory import build_default_server
from mcp_server.http import create_router
from mcp_server.ports import MemoryHit
from mcp_server.protocol import (
    INVALID_PARAMS,
    INVALID_REQUEST,
    LATEST_PROTOCOL_VERSION,
    METHOD_NOT_FOUND,
    PARSE_ERROR,
)
from mcp_server.server import McpServer
from mcp_server.stdio import StdioTransport
from mcp_server.tools import (
    MAX_RESULT_CHARS,
    DuplicateRegistrationError,
    ToolArgumentError,
    ToolContext,
    ToolProvider,
    ToolRegistry,
    ToolResult,
    ToolSpec,
    UnknownToolError,
)


# ── Helpers ───────────────────────────────────────────────────────────────────


def rpc(method: str, params: dict | None = None, request_id: object = 1) -> dict:
    message = {"jsonrpc": "2.0", "id": request_id, "method": method}
    if params is not None:
        message["params"] = params
    return message


class RecordingProvider(ToolProvider):
    """Provider with success, failure, oversized and context-sensitive tools."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict, ToolContext]] = []

    @property
    def name(self) -> str:
        return "recording"

    def tool_specs(self):
        return (
            ToolSpec(
                name="echo",
                description="Echo text.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "text": {"type": "string", "minLength": 1, "maxLength": 5},
                        "count": {"type": "integer", "minimum": 1, "maximum": 10},
                    },
                    "required": ["text"],
                },
            ),
            ToolSpec(name="boom", description="Raise.", input_schema={"type": "object"}),
            ToolSpec(name="large", description="Large.", input_schema={"type": "object"}),
        )

    def call(self, tool_name, arguments, context):
        self.calls.append((tool_name, dict(arguments), context))
        if tool_name == "echo":
            payload = {
                "text": arguments["text"],
                "count": arguments.get("count", 1),
                "user_id": context.user_id,
            }
            return ToolResult.ok(json.dumps(payload), structured=payload)
        if tool_name == "boom":
            raise RuntimeError("kaboom")
        if tool_name == "large":
            return ToolResult.ok(
                "x" * (MAX_RESULT_CHARS + 100), structured={"big": True}
            )
        raise UnknownToolError(tool_name)


def make_server(provider: ToolProvider | None = None) -> tuple[McpServer, RecordingProvider]:
    recording = RecordingProvider()
    registry = ToolRegistry()
    registry.register(provider or recording)
    return McpServer(registry), recording


@pytest.fixture
def server_and_provider():
    return make_server()


# ── Protocol + server core ────────────────────────────────────────────────────


class TestServerProtocol:
    def test_initialize_negotiates_supported_version(self, server_and_provider):
        server, _ = server_and_provider
        response = server.handle(
            rpc("initialize", {"protocolVersion": "2024-11-05", "capabilities": {}})
        )
        result = response["result"]
        assert result["protocolVersion"] == "2024-11-05"
        assert result["capabilities"]["tools"] == {"listChanged": False}
        assert result["serverInfo"]["name"] == "agemem"
        assert "AgeMem" in result["instructions"]

    def test_initialize_unknown_version_falls_back_to_latest(self, server_and_provider):
        server, _ = server_and_provider
        response = server.handle(rpc("initialize", {"protocolVersion": "9999-01-01"}))
        assert response["result"]["protocolVersion"] == LATEST_PROTOCOL_VERSION

    def test_ping(self, server_and_provider):
        server, _ = server_and_provider
        assert server.handle(rpc("ping"))["result"] == {}

    def test_tools_list_is_wire_shaped(self, server_and_provider):
        server, _ = server_and_provider
        tools = server.handle(rpc("tools/list"))["result"]["tools"]
        assert [tool["name"] for tool in tools] == ["echo", "boom", "large"]
        echo = tools[0]
        assert echo["description"] == "Echo text."
        assert echo["inputSchema"]["required"] == ["text"]

    def test_tools_call_passes_context_and_arguments(self, server_and_provider):
        server, provider = server_and_provider
        response = server.handle(
            rpc("tools/call", {"name": "echo", "arguments": {"text": "hi", "count": 2}}),
            ToolContext(user_id="alice", metadata={"transport": "test"}),
        )
        result = response["result"]
        assert result["structuredContent"]["user_id"] == "alice"
        assert result["structuredContent"]["count"] == 2
        assert provider.calls[0][2].user_id == "alice"

    def test_notification_gets_no_response(self, server_and_provider):
        server, _ = server_and_provider
        assert (
            server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"})
            is None
        )
        assert server.handle({"jsonrpc": "2.0", "method": "some/unknown"}) is None

    def test_unknown_method(self, server_and_provider):
        server, _ = server_and_provider
        error = server.handle(rpc("resources/list"))["error"]
        assert error["code"] == METHOD_NOT_FOUND
        assert "resources/list" in error["message"]

    def test_unknown_tool(self, server_and_provider):
        server, _ = server_and_provider
        error = server.handle(
            rpc("tools/call", {"name": "missing", "arguments": {}})
        )["error"]
        assert error["code"] == INVALID_PARAMS
        assert "missing" in error["message"]

    def test_missing_required_argument(self, server_and_provider):
        server, _ = server_and_provider
        error = server.handle(
            rpc("tools/call", {"name": "echo", "arguments": {}})
        )["error"]
        assert error["code"] == INVALID_PARAMS
        assert "text" in error["message"]

    def test_wrong_argument_type(self, server_and_provider):
        server, _ = server_and_provider
        error = server.handle(
            rpc("tools/call", {"name": "echo", "arguments": {"text": "hi", "count": "2"}})
        )["error"]
        assert error["code"] == INVALID_PARAMS
        assert "integer" in error["message"]

    def test_argument_bounds(self, server_and_provider):
        server, _ = server_and_provider
        too_long = server.handle(
            rpc("tools/call", {"name": "echo", "arguments": {"text": "abcdef"}})
        )["error"]
        assert too_long["code"] == INVALID_PARAMS and "at most 5" in too_long["message"]

        too_big = server.handle(
            rpc("tools/call", {"name": "echo", "arguments": {"text": "hi", "count": 11}})
        )["error"]
        assert too_big["code"] == INVALID_PARAMS and "<= 10" in too_big["message"]

    def test_provider_exception_is_in_band(self, server_and_provider):
        server, _ = server_and_provider
        result = server.handle(rpc("tools/call", {"name": "boom", "arguments": {}}))["result"]
        assert result["isError"] is True
        assert "kaboom" in result["content"][0]["text"]

    def test_large_result_is_capped(self, server_and_provider):
        server, _ = server_and_provider
        result = server.handle(rpc("tools/call", {"name": "large", "arguments": {}}))[
            "result"
        ]
        text = result["content"][0]["text"]
        assert text.startswith("x" * MAX_RESULT_CHARS)
        assert "[truncated by agemem MCP server" in text
        assert "structuredContent" not in result

    def test_string_and_null_ids_are_echoed(self, server_and_provider):
        server, _ = server_and_provider
        assert server.handle(rpc("ping", request_id="abc"))["id"] == "abc"
        assert server.handle(rpc("ping", request_id=None))["id"] is None

    def test_batch_is_refused(self, server_and_provider):
        server, _ = server_and_provider
        error = server.handle([rpc("ping"), rpc("ping")])["error"]
        assert error["code"] == INVALID_REQUEST
        assert "batch" in error["message"]

    def test_invalid_envelopes(self, server_and_provider):
        server, _ = server_and_provider
        assert server.handle({"jsonrpc": "1.0", "id": 1, "method": "ping"})["error"][
            "code"
        ] == INVALID_REQUEST
        assert server.handle({"jsonrpc": "2.0", "id": 1})["error"]["code"] == INVALID_REQUEST
        assert server.handle({"jsonrpc": "2.0", "id": 1, "method": "ping", "params": []})[
            "error"
        ]["code"] == INVALID_PARAMS

    def test_tools_call_requires_arguments_object(self, server_and_provider):
        server, _ = server_and_provider
        error = server.handle(
            rpc("tools/call", {"name": "echo", "arguments": "nope"})
        )["error"]
        assert error["code"] == INVALID_PARAMS


class TestRegistry:
    def test_duplicate_provider_is_refused(self):
        registry = ToolRegistry()
        registry.register(RecordingProvider())
        with pytest.raises(DuplicateRegistrationError, match="already registered"):
            registry.register(RecordingProvider())

    def test_duplicate_tool_across_providers_is_refused(self):
        class Other(RecordingProvider):
            @property
            def name(self):
                return "other"

        registry = ToolRegistry()
        registry.register(RecordingProvider())
        with pytest.raises(DuplicateRegistrationError, match="tool 'echo'"):
            registry.register(Other())

    def test_invalid_tool_name_is_refused_at_spec_creation(self):
        with pytest.raises(ValueError, match="invalid tool name"):
            ToolSpec(name="bad name", description="")

    def test_validate_arguments_rejects_booleans_as_integers(self):
        from mcp_server.tools import validate_arguments

        schema = {"type": "object", "properties": {"n": {"type": "integer"}}}
        with pytest.raises(ToolArgumentError):
            validate_arguments(schema, {"n": True})

    def test_provider_returning_wrong_type_is_a_tool_error(self):
        class Broken(ToolProvider):
            @property
            def name(self):
                return "broken"

            def tool_specs(self):
                return (ToolSpec(name="x", description=""),)

            def call(self, tool_name, arguments, context):
                return "not a ToolResult"

        registry = ToolRegistry()
        registry.register(Broken())
        result = registry.call("x", {}, ToolContext())
        assert result.is_error and "non-ToolResult" in result.text


# ── Default providers with fake ports ────────────────────────────────────────


class FakeMemory:
    def __init__(self):
        self.calls = []

    def search(self, user_id, query, top_k):
        self.calls.append((user_id, query, top_k))
        return [
            MemoryHit(
                entry_id="e1",
                content="the refund policy is 30 days",
                score=0.9,
                tags=("policy",),
                source_turn=3,
            )
        ]

    def stats(self, user_id):
        return {"user_id": user_id, "ltm": {"entries": 7}, "stm": {"tokens": 12}}


class FakeCorpus:
    def list_documents(self, user_id):
        return {"documents": [{"doc_id": "d1", "title": "Doc"}], "count": 1}

    def search(self, user_id, query, max_results):
        return [{"doc_id": "d1", "title": "Doc", "snippet": query, "score": 0.5}]

    def read_document(self, user_id, doc_id, offset, limit):
        if doc_id == "missing":
            return "Error: Document 'missing' not found"
        return "body"


class FakeChat:
    def chat(self, user_id, message):
        return f"{user_id}:{message}"


def _default_server(memory=None, corpus=None, chat=None):
    from mcp_server.providers import ChatProvider, CorpusProvider, MemoryProvider

    registry = ToolRegistry()
    registry.register(MemoryProvider(memory or FakeMemory()))
    registry.register(CorpusProvider(corpus or FakeCorpus()))
    if chat is not False:
        registry.register(ChatProvider(chat or FakeChat()))
    return McpServer(registry)


class TestDefaultProviders:
    def test_tool_set(self):
        assert [spec.name for spec in _default_server().tool_specs()] == [
            "search_memory",
            "memory_stats",
            "list_documents",
            "search_corpus",
            "read_document",
            "chat",
        ]

    def test_search_memory_payload(self):
        memory = FakeMemory()
        server = _default_server(memory=memory)
        result = server.handle(
            rpc(
                "tools/call",
                {"name": "search_memory", "arguments": {"query": "refund", "top_k": 3}},
            ),
            ToolContext(user_id="alice"),
        )["result"]
        assert memory.calls == [("alice", "refund", 3)]
        assert result["structuredContent"]["count"] == 1
        assert result["structuredContent"]["results"][0]["tags"] == ["policy"]
        assert json.loads(result["content"][0]["text"])["query"] == "refund"

    def test_search_memory_bounds_are_enforced(self):
        server = _default_server()
        error = server.handle(
            rpc("tools/call", {"name": "search_memory", "arguments": {"query": "x", "top_k": 21}})
        )["error"]
        assert error["code"] == INVALID_PARAMS and "<= 20" in error["message"]

    def test_memory_stats(self):
        server = _default_server()
        result = server.handle(rpc("tools/call", {"name": "memory_stats", "arguments": {}}))[
            "result"
        ]
        assert result["structuredContent"]["ltm"]["entries"] == 7

    def test_corpus_tools(self):
        server = _default_server()
        listed = server.handle(
            rpc("tools/call", {"name": "list_documents", "arguments": {}})
        )["result"]
        assert listed["structuredContent"]["count"] == 1

        found = server.handle(
            rpc("tools/call", {"name": "search_corpus", "arguments": {"query": "hello"}})
        )["result"]
        assert found["structuredContent"]["results"][0]["doc_id"] == "d1"

        read = server.handle(
            rpc("tools/call", {"name": "read_document", "arguments": {"doc_id": "d1"}})
        )["result"]
        assert read["content"][0]["text"] == "body"

    def test_corpus_read_error_is_in_band(self):
        server = _default_server()
        result = server.handle(
            rpc(
                "tools/call",
                {"name": "read_document", "arguments": {"doc_id": "missing"}},
            )
        )["result"]
        assert result["isError"] is True
        assert "not found" in result["content"][0]["text"]

    def test_chat_forwards_user_and_message(self):
        server = _default_server()
        result = server.handle(
            rpc("tools/call", {"name": "chat", "arguments": {"message": "hello"}}),
            ToolContext(user_id="bob"),
        )["result"]
        assert result["content"][0]["text"] == "bob:hello"

    def test_chat_can_be_disabled(self):
        server = _default_server(chat=False)
        assert "chat" not in [spec.name for spec in server.tool_specs()]


# ── Adapters (no orchestrator, no embeddings) ────────────────────────────────


class FakeSessions:
    """Duck-typed session pool for adapter tests."""

    def __init__(self, corpus_root: Path, orchestrator=None):
        self.corpus_root = Path(corpus_root)
        self.orchestrator = orchestrator
        self.requested: list[str] = []

    def get(self, user_id):
        self.requested.append(user_id)
        if self.orchestrator is None:
            raise AssertionError("orchestrator must not be built for this call")
        return self.orchestrator

    def corpus_path(self, user_id):
        return self.corpus_root / "users" / user_id

    def global_corpus_path(self):
        return self.corpus_root


class FakeOrchestrator:
    def __init__(self):
        self.chat_messages = []

    def search_ltm(self, query, top_k, *, expand_query=None):
        return [
            SimpleNamespace(
                entry_id="e1",
                content=f"{query}!",
                similarity_score=0.75,
                tags=["t"],
                source_turn=2,
            )
        ][:top_k]

    def stm_stats(self):
        return SimpleNamespace(
            total_tokens=100,
            message_count=4,
            pinned_count=1,
            utilisation_ratio=0.25,
            overflow_risk=False,
        )

    def ltm_entry_count(self):
        return 9

    def chat(self, message):
        self.chat_messages.append(message)
        return f"answer:{message}"


class TestAdapters:
    def test_memory_adapter_maps_entries(self):
        orchestrator = FakeOrchestrator()
        adapter = OrchestratorMemory(FakeSessions(Path("/tmp"), orchestrator))
        hits = adapter.search("alice", "refund", 5)
        assert hits[0].entry_id == "e1"
        assert hits[0].score == 0.75
        assert hits[0].tags == ("t",)

        stats = adapter.stats("alice")
        assert stats["ltm"]["entries"] == 9
        assert stats["stm"]["tokens"] == 100

    def test_chat_adapter_delegates_to_orchestrator(self):
        orchestrator = FakeOrchestrator()
        adapter = OrchestratorChat(FakeSessions(Path("/tmp"), orchestrator))
        assert adapter.chat("alice", "ping") == "answer:ping"
        assert orchestrator.chat_messages == ["ping"]

    def test_corpus_adapter_reads_user_and_global_corpora(self, tmp_path):
        (tmp_path / "global.md").write_text(
            "---\ndoc_id: global_doc\ntitle: Global\n---\nhello world content\n",
            encoding="utf-8",
        )
        user_dir = tmp_path / "users" / "alice"
        user_dir.mkdir(parents=True)
        (user_dir / "user.md").write_text(
            "---\ndoc_id: user_doc\ntitle: User\n---\nhello private content\n",
            encoding="utf-8",
        )
        sessions = FakeSessions(tmp_path)
        corpus = CorpusFiles(sessions)

        listed = corpus.list_documents("alice")
        doc_ids = {doc["doc_id"] for doc in listed["documents"]}
        assert doc_ids == {"global_doc", "user_doc"}

        found = corpus.search("alice", "hello", 10)
        assert {row["doc_id"] for row in found} == {"global_doc", "user_doc"}
        assert "hello private" in corpus.read_document("alice", "user_doc", 0, 50)

    def test_session_pool_is_bounded_and_evicts_lru(self):
        built = []

        def build(key):
            built.append(key)
            return {"key": key}

        pool = BoundedSessionPool(build, max_sessions=2)
        pool.get("a")
        pool.get("b")
        pool.get("a")  # touch a, so b is oldest
        pool.get("c")  # evicts b
        assert len(pool) == 2
        pool.get("b")  # rebuilds b, evicts a
        assert built == ["a", "b", "c", "b"]

    def test_partition_validation(self):
        assert validate_partition("alice") == "alice"
        assert validate_partition("Org_2-9") == "Org_2-9"
        for invalid in ("", "../x", "a/b", "a b", "a" * 65):
            with pytest.raises(ValueError):
                validate_partition(invalid)

    def test_orchestrator_sessions_path_convention(self, tmp_path, monkeypatch):
        from core.factory import OrchestratorFactory

        seen = {}

        def fake_from_yaml(cls, persist_dir=None, yaml_path=None, **kwargs):
            seen["persist_dir"] = persist_dir
            seen["yaml_path"] = yaml_path
            return object()

        monkeypatch.setattr(OrchestratorFactory, "from_yaml", classmethod(fake_from_yaml))
        config = AgememYAMLConfig()
        config.memory.persist_dir = str(tmp_path / "memory")

        sessions = OrchestratorSessions(
            config, max_sessions=1, yaml_path=tmp_path / "config.yaml"
        )
        sessions.get("alice")

        assert seen["persist_dir"] == tmp_path / "memory" / "users" / "alice"
        assert seen["yaml_path"] == tmp_path / "config.yaml"
        assert sessions.corpus_path("alice") == Path("corpus") / "users" / "alice"


# ── Factory wiring ───────────────────────────────────────────────────────────


class TestFactory:
    def test_default_wiring_uses_ports(self, tmp_path):
        config = AgememYAMLConfig()
        sessions = FakeSessions(tmp_path)
        server = build_default_server(config, sessions=sessions)
        assert [spec.name for spec in server.tool_specs()] == [
            "search_memory",
            "memory_stats",
            "list_documents",
            "search_corpus",
            "read_document",
            "chat",
        ]

    def test_chat_disabled_and_extra_provider(self, tmp_path):
        class Extra(ToolProvider):
            @property
            def name(self):
                return "extra"

            def tool_specs(self):
                return (ToolSpec(name="extra_tool", description="extra"),)

            def call(self, tool_name, arguments, context):
                return ToolResult.ok("ok")

        config = AgememYAMLConfig()
        config.mcp.server.chat = False
        server = build_default_server(
            config, sessions=FakeSessions(tmp_path), extra_providers=[Extra()]
        )
        names = [spec.name for spec in server.tool_specs()]
        assert "chat" not in names
        assert names[-1] == "extra_tool"


# ── HTTP transport ──────────────────────────────────────────────────────────


def _http_client(
    monkeypatch,
    *,
    token: str | None = "s3cret",
    require_token: bool = True,
    default_user: str = "tester",
) -> tuple[TestClient, RecordingProvider]:
    if token is None:
        monkeypatch.delenv("TEST_MCP_TOKEN", raising=False)
    else:
        monkeypatch.setenv("TEST_MCP_TOKEN", token)
    server, provider = make_server()
    app = FastAPI()
    app.include_router(
        create_router(
            server,
            path="/mcp",
            token_env="TEST_MCP_TOKEN",
            require_token=require_token,
            default_user=default_user,
        )
    )
    return TestClient(app), provider


class TestHttpTransport:
    def test_missing_token_is_refused(self, monkeypatch):
        client, _ = _http_client(monkeypatch)
        response = client.post("/mcp", json=rpc("ping"))
        assert response.status_code == 401
        assert "bearer" in response.json()["detail"]

    def test_wrong_token_is_refused(self, monkeypatch):
        client, _ = _http_client(monkeypatch)
        response = client.post(
            "/mcp", json=rpc("ping"), headers={"Authorization": "Bearer nope"}
        )
        assert response.status_code == 401

    def test_missing_env_with_required_token_is_503(self, monkeypatch):
        client, _ = _http_client(monkeypatch, token=None, require_token=True)
        response = client.post(
            "/mcp", json=rpc("ping"), headers={"Authorization": "Bearer x"}
        )
        assert response.status_code == 503
        assert "TEST_MCP_TOKEN" in response.json()["detail"]

    def test_optional_token_allows_anonymous(self, monkeypatch):
        client, _ = _http_client(monkeypatch, token=None, require_token=False)
        assert client.post("/mcp", json=rpc("ping")).status_code == 200

    def test_roundtrip_and_header_user(self, monkeypatch):
        client, provider = _http_client(monkeypatch)
        response = client.post(
            "/mcp",
            json=rpc("tools/call", {"name": "echo", "arguments": {"text": "hi"}}),
            headers={
                "Authorization": "Bearer s3cret",
                "X-Agemem-User-ID": "alice",
            },
        )
        assert response.status_code == 200
        assert response.json()["result"]["structuredContent"]["user_id"] == "alice"
        assert provider.calls[0][2].metadata["transport"] == "http"

    def test_default_user_is_used(self, monkeypatch):
        client, _ = _http_client(monkeypatch)
        response = client.post(
            "/mcp",
            json=rpc("tools/call", {"name": "echo", "arguments": {"text": "hi"}}),
            headers={"Authorization": "Bearer s3cret"},
        )
        assert response.json()["result"]["structuredContent"]["user_id"] == "tester"

    def test_invalid_user_header_is_400(self, monkeypatch):
        client, _ = _http_client(monkeypatch)
        response = client.post(
            "/mcp",
            json=rpc("ping"),
            headers={
                "Authorization": "Bearer s3cret",
                "X-Agemem-User-ID": "../escape",
            },
        )
        assert response.status_code == 400
        assert response.json()["error"]["code"] == INVALID_REQUEST

    def test_notification_returns_202_without_body(self, monkeypatch):
        client, _ = _http_client(monkeypatch)
        response = client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "method": "notifications/initialized"},
            headers={"Authorization": "Bearer s3cret"},
        )
        assert response.status_code == 202
        assert response.content == b""

    def test_bad_json_is_400_with_parse_error(self, monkeypatch):
        client, _ = _http_client(monkeypatch)
        response = client.post(
            "/mcp",
            content="{not json",
            headers={
                "Authorization": "Bearer s3cret",
                "Content-Type": "application/json",
            },
        )
        assert response.status_code == 400
        assert response.json()["error"]["code"] == PARSE_ERROR

    def test_streaming_get_is_not_supported(self, monkeypatch):
        client, _ = _http_client(monkeypatch)
        response = client.get("/mcp", headers={"Authorization": "Bearer s3cret"})
        assert response.status_code == 405
        assert response.headers["allow"] == "POST"

    def test_path_must_start_with_slash(self):
        server, _ = make_server()
        with pytest.raises(ValueError, match="start with"):
            create_router(server, path="mcp")


# ── stdio transport ─────────────────────────────────────────────────────────


class TestStdioTransport:
    def test_roundtrip_ignores_notifications_and_reports_parse_errors(self):
        server, _ = make_server()
        lines = [
            json.dumps(rpc("initialize", {"protocolVersion": "2025-06-18"})),
            json.dumps(rpc("tools/list")),
            "{not json",
            json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
            json.dumps(
                rpc("tools/call", {"name": "echo", "arguments": {"text": "hi"}})
            ),
        ]
        stdout = io.StringIO()
        transport = StdioTransport(
            server,
            stdin=io.StringIO("\n".join(lines) + "\n"),
            stdout=stdout,
            context=ToolContext(user_id="stdio"),
        )
        transport.serve_forever()

        responses = [json.loads(line) for line in stdout.getvalue().splitlines()]
        assert len(responses) == 4
        assert responses[0]["result"]["serverInfo"]["name"] == "agemem"
        assert [tool["name"] for tool in responses[1]["result"]["tools"]] == [
            "echo",
            "boom",
            "large",
        ]
        assert responses[2]["error"]["code"] == PARSE_ERROR
        assert responses[3]["result"]["structuredContent"]["user_id"] == "stdio"

    def test_blank_lines_are_ignored(self):
        server, _ = make_server()
        stdout = io.StringIO()
        StdioTransport(
            server, stdin=io.StringIO("\n   \n"), stdout=stdout
        ).serve_forever()
        assert stdout.getvalue() == ""


class TestClientServerInterop:
    """The client from the previous commit can consume this server over a
    loopback transport (no sockets)."""

    def test_memory_stats_roundtrip(self):
        from tools.mcp_client import (
            McpCatalog,
            McpClient,
            McpServer as ClientServerSpec,
            McpToolSpec,
            McpTransport,
        )

        app_server = _default_server()

        class Loopback(McpTransport):
            def post(self, server, payload, token):
                response = app_server.handle(payload, ToolContext(user_id="alice"))
                return json.dumps(response), "application/json"

        spec = ClientServerSpec(
            id="agemem",
            title="AgeMem",
            url="http://loopback/mcp",
            tools=(
                McpToolSpec(name="memory_stats", description="stats", parameters={}),
            ),
        )
        client = McpClient(McpCatalog(servers=(spec,)), transport=Loopback())
        result = client.call(spec, spec.tools[0], {})

        assert not result.is_error
        assert json.loads(result.text)["ltm"]["entries"] == 7


# ── Config parsing ──────────────────────────────────────────────────────────


class TestMcpServerConfig:
    def test_defaults_are_off(self, tmp_path):
        path = tmp_path / "config.yaml"
        path.write_text("server:\n  port: 8010\n", encoding="utf-8")
        cfg = load_config(path)
        assert cfg.mcp.server.enabled is False
        assert cfg.mcp.server.path == "/mcp"
        assert cfg.mcp.server.require_token is True

    def test_server_section_is_parsed(self, tmp_path):
        path = tmp_path / "config.yaml"
        path.write_text(
            """
mcp:
  server:
    enabled: true
    path: "/agent/mcp"
    token_env: "MY_MCP_TOKEN"
    require_token: false
    default_user: "acme"
    max_sessions: 7
    chat: false
""",
            encoding="utf-8",
        )
        cfg = load_config(path)
        assert cfg.mcp.server.enabled is True
        assert cfg.mcp.server.path == "/agent/mcp"
        assert cfg.mcp.server.token_env == "MY_MCP_TOKEN"
        assert cfg.mcp.server.require_token is False
        assert cfg.mcp.server.default_user == "acme"
        assert cfg.mcp.server.max_sessions == 7
        assert cfg.mcp.server.chat is False

    def test_invalid_path_is_refused(self, tmp_path):
        path = tmp_path / "config.yaml"
        path.write_text("mcp:\n  server:\n    path: \"mcp\"\n", encoding="utf-8")
        with pytest.raises(ValueError, match="mcp.server.path"):
            load_config(path)

    def test_non_positive_sessions_is_refused(self, tmp_path):
        path = tmp_path / "config.yaml"
        path.write_text(
            "mcp:\n  server:\n    max_sessions: 0\n", encoding="utf-8"
        )
        with pytest.raises(ValueError, match="max_sessions"):
            load_config(path)
