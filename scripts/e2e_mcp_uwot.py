#!/usr/bin/env python3
"""End-to-end proof: the agemem API agent calls uwot over MCP.

Starts a fake OpenAI-compatible LLM and a real agemem API server (uvicorn)
with a temporary config, then posts one chat message through HTTP:

  fake LLM -> tool_call mcp__uwot__search_web -> live uwot MCP -> fake LLM

Asserts the API's own diagnostics report a successful MCP tool call, that the
LLM received the search output, and that the removed `web_search` tool is gone.

Requires network and UWOT_MCP_TOKEN (loaded from .env). Not part of the
offline unit suite — run it explicitly:

    .venv/bin/python scripts/e2e_mcp_uwot.py
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _completion(message: dict, finish_reason: str) -> dict:
    return {
        "id": "chatcmpl-e2e",
        "object": "chat.completion",
        "created": 0,
        "model": "e2e-fake",
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


def _fake_llm_server(state: dict, query: str) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("content-length", "0"))
            request = json.loads(self.rfile.read(length) or b"{}")
            messages = request.get("messages") or []
            tool_messages = [m for m in messages if m.get("role") == "tool"]
            state["calls"] += 1

            if not tool_messages:
                payload = _completion(
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_e2e_1",
                                "type": "function",
                                "function": {
                                    "name": "mcp__uwot__search_web",
                                    "arguments": json.dumps(
                                        {"query": query, "num_results": 3}
                                    ),
                                },
                            }
                        ],
                    },
                    "tool_calls",
                )
            else:
                state["tool_result"] = str(tool_messages[-1].get("content") or "")
                payload = _completion(
                    {"role": "assistant", "content": "E2E_MCP_OK"},
                    "stop",
                )

            body = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args) -> None:  # silence
            pass

    return ThreadingHTTPServer(("127.0.0.1", 0), Handler)


def _request_json(url: str, *, payload: dict | None = None, headers: dict | None = None, timeout: float = 180) -> dict:
    data = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", **(headers or {})},
        method="POST" if data is not None else "GET",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def _wait_for_api(proc: subprocess.Popen, url: str, log_path: Path) -> None:
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(
                f"API exited early ({proc.returncode}):\n{log_path.read_text()[-4000:]}"
            )
        try:
            with urllib.request.urlopen(url, timeout=1) as response:
                if response.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            pass
        time.sleep(0.5)
    raise RuntimeError(f"API did not become ready:\n{log_path.read_text()[-4000:]}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=0, help="agemem API port (default: free)")
    parser.add_argument(
        "--query", default="AgeMem agentic memory paper", help="search query the fake LLM asks for"
    )
    args = parser.parse_args()

    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env", override=False)
    except ImportError:
        pass

    token = (os.getenv("UWOT_MCP_TOKEN") or "").strip()
    if not token:
        print("FAIL: UWOT_MCP_TOKEN is not set (add it to .env)", file=sys.stderr)
        return 2

    import yaml

    api_port = args.port or _free_port()
    state = {"calls": 0, "tool_result": ""}
    fake = _fake_llm_server(state, args.query)
    threading.Thread(target=fake.serve_forever, daemon=True).start()
    fake_port = fake.server_address[1]

    tmp_dir = Path(tempfile.mkdtemp(prefix="agemem-e2e-mcp-"))
    cfg_path = tmp_dir / "config.yaml"
    log_path = tmp_dir / "api.log"
    user_id = f"e2e-mcp-{int(time.time())}"

    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    cfg.setdefault("llm", {}).update(
        {
            "base_url": f"http://127.0.0.1:{fake_port}/v1",
            "model": "e2e-fake",
            "api_key": "test",
            "max_tokens": 2048,
            "temperature": 0.0,
        }
    )
    cfg.setdefault("learning_scorer", {})["enabled"] = False
    cfg.setdefault("memory", {}).update(
        {
            "persist_dir": str(tmp_dir / "memory"),
            "enable_semantic_search": False,
            "enable_query_expansion": False,
        }
    )
    cfg.setdefault("server", {})["port"] = api_port
    cfg.setdefault("mcp", {}).update(
        {"enabled": True, "catalog": "mcp_servers/catalog.yaml"}
    )
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    env = os.environ.copy()
    env["AGEMEM_CONFIG"] = str(cfg_path)
    env["UWOT_MCP_TOKEN"] = token
    env["MCP_ENABLED"] = "true"

    proc: subprocess.Popen | None = None
    base = f"http://127.0.0.1:{api_port}"
    users: list[str] = []
    try:
        with open(log_path, "w", encoding="utf-8") as log:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "uvicorn",
                    "api.app:app",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(api_port),
                    "--log-level",
                    "warning",
                ],
                cwd=ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        _wait_for_api(proc, f"{base}/health", log_path)

        # The tool list is cache-independent; use a probe user for it.
        probe_user = f"e2e-mcp-probe-{int(time.time())}"
        users.append(probe_user)
        tools = [
            tool["name"]
            for tool in _request_json(
                f"{base}/api/v1/chat/tools",
                headers={"X-Agemem-User-ID": probe_user},
            )["tools"]
        ]
        print(f"tools: {len(tools)} available")
        if "mcp__uwot__search_web" not in tools or "mcp__uwot__scrape_url" not in tools:
            raise AssertionError(f"MCP uwot tools missing: {tools}")
        if "web_search" in tools:
            raise AssertionError("the removed web_search tool is still registered")

        last_failure = "no attempt ran"
        attempts = 3
        for attempt in range(1, attempts + 1):
            user_id = f"e2e-mcp-{int(time.time())}-{attempt}"
            users.append(user_id)
            state["calls"] = 0
            state["tool_result"] = ""

            started = time.monotonic()
            answer = _request_json(
                f"{base}/api/v1/chat",
                payload={"message": "Search the web for the AgeMem paper."},
                headers={"X-Agemem-User-ID": user_id},
                timeout=240,
            )
            elapsed = time.monotonic() - started

            calls = [
                call
                for call in answer.get("diagnostics", {}).get("tool_calls", [])
                if call.get("name") == "mcp__uwot__search_web"
            ]
            if not calls:
                last_failure = f"attempt {attempt}: no mcp__uwot__search_web call"
                print(f"  {last_failure}; retrying")
                continue
            call = calls[0]
            preview = call.get("result_preview") or ""
            tool_result = state["tool_result"]
            if not call.get("success") or "WEB SEARCH RESULTS" not in preview:
                last_failure = f"attempt {attempt}: tool preview {preview[:200]!r}"
                print(f"  {last_failure}; retrying")
                continue
            if answer.get("response") != "E2E_MCP_OK":
                last_failure = f"attempt {attempt}: final answer {answer.get('response')!r}"
                print(f"  {last_failure}; retrying")
                continue
            if "WEB SEARCH RESULTS" not in tool_result:
                last_failure = f"attempt {attempt}: LLM did not receive the search output"
                print(f"  {last_failure}; retrying")
                continue

            print("PASS e2e MCP uwot")
            print(f"  api      : {base} (user {user_id})")
            print(f"  tool     : mcp__uwot__search_web success=True in {call.get('duration_ms', 0):.0f} ms")
            print(f"  preview  : {preview[:140].replace(chr(10), ' ')}")
            print(f"  llm saw  : {len(tool_result)} chars of tool output")
            print(f"  chat     : {elapsed:.1f}s, fake LLM calls={state['calls']}")
            return 0

        raise AssertionError(last_failure)
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
        fake.shutdown()
        fake.server_close()
        shutil.rmtree(tmp_dir, ignore_errors=True)
        # The API hardcodes agent_memory/users/<id>; remove this run's scratch state.
        for user_id in users:
            shutil.rmtree(ROOT / "agent_memory" / "users" / user_id, ignore_errors=True)
            shutil.rmtree(ROOT / "corpus" / "users" / user_id, ignore_errors=True)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001
        print(f"FAIL: {exc}", file=sys.stderr)
        sys.exit(1)
