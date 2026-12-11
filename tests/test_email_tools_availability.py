"""
tests/test_email_tools_availability.py
───────────────────────────────────────
Verify email tool availability across all three entry points:
  - REPL (OrchestratorFactory.build)
  - API (resolve_tool_list from YAML)
  - tgbot (proxies API)

Coverage
────────
  T01  REPL path includes 6 email tools when IONOS_EMAIL + IONOS_PASSWORD env vars set
  T02  REPL path excludes email tools when env vars are not set
  T03  YAML/API path includes email tools when email.enabled is true
  T04  YAML/API path excludes email tools when email.enabled is false
  T05  YAML/API path includes email tools when tools.email override is true
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import yaml


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_config_yaml(email_enabled: bool, tools_email: bool | None = None) -> Path:
    """Create a temporary config.yaml with specified email settings."""
    config = {
        "server": {"host": "0.0.0.0", "port": 8010},
        "llm": {
            "base_url": "http://localhost:8080",
            "model": "test-model",
            "max_tokens": 2048,
            "temperature": 0.1,
        },
        "learning_scorer": {"enabled": False},
        "tools": {
            "web_search": False,
            "browser": False,
            "corpus": False,
            "introspection": False,
        },
        "memory": {"persist_dir": "agent_memory", "stm_token_limit": 6000},
        "search": {"uwot_enabled": False},
        "browser": {},
        "email": {
            "enabled": email_enabled,
            "address": "test@example.com",
            "password": "secret",
        },
    }
    if tools_email is not None:
        config["tools"]["email"] = tools_email

    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False)
    yaml.dump(config, tmp)
    tmp.close()
    return Path(tmp.name)


def _has_email_tools(tools: list[dict]) -> bool:
    """Check if email tools are present in a tool definition list."""
    names = {t["function"]["name"] for t in tools}
    return {"read_emails", "fetch_email_by_uid", "read_sent_emails",
            "list_email_folders", "send_email", "reply_to_email"}.issubset(names)


# ── Tests ─────────────────────────────────────────────────────────────────────


class TestEmailToolsAvailability(unittest.TestCase):
    """T01–T05: Email tool availability across all entry points."""

    # ── T01–T02: REPL path (OrchestratorFactory._resolve_tools) ──────────

    def test_T01_repl_path_includes_email_with_env_vars(self):
        """T01: REPL path includes email tools when IONOS_EMAIL + IONOS_PASSWORD are set."""
        # Temporarily set env vars
        os.environ["IONOS_EMAIL"] = "user@example.com"
        os.environ["IONOS_PASSWORD"] = "secret123"

        try:
            from core.factory import OrchestratorFactory
            tools = OrchestratorFactory._resolve_tools(None, include_web_tools=False)
            self.assertTrue(
                _has_email_tools(tools),
                f"Expected email tools (read_emails, send_email, reply_to_email) "
                f"in tool list but got: {[t['function']['name'] for t in tools]}"
            )
        finally:
            del os.environ["IONOS_EMAIL"]
            del os.environ["IONOS_PASSWORD"]

    def test_T02_repl_path_excludes_email_without_env_vars(self):
        """T02: REPL path excludes email tools when env vars are not set."""
        # Ensure env vars are not set
        os.environ.pop("IONOS_EMAIL", None)
        os.environ.pop("IONOS_PASSWORD", None)

        from core.factory import OrchestratorFactory
        tools = OrchestratorFactory._resolve_tools(None, include_web_tools=False)
        self.assertFalse(
            _has_email_tools(tools),
            f"Email tools should NOT be present without env vars, "
            f"but got: {[t['function']['name'] for t in tools]}"
        )

    # ── T03–T04: YAML/API path (resolve_tool_list) ───────────────────────

    def test_T03_yaml_path_includes_email_when_enabled(self):
        """T03: YAML path includes email tools when email.enabled is true."""
        config_path = _make_config_yaml(email_enabled=True)

        try:
            from core.yaml_config import load_config, resolve_tool_list
            cfg = load_config(config_path)
            tools = resolve_tool_list(cfg)
            self.assertTrue(
                _has_email_tools(tools),
                f"Expected email tools when email.enabled=true, "
                f"but got: {[t['function']['name'] for t in tools]}"
            )
        finally:
            config_path.unlink()

    def test_T04_yaml_path_excludes_email_when_disabled(self):
        """T04: YAML path excludes email tools when email.enabled is false."""
        config_path = _make_config_yaml(email_enabled=False)

        try:
            from core.yaml_config import load_config, resolve_tool_list
            cfg = load_config(config_path)
            tools = resolve_tool_list(cfg)
            self.assertFalse(
                _has_email_tools(tools),
                f"Email tools should NOT be present when email.enabled=false, "
                f"but got: {[t['function']['name'] for t in tools]}"
            )
        finally:
            config_path.unlink()

    def test_T05_yaml_path_includes_email_with_tools_override(self):
        """T05: YAML path includes email tools when tools.email is explicitly true."""
        config_path = _make_config_yaml(email_enabled=False, tools_email=True)

        try:
            from core.yaml_config import load_config, resolve_tool_list
            cfg = load_config(config_path)
            tools = resolve_tool_list(cfg)
            self.assertTrue(
                _has_email_tools(tools),
                f"Expected email tools when tools.email=true, "
                f"but got: {[t['function']['name'] for t in tools]}"
            )
        finally:
            config_path.unlink()


if __name__ == "__main__":
    unittest.main()
