"""Tests for multi-tenant isolation and tenant registry."""

import tempfile
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import yaml

from tenants.tenant_registry import TenantConfig, TenantRegistry, TenantNotFoundError


def _write_tenant(
    tenants_dir: Path,
    tenant_id: str,
    name: str,
    prompt_text: str,
    persist_dir: str | None = None,
) -> None:
    """Helper: write a tenant directory with config and system prompt."""
    tenant_dir = tenants_dir / tenant_id
    tenant_dir.mkdir(parents=True, exist_ok=True)

    config = {"name": name, "system_prompt_path": "system-prompt.md"}
    if persist_dir:
        config["persist_dir"] = persist_dir

    (tenant_dir / "tenant.yaml").write_text(yaml.dump(config), encoding="utf-8")
    (tenant_dir / "system-prompt.md").write_text(prompt_text, encoding="utf-8")


def _mock_llm(response: str = "Mock response"):
    """Returns a LLMClient whose underlying client always returns `response`."""
    from agents.llm_client import LLMClient

    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = MagicMock(
        choices=[MagicMock(message=MagicMock(content=response))]
    )
    return LLMClient(mock_client, default_model="test-model")


class TestTenantRegistry:
    def test_loads_tenants_from_directory(self, tmp_path):
        tenants_dir = tmp_path / "tenants"
        _write_tenant(tenants_dir, "acme", "Acme Corp", "You are Acme's assistant.")
        _write_tenant(tenants_dir, "beta", "Beta Inc", "You are Beta's assistant.")

        registry = TenantRegistry(tenants_dir)
        assert set(registry.list_tenants()) == {"acme", "beta"}

    def test_get_returns_correct_config(self, tmp_path):
        tenants_dir = tmp_path / "tenants"
        _write_tenant(
            tenants_dir, "acme", "Acme Corp", "Hello", persist_dir="/tmp/acme"
        )

        registry = TenantRegistry(tenants_dir)
        config = registry.get("acme")

        assert config.tenant_id == "acme"
        assert config.name == "Acme Corp"
        assert config.persist_dir == Path("/tmp/acme")
        assert config.system_prompt_path.exists()

    def test_get_default_persist_dir(self, tmp_path):
        tenants_dir = tmp_path / "tenants"
        _write_tenant(tenants_dir, "acme", "Acme", "Hello")

        registry = TenantRegistry(tenants_dir)
        config = registry.get("acme")

        assert config.persist_dir == Path("agent_memory/tenants/acme")

    def test_get_unknown_tenant_raises(self, tmp_path):
        registry = TenantRegistry(tmp_path / "tenants")
        with pytest.raises(TenantNotFoundError, match="not-found"):
            registry.get("not-found")

    def test_load_system_prompt(self, tmp_path):
        tenants_dir = tmp_path / "tenants"
        _write_tenant(tenants_dir, "acme", "Acme", "You are Acme's assistant.")

        registry = TenantRegistry(tenants_dir)
        prompt = registry.load_system_prompt("acme")

        assert prompt == "You are Acme's assistant."

    def test_missing_prompt_file_raises(self, tmp_path):
        tenants_dir = tmp_path / "tenants" / "acme"
        tenants_dir.mkdir(parents=True)
        (tenants_dir / "tenant.yaml").write_text(
            yaml.dump({"name": "Acme", "system_prompt_path": "nonexistent.md"}),
            encoding="utf-8",
        )

        registry = TenantRegistry(tenants_dir.parent)
        with pytest.raises(FileNotFoundError):
            registry.load_system_prompt("acme")

    def test_skips_underscore_prefixed_dirs(self, tmp_path):
        tenants_dir = tmp_path / "tenants"
        _write_tenant(tenants_dir, "acme", "Acme", "Hello")
        _write_tenant(tenants_dir, "_template", "Template", "Template prompt")

        registry = TenantRegistry(tenants_dir)
        assert "_template" not in registry.list_tenants()
        assert "acme" in registry.list_tenants()

    def test_reload_picks_up_new_tenants(self, tmp_path):
        tenants_dir = tmp_path / "tenants"
        _write_tenant(tenants_dir, "acme", "Acme", "Hello")

        registry = TenantRegistry(tenants_dir)
        assert registry.list_tenants() == ["acme"]

        _write_tenant(tenants_dir, "beta", "Beta", "Hello Beta")
        registry.reload()

        assert set(registry.list_tenants()) == {"acme", "beta"}


class TestTenantOrchestratorIsolation:
    def test_each_tenant_gets_separate_persist_dir(self, tmp_path):
        from core.factory import OrchestratorFactory

        tenants_dir = tmp_path / "tenants"
        _write_tenant(
            tenants_dir, "tenant-a", "A", "You are Tenant A."
        )
        _write_tenant(
            tenants_dir, "tenant-b", "B", "You are Tenant B."
        )

        registry = TenantRegistry(tenants_dir)
        mock = _mock_llm()

        dir_a = tmp_path / "memory" / "tenant-a"
        dir_b = tmp_path / "memory" / "tenant-b"

        orch_a = OrchestratorFactory.build(
            llm_client=mock, persist_dir=dir_a, use_learning_scorer=False, include_web_tools=False
        )
        orch_a._stm.update_pinned_system_message(
            registry.load_system_prompt("tenant-a")
        )

        orch_b = OrchestratorFactory.build(
            llm_client=mock, persist_dir=dir_b, use_learning_scorer=False, include_web_tools=False
        )
        orch_b._stm.update_pinned_system_message(
            registry.load_system_prompt("tenant-b")
        )

        # Verify separate persist dirs
        assert orch_a._config.PERSIST_DIR == str(dir_a)
        assert orch_b._config.PERSIST_DIR == str(dir_b)

        # Verify system prompts are different
        prompt_a = ""
        prompt_b = ""
        for msg in orch_a._stm.messages():
            if msg.role == "system" and msg.is_pinned:
                prompt_a = msg.content
                break
        for msg in orch_b._stm.messages():
            if msg.role == "system" and msg.is_pinned:
                prompt_b = msg.content
                break

        assert "Tenant A" in prompt_a
        assert "Tenant B" in prompt_b
        assert prompt_a != prompt_b

    def test_tenant_stm_ltm_isolation(self, tmp_path):
        """Verify STM and LTM are fully isolated between tenants."""
        from core.factory import OrchestratorFactory

        mock = _mock_llm("Test response")

        dir_a = tmp_path / "tenant-a"
        dir_b = tmp_path / "tenant-b"

        orch_a = OrchestratorFactory.build(
            llm_client=mock, persist_dir=dir_a, use_learning_scorer=False, include_web_tools=False
        )
        orch_b = OrchestratorFactory.build(
            llm_client=mock, persist_dir=dir_b, use_learning_scorer=False, include_web_tools=False
        )

        # Write data to tenant A's LTM
        orch_a._ltm.add("Tenant A secret data", learning_score=0.9, source_turn=1)

        # Verify tenant B cannot see tenant A's data
        assert len(orch_b.ltm_snapshot()) == 0
        assert len(orch_a.ltm_snapshot()) == 1

        # Verify STM isolation
        assert orch_a._stm_persist_path != orch_b._stm_persist_path
