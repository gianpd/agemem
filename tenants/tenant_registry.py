"""
tenants/tenant_registry.py
──────────────────────────
File-based tenant registry for multi-tenant API isolation.

Each tenant is a directory under `tenants/` containing:
  - tenant.yaml: name, system_prompt_path, tools (optional)
  - system-prompt.md (or any file referenced by system_prompt_path)

Usage:
    registry = TenantRegistry()
    config = registry.get("acme-corp")
    prompt = registry.load_system_prompt("acme-corp")
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import yaml


@dataclass
class TenantConfig:
    """Resolved configuration for a single tenant."""

    tenant_id: str
    name: str
    system_prompt_path: Path
    tools: dict[str, bool] | None = None
    llm: dict[str, str | int | float] | None = None  # Optional model override


class TenantNotFoundError(Exception):
    """Raised when a tenant_id is not found in the registry."""


class TenantRegistry:
    """Scans `tenants/*/tenant.yaml` files and provides lookup by tenant_id."""

    def __init__(self, tenants_dir: Path | None = None) -> None:
        self._tenants_dir = tenants_dir or Path(
            os.getenv("AGEMEM_TENANTS_DIR", "tenants")
        )
        self._cache: dict[str, TenantConfig] = {}
        self._loaded = False

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._cache.clear()

        if not self._tenants_dir.is_dir():
            self._loaded = True
            return

        for child in sorted(self._tenants_dir.iterdir()):
            if not child.is_dir() or child.name.startswith("_"):
                continue
            config_file = child / "tenant.yaml"
            if not config_file.exists():
                continue
            try:
                self._load_tenant(child.name, config_file)
            except Exception as e:
                print(f"[TenantRegistry] Failed to load {config_file}: {e}")

        self._loaded = True

    def _load_tenant(self, tenant_id: str, config_file: Path) -> None:
        with open(config_file) as f:
            raw = yaml.safe_load(f) or {}

        tenant_dir = config_file.parent

        # system_prompt_path: relative to tenant dir, default to system-prompt.md
        prompt_rel = raw.get("system_prompt_path", "system-prompt.md")
        prompt_path = (tenant_dir / prompt_rel).resolve()

        # tools: optional per-tenant tool overrides
        tools = raw.get("tools")

        # llm: optional per-tenant model override (model, temperature, max_tokens)
        llm = raw.get("llm")

        self._cache[tenant_id] = TenantConfig(
            tenant_id=tenant_id,
            name=raw.get("name", tenant_id),
            system_prompt_path=prompt_path,
            tools=tools,
            llm=llm,
        )

    def get(self, tenant_id: str) -> TenantConfig:
        """Get tenant config by ID. Raises TenantNotFoundError if missing."""
        self._ensure_loaded()
        if tenant_id not in self._cache:
            raise TenantNotFoundError(
                f"Tenant '{tenant_id}' not found. "
                f"Available: {list(self._cache.keys())}"
            )
        return self._cache[tenant_id]

    def list_tenants(self) -> list[str]:
        """Return all registered tenant IDs."""
        self._ensure_loaded()
        return list(self._cache.keys())

    def load_system_prompt(self, tenant_id: str) -> str:
        """Load and return the system prompt text for a tenant."""
        config = self.get(tenant_id)
        path = config.system_prompt_path
        if not path.exists():
            raise FileNotFoundError(
                f"System prompt not found at {path} for tenant '{tenant_id}'"
            )
        return path.read_text(encoding="utf-8").strip()

    def reload(self) -> None:
        """Force reload all tenant configs from disk."""
        self._loaded = False
        self._ensure_loaded()


# Module-level singleton
_registry: TenantRegistry | None = None


def get_registry() -> TenantRegistry:
    """Get or create the global tenant registry."""
    global _registry
    if _registry is None:
        _registry = TenantRegistry()
    return _registry
