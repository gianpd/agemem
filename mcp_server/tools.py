"""Tool contracts, argument validation and the provider registry.

Design:
    * ``ToolProvider`` is the extension point: one provider groups the tools of
      one domain and owns their JSON schemas.
    * ``ToolRegistry`` is the only place that resolves a model-facing tool name
      and applies cross-cutting rules (unique names, argument validation,
      error isolation, output caps).
    * Providers depend on the small ``ports`` protocols, never on transports.

Adding a tool:
    1. implement ``ToolProvider`` (or a new method on an existing domain);
    2. declare a ``ToolSpec`` with a JSON schema;
    3. register the provider in ``mcp_server.factory.build_default_server``.
"""

from __future__ import annotations

import json
import logging
import re
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

TOOL_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

#: Hard cap for one tool's textual answer. Agents pay for these tokens.
MAX_RESULT_CHARS = 100_000
TRUNCATION_MARKER = "\n\n[truncated by agemem MCP server at {limit} characters]"


class ToolArgumentError(ValueError):
    """Invalid tool arguments — surfaced as JSON-RPC ``-32602``."""


class UnknownToolError(KeyError):
    """The requested tool is not registered — surfaced as JSON-RPC ``-32602``."""


class DuplicateRegistrationError(ValueError):
    """A provider or tool name is already registered."""


@dataclass(frozen=True)
class ToolSpec:
    """One tool as advertised by ``tools/list``."""

    name: str
    description: str
    input_schema: Mapping[str, Any] = field(
        default_factory=lambda: {"type": "object", "properties": {}}
    )

    def __post_init__(self) -> None:
        if not TOOL_NAME_RE.match(self.name):
            raise ValueError(
                f"invalid tool name {self.name!r} "
                "(letters, digits, '_', '-', max 64 chars)"
            )
        if not isinstance(self.input_schema, Mapping):
            raise ValueError(f"tool {self.name!r}: input_schema must be a mapping")

    def to_wire(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": dict(self.input_schema),
        }


@dataclass(frozen=True)
class ToolResult:
    """Outcome of a tool call, already shaped for MCP ``tools/call``."""

    text: str
    structured: Mapping[str, Any] | None = None
    is_error: bool = False

    @classmethod
    def ok(
        cls, text: str, structured: Mapping[str, Any] | None = None
    ) -> "ToolResult":
        return cls(text=text, structured=structured)

    @classmethod
    def error(
        cls, message: str, structured: Mapping[str, Any] | None = None
    ) -> "ToolResult":
        return cls(text=message, structured=structured, is_error=True)

    def capped(self, limit: int = MAX_RESULT_CHARS) -> "ToolResult":
        """Bound the text a client can be forced to ingest.

        When the text is truncated, ``structuredContent`` is dropped too: it
        would duplicate the same oversized payload.
        """
        if len(self.text) <= limit:
            return self
        text = self.text[:limit] + TRUNCATION_MARKER.format(limit=limit)
        return ToolResult(text=text, is_error=self.is_error)

    def to_wire(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "content": [{"type": "text", "text": self.text or ""}],
        }
        if self.structured is not None:
            payload["structuredContent"] = dict(self.structured)
        if self.is_error:
            payload["isError"] = True
        return payload


@dataclass(frozen=True)
class ToolContext:
    """Per-request identity.

    ``user_id`` selects the isolated memory/corpus partition, mirroring the
    ``X-Agemem-User-ID`` header of the REST API. ``metadata`` is an extension
    bag for transports (client address, transport name, tenant headers, ...).
    """

    user_id: str = "mcp"
    metadata: Mapping[str, Any] = field(default_factory=dict)


class ToolProvider(ABC):
    """A group of tools owned by one domain.

    Implementations are pure adapters: they validate domain inputs, call a
    port and format the result. Transport, authentication and JSON-RPC
    concerns stay outside.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Stable provider id used in logs and duplicate checks."""

    @abstractmethod
    def tool_specs(self) -> Sequence[ToolSpec]:
        """Tools exposed by this provider."""

    @abstractmethod
    def call(
        self,
        tool_name: str,
        arguments: Mapping[str, Any],
        context: ToolContext,
    ) -> ToolResult:
        """Execute ``tool_name``; raise for invalid arguments, return errors in-band."""


def _json_type_error(name: str, expected: str) -> ToolArgumentError:
    return ToolArgumentError(f"argument '{name}' must be a {expected}")


def _check_scalar(name: str, value: Any, spec: Mapping[str, Any]) -> None:
    expected = spec.get("type")
    if expected == "string" and not isinstance(value, str):
        raise _json_type_error(name, "string")
    if expected == "integer" and (isinstance(value, bool) or not isinstance(value, int)):
        raise _json_type_error(name, "integer")
    if expected == "number" and (
        isinstance(value, bool) or not isinstance(value, (int, float))
    ):
        raise _json_type_error(name, "number")
    if expected == "boolean" and not isinstance(value, bool):
        raise _json_type_error(name, "boolean")
    if expected == "array" and not isinstance(value, list):
        raise _json_type_error(name, "array")
    if expected == "object" and not isinstance(value, dict):
        raise _json_type_error(name, "object")

    enum = spec.get("enum")
    if isinstance(enum, list) and value not in enum:
        raise ToolArgumentError(
            f"argument '{name}' must be one of {enum!r} (got {value!r})"
        )
    if isinstance(value, str):
        if "minLength" in spec and len(value) < spec["minLength"]:
            raise ToolArgumentError(
                f"argument '{name}' must be at least {spec['minLength']} characters"
            )
        if "maxLength" in spec and len(value) > spec["maxLength"]:
            raise ToolArgumentError(
                f"argument '{name}' must be at most {spec['maxLength']} characters"
            )
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in spec and value < spec["minimum"]:
            raise ToolArgumentError(
                f"argument '{name}' must be >= {spec['minimum']} (got {value})"
            )
        if "maximum" in spec and value > spec["maximum"]:
            raise ToolArgumentError(
                f"argument '{name}' must be <= {spec['maximum']} (got {value})"
            )
    if isinstance(value, list):
        if "minItems" in spec and len(value) < spec["minItems"]:
            raise ToolArgumentError(
                f"argument '{name}' must contain at least {spec['minItems']} items"
            )
        if "maxItems" in spec and len(value) > spec["maxItems"]:
            raise ToolArgumentError(
                f"argument '{name}' must contain at most {spec['maxItems']} items"
            )


def validate_arguments(
    schema: Mapping[str, Any], arguments: Mapping[str, Any] | None
) -> dict[str, Any]:
    """Validate ``arguments`` against the subset of JSON Schema we advertise.

    Only the keywords used by our ``ToolSpec``s are enforced. Unknown keys are
    kept (and ignored by providers), matching ``additionalProperties: true``.
    """
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, Mapping):
        raise ToolArgumentError("arguments must be an object")

    properties = schema.get("properties") or {}
    if not isinstance(properties, Mapping):
        properties = {}

    required = schema.get("required") or []
    missing = [key for key in required if key not in arguments]
    if missing:
        raise ToolArgumentError(f"missing required argument(s): {', '.join(missing)}")

    validated = dict(arguments)
    for key, value in validated.items():
        spec = properties.get(key)
        if isinstance(spec, Mapping):
            _check_scalar(key, value, spec)
    return validated


class ToolRegistry:
    """Name -> (provider, spec) resolver with a stable ordering."""

    def __init__(self) -> None:
        self._providers: dict[str, ToolProvider] = {}
        self._tools: dict[str, tuple[ToolProvider, ToolSpec]] = {}

    def register(self, provider: ToolProvider) -> None:
        provider_name = getattr(provider, "name", "")
        if not isinstance(provider_name, str) or not provider_name:
            raise DuplicateRegistrationError("a provider needs a non-empty name")
        if provider_name in self._providers:
            raise DuplicateRegistrationError(
                f"provider {provider_name!r} is already registered"
            )

        specs = list(provider.tool_specs())
        if not specs:
            raise DuplicateRegistrationError(
                f"provider {provider_name!r} exposes no tools"
            )
        for spec in specs:
            if spec.name in self._tools:
                owner = self._tools[spec.name][0].name
                raise DuplicateRegistrationError(
                    f"tool {spec.name!r} is already registered by provider {owner!r}"
                )

        self._providers[provider_name] = provider
        for spec in specs:
            self._tools[spec.name] = (provider, spec)

    def specs(self) -> tuple[ToolSpec, ...]:
        return tuple(spec for _, spec in self._tools.values())

    def call(
        self,
        tool_name: str,
        arguments: Mapping[str, Any] | None,
        context: ToolContext,
    ) -> ToolResult:
        try:
            provider, spec = self._tools[tool_name]
        except KeyError:
            raise UnknownToolError(f"unknown tool: {tool_name!r}") from None

        validated = validate_arguments(spec.input_schema, arguments)
        try:
            result = provider.call(tool_name, validated, context)
        except ToolArgumentError:
            raise
        except Exception as exc:  # noqa: BLE001 - tool errors must not kill the server
            logger.exception("[mcp-server] tool %s failed", tool_name)
            return ToolResult.error(f"{tool_name} failed: {exc}")

        if not isinstance(result, ToolResult):
            logger.error(
                "[mcp-server] provider %s returned %s for %s, expected ToolResult",
                provider.name,
                type(result).__name__,
                tool_name,
            )
            return ToolResult.error(f"{tool_name} failed: provider returned a non-ToolResult")
        return result.capped()


def json_text(payload: Mapping[str, Any] | Sequence[Any]) -> str:
    """Deterministic human-readable JSON for tool answers."""
    return json.dumps(payload, ensure_ascii=False, indent=2)
