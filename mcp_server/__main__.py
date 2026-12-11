"""Console entry point: ``python -m mcp_server`` / ``agemem-mcp``.

The default transport is stdio, the MCP norm for locally launched servers.
The HTTP transport is served by the AgeMem FastAPI app (``POST /mcp``) when
``mcp.server.enabled`` is true; this entry point only starts stdio.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from dotenv import load_dotenv

from mcp_server.adapters import validate_partition
from mcp_server.factory import build_default_server
from mcp_server.stdio import StdioTransport
from mcp_server.tools import ToolContext


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="agemem-mcp",
        description="AgeMem MCP server over stdio (JSON-RPC 2.0).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="YAML config path (default: AGEMEM_CONFIG or config.yaml).",
    )
    parser.add_argument(
        "--user",
        default=None,
        help="Memory partition for this process (default: mcp.server.default_user).",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    # stdout is the protocol channel: every log line must go to stderr.
    logging.basicConfig(
        stream=sys.stderr,
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    load_dotenv(override=True)

    from core.yaml_config import find_config_path, load_config

    config_path = args.config or find_config_path()
    config = load_config(config_path)
    user_id = args.user or config.mcp.server.default_user
    try:
        validate_partition(user_id)
    except ValueError as error:
        logging.getLogger(__name__).error("invalid --user: %s", error)
        return 2

    server = build_default_server(config, yaml_path=config_path)
    logging.getLogger(__name__).info(
        "[mcp-server] stdio ready: %d tools, user=%s", server.tool_count, user_id
    )

    try:
        StdioTransport(
            server,
            context=ToolContext(user_id=user_id, metadata={"transport": "stdio"}),
        ).serve_forever()
    except KeyboardInterrupt:
        logging.getLogger(__name__).info("[mcp-server] interrupted")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
