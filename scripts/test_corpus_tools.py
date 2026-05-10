#!/usr/bin/env python3
"""
Test script for grep_corpus and search_metadata tools.

Uses the Agemem ToolExecutor — the same codepath the agent uses when a user chats —
to search the production corpus for Italian procurement-related terms.

Key behavioural difference between the two tools:
  - grep_corpus: searches document BODY TEXT using regex (| = alternation)
  - search_metadata: searches YAML FRONTMATTER only, using literal substring match
"""

import json
import sys
from pathlib import Path
from unittest.mock import Mock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.config import AgememConfig, CORPUS
from agents.tool_executor import ToolExecutor


def build_executor(
    corpus_path: Path | None = None,
    global_corpus_path: Path | None = None,
) -> ToolExecutor:
    """Create a ToolExecutor with mock STM/LTM/LLM dependencies.

    Corpus tools are pure file-system operations — they do not touch STM, LTM,
    or the LLM. Lightweight mocks satisfy the ToolExecutor constructor.
    """
    return ToolExecutor(
        stm=Mock(),
        ltm=Mock(),
        llm=Mock(),
        config=AgememConfig(),
        corpus_path=corpus_path,
        global_corpus_path=global_corpus_path,
    )


def run_tool(executor: ToolExecutor, name: str, arguments: dict) -> str:
    """Execute a tool via the ToolExecutor and print the result."""
    print(f"\n{'=' * 72}")
    print(f"Tool name: {name}")
    print(f"Raw arguments: {json.dumps(arguments, ensure_ascii=False)}")
    print(f"{'=' * 72}")

    result = executor.execute(name, arguments)

    print(f"Success: {result.success}")
    print(f"Duration: {result.duration_ms:.1f} ms")
    print(f"{'-' * 72}")
    print(result.output)
    print(f"{'-' * 72}")
    return result.output


def main() -> None:
    corpus_path = CORPUS.resolve()
    print(f"Corpus directory: {corpus_path}")
    print(f"Documents found : {len(list(corpus_path.glob('*.md')))}")

    executor = build_executor(corpus_path=corpus_path)

    # ── grep_corpus — body text, regex ───────────────────────────────────────
    run_tool(
        executor,
        "grep_corpus",
        {
            "pattern": "Roma Capitale|Città metropolitana|Stazione Unica Appaltante|SUA",
            "context_lines": 3,
        },
    )

    # ── search_metadata — frontmatter, literal substring ─────────────────────
    # The | characters are NOT regex alternation here; the entire string is
    # searched as a literal substring in YAML frontmatter blocks.
    run_tool(
        executor,
        "search_metadata",
        {"keyword": "Roma Capitale|Città metropolitana|bando|gara"},
    )

    # ── search_metadata — single keyword that exists in frontmatter ──────────
    run_tool(
        executor,
        "search_metadata",
        {"keyword": "appalti"},
    )

    # ── search_metadata — another frontmatter term ───────────────────────────
    run_tool(
        executor,
        "search_metadata",
        {"keyword": "gara"},
    )


if __name__ == "__main__":
    main()
