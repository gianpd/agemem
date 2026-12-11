#!/usr/bin/env python3
"""
parse_logs_to_seeds.py
──────────────────────
Converts agemem debug.log files into seed JSONL for the distilled-pipeline.

Parses the structured debug logs to extract:
- System prompts
- User messages
- Tool call chains (name, arguments, results, timing)
- Final assistant responses

Outputs seeds in OpenAI chat format with [Reasoning]/[Answer] tags,
ready for the distilled-pipeline's SeedLoader.

Usage:
    python scripts/parse_logs_to_seeds.py --log-dir logs/ --output seeds.jsonl
    python scripts/parse_logs_to_seeds.py --log-file logs/debug.log --dry-run
"""

import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


# ── Tool categories ──────────────────────────────────────────────────────────

CORPUS_TOOLS = {
    "list_documents", "search_metadata", "grep_corpus",
    "read_document", "read_lines", "ingest_document",
}

PERSISTENCE_TOOLS = {
    "force_memory_persistence", "validate_memory_commit",
    "assess_persistence_need", "log_persistence_failure",
}

INTROSPECTION_TOOLS = {
    "assess_conversation_drift", "are_you_ready_to_get_in_context_ltm",
    "paraphrase_for_coverage", "trigger_contextual_ltm_retrieval",
    "validate_ltm_relevance", "refine_retrieval_target",
    "log_retrieval_decision",
}

EXTERNAL_TOOLS = {
    "fetch_url", "write_file",
}

BROWSER_TOOLS = {
    "browser_navigate", "browser_click", "browser_scroll",
    "browser_type", "browser_press", "browser_read_page",
    "browser_screenshot", "browser_close",
}

ALL_TOOLS = CORPUS_TOOLS | PERSISTENCE_TOOLS | INTROSPECTION_TOOLS | EXTERNAL_TOOLS | BROWSER_TOOLS


# ── Data structures ──────────────────────────────────────────────────────────

@dataclass
class ToolCall:
    name: str
    arguments: str  # raw JSON string
    status: str = "OK"
    result_preview: str = ""
    duration_ms: float = 0.0
    has_error: bool = False


@dataclass
class Turn:
    log_file: str
    timestamp: str
    model: str
    system_prompt: str
    user_message: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    final_response: str = ""
    final_response_empty: bool = True


# ── Parsing ──────────────────────────────────────────────────────────────────

def find_log_files(log_dir: Path) -> list[Path]:
    """Find all debug.log files including rotated ones."""
    files = sorted(log_dir.glob("debug.log*"))
    # Exclude _debug.log (test log)
    files = [f for f in files if f.name != "_debug.log"]
    return files


def parse_log_file(path: Path) -> list[Turn]:
    """Parse a single debug.log file into a list of Turns.

    Uses a two-pass approach:
    1. Read all lines and find turn boundaries (LLM_CALL lines followed by
       "Context: 2 messages total" within the next 3 lines).
    2. Split into turn blocks and parse each one.
    """
    current_file = path.name

    with open(path, "r", encoding="utf-8", errors="replace") as f:
        all_lines = [line.rstrip("\n") for line in f]

    # Pass 1: Find turn start indices.
    # A new turn starts at an [LLM_CALL] line where the next few lines
    # contain "Context: 2 messages total" (fresh conversation: system + user only).
    # We accept both "New messages" and "No new messages" variants, since
    # the tracer may not re-log messages across calls in the same session.
    turn_starts: list[int] = []
    for i, line in enumerate(all_lines):
        if "[LLM_CALL]" in line:
            # Look ahead up to 3 lines for the context line
            for j in range(i + 1, min(i + 4, len(all_lines))):
                if "Context: 2 messages total" in all_lines[j]:
                    turn_starts.append(i)
                    break

    if not turn_starts:
        return []

    # Pass 2: Split into blocks and parse each.
    turns: list[Turn] = []
    for idx, start in enumerate(turn_starts):
        end = turn_starts[idx + 1] if idx + 1 < len(turn_starts) else len(all_lines)
        block = all_lines[start:end]
        turn = _parse_turn_block(block, current_file)
        if turn:
            turns.append(turn)

    # Pass 3: Propagate system prompts from preceding turns (they rarely change).
    # Do NOT propagate user messages — if we couldn't extract the user message
    # from context or QUERY_EXPANSION, the turn will be filtered out.
    last_system = ""
    for turn in turns:
        if turn.system_prompt:
            last_system = turn.system_prompt
        else:
            turn.system_prompt = last_system

    return turns


def _parse_turn_block(lines: list[str], log_file: str) -> Optional[Turn]:
    """Parse a block of lines representing one conversation turn."""
    if not lines:
        return None

    # Extract components
    system_prompt = ""
    user_message = ""
    model = "unknown"
    timestamp = ""
    tool_calls: list[ToolCall] = []
    final_response = ""
    final_response_empty = True

    # Extract timestamp from first line
    ts_match = re.search(r"\[(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})", lines[0])
    if ts_match:
        timestamp = ts_match.group(1)

    # Extract model from first line
    model_match = re.search(r"model=(\S+)", lines[0])
    if model_match:
        model = model_match.group(1)

    # State machine for parsing
    i = 0
    current_tool_name = ""
    current_tool_args = ""

    while i < len(lines):
        line = lines[i]

        # Extract system prompt from [0] system: ...
        if re.match(r"\s+\[0\] system:", line):
            system_prompt = re.sub(r"^\s+\[0\] system:\s*", "", line)

        # Extract user message from [1] user: ...
        if re.match(r"\s+\[1\] user:", line):
            user_message = re.sub(r"^\s+\[1\] user:\s*", "", line)

        # Tool call name and args
        if "[RAW_RESPONSE_TOOL_CALL]" in line:
            # Look ahead for Tool name and Tool args
            j = i + 1
            while j < len(lines) and j < i + 5:
                name_match = re.match(r"Tool name:\s*'([^']+)'", lines[j])
                if name_match:
                    current_tool_name = name_match.group(1)
                args_match = re.match(r"Tool args:\s*'(.*)'\s*$", lines[j])
                if args_match:
                    current_tool_args = args_match.group(1)
                if current_tool_name and current_tool_args is not None:
                    break
                j += 1

        # Tool execution result
        if "[TOOL_EXEC]" in line:
            # Extract tool name from TOOL_EXEC line as fallback
            exec_name_match = re.search(r"\[TOOL_EXEC\]\s+(\S+)\s*\|", line)
            if exec_name_match and not current_tool_name:
                current_tool_name = exec_name_match.group(1)

            status_match = re.search(r"status=(\S+)", line)
            duration_match = re.search(r"duration=([\d.]+)ms", line)
            status = status_match.group(1) if status_match else "UNKNOWN"
            duration = float(duration_match.group(1)) if duration_match else 0.0

            # Look ahead for Args and Result
            args_parsed = ""
            result_preview = ""
            j = i + 1
            while j < len(lines) and j < i + 10:
                if lines[j].startswith("  Args:"):
                    args_parsed = lines[j][7:].strip()
                elif lines[j].startswith("  Result:"):
                    result_preview = lines[j][9:].strip()
                    # Continue reading result if it's multi-line JSON
                    k = j + 1
                    while k < len(lines) and k < j + 15:
                        if lines[k].startswith("  ") and not lines[k].startswith("  Args:") and not lines[k].startswith("  Result:"):
                            result_preview += "\n" + lines[k].strip()
                            k += 1
                        else:
                            break
                    break
                j += 1

            has_error = status == "FAIL" or "[TOOL ERROR]" in result_preview
            tool_calls.append(ToolCall(
                name=current_tool_name,
                arguments=args_parsed or current_tool_args,
                status=status,
                result_preview=result_preview[:500],  # cap for sanity
                duration_ms=duration,
                has_error=has_error,
            ))
            current_tool_name = ""
            current_tool_args = ""

        # Final text response
        if "[LLM_RESPONSE]" in line:
            empty_match = re.search(r"Empty:\s*(True|False)", line)
            if empty_match:
                final_response_empty = empty_match.group(1) == "True"

            # If not empty, the response content is in the assistant message
            # of the next LLM_CALL's context. We capture it from the context summary.
            # But sometimes it's already there as [N] assistant: <text>
            # Look backward through context summaries we've seen for the assistant text.

        # Capture assistant text from context summaries: [N] assistant: <text>
        if re.match(r"\s+\[\d+\] assistant:", line):
            asst_text = re.sub(r"^\s+\[\d+\] assistant:\s*", "", line)
            # Only capture if it's actual text (not "calls [...]" or "[empty]")
            if asst_text and not asst_text.startswith("calls [") and asst_text != "[empty]":
                final_response = asst_text
                final_response_empty = False

        # Fallback: extract user query from QUERY_EXPANSION entries
        # (when "No new messages" prevented logging the user message)
        if not user_message and "[QUERY_EXPANSION] original=" in line:
            qe_match = re.search(r"original='([^']+)'", line)
            if qe_match:
                user_message = qe_match.group(1)

        i += 1

    return Turn(
        log_file=log_file,
        timestamp=timestamp,
        model=model,
        system_prompt=system_prompt,
        user_message=user_message,
        tool_calls=tool_calls,
        final_response=final_response,
        final_response_empty=final_response_empty,
    )


# ── Domain mapping ───────────────────────────────────────────────────────────

def get_tool_categories(tools: list[ToolCall]) -> set[str]:
    """Get the set of categories for tools used in a turn."""
    categories = set()
    for tc in tools:
        if tc.name.startswith("mcp__"):
            categories.add("EXTERNAL")
        elif tc.name in CORPUS_TOOLS:
            categories.add("CORPUS")
        elif tc.name in PERSISTENCE_TOOLS:
            categories.add("PERSISTENCE")
        elif tc.name in INTROSPECTION_TOOLS:
            categories.add("INTROSPECTION")
        elif tc.name in EXTERNAL_TOOLS:
            categories.add("EXTERNAL")
        elif tc.name in BROWSER_TOOLS:
            categories.add("BROWSER")
        else:
            categories.add("OTHER")
    return categories


def has_error_recovery(tools: list[ToolCall]) -> bool:
    """Check if there's an error followed by a retry or different tool."""
    for i, tc in enumerate(tools):
        if tc.has_error:
            # There's a subsequent tool call after the error
            if i + 1 < len(tools):
                return True
    return False


def map_domain(tools: list[ToolCall]) -> str:
    """Map a tool call sequence to a domain ID."""
    if not tools:
        return "NO-TOOLS"

    categories = get_tool_categories(tools)
    tool_names = [tc.name for tc in tools]
    n_tools = len(tools)

    # Error recovery
    if has_error_recovery(tools):
        return "TOOL-RECOVER"

    # Multi-category chains
    if len(categories) >= 2:
        return "TOOL-CHAIN"

    # Persistence tools
    if categories == {"PERSISTENCE"}:
        return "MEMORY-PERSIST"

    # Single category
    if categories == {"CORPUS"}:
        return "CORPUS-CHAIN" if n_tools >= 2 else "CORPUS-QUERY"

    if categories == {"EXTERNAL"}:
        return "EXTERNAL-SEARCH"

    if categories == {"BROWSER"}:
        return "BROWSER-AUTOMATION"

    if categories == {"INTROSPECTION"}:
        return "MEMORY-INTROSPECT"

    return "TOOL-CHAIN"


# ── Difficulty estimation ────────────────────────────────────────────────────

def estimate_difficulty(tools: list[ToolCall], user_message: str) -> int:
    """Estimate difficulty 1-5 based on tool usage complexity."""
    n_tools = len(tools)
    categories = get_tool_categories(tools)
    has_errors = any(tc.has_error for tc in tools)
    msg_len = len(user_message)

    if n_tools >= 5 or (has_errors and n_tools >= 3):
        return 5
    if n_tools >= 3 and len(categories) >= 2:
        return 4
    if n_tools >= 2:
        return 3
    if n_tools == 1 and (msg_len > 200 or has_errors):
        return 2
    if n_tools == 1:
        return 1
    return 2


# ── Skill tagging ────────────────────────────────────────────────────────────

def get_meta_skills(domain: str, tools: list[ToolCall]) -> list[str]:
    """Assign meta skill tags based on behavior."""
    skills = ["META-REASON"]

    n_tools = len(tools)
    if n_tools >= 2:
        skills.append("META-TOOL-CHAIN")
    if domain == "TOOL-RECOVER":
        skills.append("META-TOOL-RECOVER")
    if domain == "MEMORY-PERSIST":
        skills.append("META-MEMORY-OPS")
    if any(tc.has_error for tc in tools):
        skills.append("META-ERROR-HANDLING")

    return skills


# ── Seed building ────────────────────────────────────────────────────────────

def build_reasoning_text(tools: list[ToolCall]) -> str:
    """Build the [Reasoning] block from the tool call chain."""
    steps = []
    for i, tc in enumerate(tools, 1):
        # Parse args for display
        try:
            args_obj = json.loads(tc.arguments)
            args_display = ", ".join(f'{k}="{v}"' if isinstance(v, str) else f"{k}={v}"
                                     for k, v in args_obj.items())
        except (json.JSONDecodeError, AttributeError):
            args_display = tc.arguments[:100] if tc.arguments else "{}"

        # Result summary
        if tc.has_error:
            result_summary = "ERROR"
        elif tc.result_preview:
            # First meaningful line
            first_line = tc.result_preview.split("\n")[0][:120]
            result_summary = first_line
        else:
            result_summary = "(no result)"

        steps.append(f"Step {i}: Call {tc.name}({args_display}) -> {result_summary}")

    return "\n".join(steps)


def turn_to_seed(turn: Turn, seed_index: int) -> dict:
    """Convert a Turn into a seed dict for the pipeline."""
    domain = map_domain(turn.tool_calls)
    difficulty = estimate_difficulty(turn.tool_calls, turn.user_message)
    meta_skills = get_meta_skills(domain, turn.tool_calls)
    tool_names = [tc.name for tc in turn.tool_calls]

    reasoning = build_reasoning_text(turn.tool_calls)
    answer = turn.final_response if turn.final_response and not turn.final_response_empty else "(tool call sequence completed)"

    # Build the date prefix for seed_id
    date_str = turn.timestamp[:10].replace("-", "") if turn.timestamp else "unknown"

    return {
        "messages": [
            {"role": "system", "content": turn.system_prompt},
            {"role": "user", "content": turn.user_message},
            {
                "role": "assistant",
                "content": f"[Reasoning]\n{reasoning}\n[/Reasoning]\n[Answer]\n{answer}\n[/Answer]",
            },
        ],
        "meta": {
            "domain": domain,
            "difficulty": difficulty,
            "seed_id": f"agemem_{date_str}_{seed_index:04d}",
            "meta_skills": meta_skills,
            "source_model": turn.model,
            "tools_used": tool_names,
            "tool_count": len(turn.tool_calls),
            "source_file": turn.log_file,
        },
        "status": "seed",
    }


# ── Filtering ────────────────────────────────────────────────────────────────

def should_include(turn: Turn, min_tools: int = 1) -> bool:
    """Decide whether to include a turn as a seed."""
    # Must have tool calls
    if len(turn.tool_calls) < min_tools:
        return False

    # User message too short (noise)
    if len(turn.user_message.strip()) < 10:
        return False

    # No system prompt (incomplete turn)
    if not turn.system_prompt:
        return False

    # All tools errored with no recovery
    if all(tc.has_error for tc in turn.tool_calls):
        return False

    # Unknown tools only (parser failure)
    if all(tc.name not in ALL_TOOLS and tc.name == "" for tc in turn.tool_calls):
        return False

    return True


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Parse agemem debug logs into seed JSONL for distilled-pipeline"
    )
    parser.add_argument(
        "--log-dir",
        type=str,
        default="logs",
        help="Directory containing debug.log files",
    )
    parser.add_argument(
        "--log-file",
        type=str,
        default=None,
        help="Process a single log file instead of a directory",
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=None,
        help="Output JSONL file path",
    )
    parser.add_argument(
        "--min-tools",
        type=int,
        default=1,
        help="Minimum number of tool calls to include a turn (default: 1)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and print stats without writing output",
    )
    args = parser.parse_args()

    # Collect log files
    if args.log_file:
        log_files = [Path(args.log_file)]
    else:
        log_dir = Path(args.log_dir)
        if not log_dir.exists():
            print(f"Error: log directory not found: {log_dir}")
            sys.exit(1)
        log_files = find_log_files(log_dir)

    if not log_files:
        print("No debug.log files found.")
        sys.exit(1)

    print(f"Found {len(log_files)} log files")

    # Parse all files
    all_turns: list[Turn] = []
    for lf in log_files:
        turns = parse_log_file(lf)
        print(f"  {lf.name}: {len(turns)} turns")
        all_turns.extend(turns)

    print(f"\nTotal turns parsed: {len(all_turns)}")

    # Filter
    seeds = []
    seed_index = 0
    filtered_no_tools = 0
    filtered_short_msg = 0
    filtered_no_system = 0
    filtered_all_errors = 0

    for turn in all_turns:
        if len(turn.tool_calls) < args.min_tools:
            filtered_no_tools += 1
            continue
        if len(turn.user_message.strip()) < 10:
            filtered_short_msg += 1
            continue
        if not turn.system_prompt:
            filtered_no_system += 1
            continue
        if all(tc.has_error for tc in turn.tool_calls):
            filtered_all_errors += 1
            continue

        seed = turn_to_seed(turn, seed_index)
        seeds.append(seed)
        seed_index += 1

    # Stats
    domain_counts = Counter(s["meta"]["domain"] for s in seeds)
    difficulty_counts = Counter(s["meta"]["difficulty"] for s in seeds)
    tool_counts = Counter(tc.name for s in seeds for tc in
                          [ToolCall(name=n, arguments="") for n in s["meta"]["tools_used"]])

    print(f"\n{'=' * 50}")
    print(f"Seeds produced: {len(seeds)}")
    print(f"Filtered (no tools): {filtered_no_tools}")
    print(f"Filtered (short msg): {filtered_short_msg}")
    print(f"Filtered (no system): {filtered_no_system}")
    print(f"Filtered (all errors): {filtered_all_errors}")
    print(f"\nDomain distribution:")
    for domain, count in domain_counts.most_common():
        pct = count / len(seeds) * 100 if seeds else 0
        print(f"  {domain}: {count} ({pct:.1f}%)")
    print(f"\nDifficulty distribution:")
    for d in sorted(difficulty_counts.keys()):
        count = difficulty_counts[d]
        pct = count / len(seeds) * 100 if seeds else 0
        print(f"  {d}: {count} ({pct:.1f}%)")
    print(f"\nTop tools:")
    for tool, count in tool_counts.most_common(15):
        print(f"  {tool}: {count}")

    if args.dry_run:
        print(f"\n[DRY RUN] No output written.")
        return

    # Write output
    output_path = args.output
    if not output_path:
        print("\nNo --output specified. Use --output <path> or --dry-run.")
        sys.exit(1)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        for seed in seeds:
            f.write(json.dumps(seed, ensure_ascii=False) + "\n")

    print(f"\nWrote {len(seeds)} seeds to {output_path}")


if __name__ == "__main__":
    main()
