#!/usr/bin/env python3
"""Generate docs/diagrams/c4-containers.html — agemem C4 container diagram.

The diagram is one fixed SVG with a viewBox, so it scales with the page. Nodes
are declared with (x, y, w, h); edges are declared by node id plus anchor side
and offset, with optional absolute waypoints. The router turns each edge into
an orthogonal polyline and rounds the corners, so no path is drawn by hand.

The drawing is a snapshot of the code, not of the docs: every box maps to a
module, a data directory or an external service that the code actually calls.
Known doc-drift items live in the "not wired" box, never as containers.

Excluded by request: the Prezzario 2026 data files and the prezzario search /
analysis scripts (memory/prezziari_search.py, scripts/prezziario_*).

Run: python3 docs/diagrams/c4_containers.py
"""

from __future__ import annotations

import html
import math
from pathlib import Path

from PIL import ImageFont

W, H = 1600, 1560
OUT = Path(__file__).resolve().with_name("c4-containers.html")

# ---------------------------------------------------------------- palette
PAPER = "#f4eddd"
PAPER_2 = "#fbf6ea"
PAPER_3 = "#ece3cd"
INK = "#22303f"
INK_SOFT = "#5a6672"
RULE = "#d3c7a8"
RULE_SOFT = "#e2d8bf"
RED = "#bd3f1d"
RED_SOFT = "#f3ddd2"
TEAL = "#0e7568"
TEAL_SOFT = "#ddeae4"
BLUE = "#2b5d92"
BLUE_SOFT = "#e0e8ef"
AMBER = "#a96f14"
AMBER_SOFT = "#f0e4c8"
WEB = "#6f4b8a"
WEB_SOFT = "#eae0ef"
MUTED_EDGE = "#8a7f6a"

# ---------------------------------------------------------------- fonts
FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")
FACES = {
    ("sans", False): FONT_DIR / "DejaVuSans.ttf",
    ("sans", True): FONT_DIR / "DejaVuSans-Bold.ttf",
    ("mono", False): FONT_DIR / "DejaVuSansMono.ttf",
    ("mono", True): FONT_DIR / "DejaVuSansMono-Bold.ttf",
}
_cache: dict[tuple[str, bool, int], ImageFont.FreeTypeFont] = {}

TAG = 7.6
TITLE = 13.6
TECH = 8.5
BULLET = 9.3
STEP = 11.9


def font(family: str, bold: bool, size: float) -> ImageFont.FreeTypeFont:
    key = (family, bold, int(round(size * 10)))
    if key not in _cache:
        _cache[key] = ImageFont.truetype(str(FACES[(family, bold)]), int(round(size)))
    return _cache[key]


def tw(text: str, size: float, *, mono: bool = False, bold: bool = False) -> float:
    return font("mono" if mono else "sans", bold, size).getlength(text)


def wrap(text: str, maxw: float, size: float, *, mono: bool = False, bold: bool = False) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        probe = f"{current} {word}".strip()
        if tw(probe, size, mono=mono, bold=bold) <= maxw or not current:
            current = probe
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def fit(lines: list[str], maxw: float, size: float, *, mono: bool = False, bold: bool = False) -> list[str]:
    out: list[str] = []
    for line in lines:
        out.extend(wrap(line, maxw, size, mono=mono, bold=bold))
    return out


def esc(text: str) -> str:
    return html.escape(text, quote=True)


def text(
    x: float,
    y: float,
    value: str,
    size: float,
    fill: str = INK,
    *,
    mono: bool = False,
    bold: bool = False,
    anchor: str = "start",
    tracking: float = 0.0,
) -> str:
    family = "DejaVu Sans Mono, monospace" if mono else "DejaVu Sans, system-ui, sans-serif"
    weight = "700" if bold else "400"
    spacing = f' letter-spacing="{tracking}"' if tracking else ""
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="{family}" font-size="{size:.1f}" '
        f'font-weight="{weight}" fill="{fill}" text-anchor="{anchor}"{spacing}>{esc(value)}</text>'
    )


def rect(x, y, w, h, fill, stroke, *, rx=2, sw=1.3, dash=None) -> str:
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{dash_attr}/>'
    )


# ---------------------------------------------------------------- layout checks
WARNINGS: list[str] = []


def require(cond: bool, message: str) -> None:
    if not cond:
        WARNINGS.append(message)


# ---------------------------------------------------------------- nodes
# kind: person | container | store | external | drift
NODES: dict[str, dict] = {
    # ── actors ────────────────────────────────────────────────────────────────
    "dev": {
        "kind": "person",
        "x": 215, "y": 130, "w": 270, "h": 100,
        "title": "Developer / Operator",
        "tech": "shell · uv · pytest",
        "lines": ["REPL · config.yaml · offline tests", "starts any of the three entry points"],
    },
    "client": {
        "kind": "person",
        "x": 525, "y": 130, "w": 270, "h": 100,
        "title": "API Consumer / Onyx",
        "tech": "HTTPS :8010 · SSE",
        "lines": ["X-Agemem-User-ID · Tenant-ID", "REST v1 + streaming chat"],
    },
    "tg_user": {
        "kind": "person",
        "x": 835, "y": 130, "w": 270, "h": 100,
        "title": "Telegram User",
        "tech": "Telegram app",
        "lines": ["messages · photos · documents", "streamed replies · /ingest"],
    },
    # ── entry points ──────────────────────────────────────────────────────────
    "cli": {
        "kind": "container",
        "x": 215, "y": 252, "w": 270, "h": 125,
        "title": "CLI REPL",
        "tech": "main.py · Rich · prompt_toolkit",
        "lines": [
            "build() → chat() turn loop",
            "/help /tools /memory /stats /forget",
            "token streaming · trace inspection",
        ],
        "tag": "ENTRYPOINT",
    },
    "api": {
        "kind": "container",
        "x": 525, "y": 252, "w": 270, "h": 125,
        "title": "FastAPI API",
        "tech": "api/app.py · uvicorn :8010",
        "lines": [
            "chat · stream · tenant/chat (v1)",
            "documents · retrieval · embed · quick",
            "serves /ui · per-user LRU 50",
        ],
        "tag": "ENTRYPOINT",
    },
    "bot": {
        "kind": "container",
        "x": 835, "y": 252, "w": 270, "h": 125,
        "title": "Telegram Bot",
        "tech": "python-telegram-bot · polling / webhook",
        "lines": [
            "REST + SSE client of the API",
            "photos → multimodal · files → /ingest",
            "allowed_user_ids allow-list",
        ],
        "tag": "ENTRYPOINT",
    },
    # ── control loop ──────────────────────────────────────────────────────────
    "factory": {
        "kind": "container",
        "x": 215, "y": 430, "w": 890, "h": 68,
        "title": "Orchestrator Factory",
        "tech": "core/factory.py · core/yaml_config.py · build() / from_yaml() / from_config()",
        "lines": [],
        "tag": "ASSEMBLY",
        "right_tag": "one Orchestrator per user or tenant/org",
    },
    "engine": {
        "kind": "container",
        "x": 215, "y": 510, "w": 210, "h": 165,
        "title": "MemoryTriggerEngine",
        "tech": "triggers/memory_trigger_engine.py",
        "lines": [
            "process_turn(turn, score, reply)",
            "evaluate R1–R4 → ordered ops",
            "FILTER · SUMMARY on STM",
            "ADD · UPDATE · DELETE on LTM",
            "report: rules · ops · stats",
        ],
        "tag": "CONTROL · LOOP",
    },
    "rules": {
        "kind": "container",
        "x": 440, "y": 510, "w": 210, "h": 165,
        "title": "SystemRules",
        "tech": "triggers/system_rules.py · pure",
        "lines": [
            "R1 util ≥ 75% → SUMMARY",
            "R2 util ≥ 90% → FILTER+SUMMARY",
            "R3 every 5 turns → agent review",
            "R4 score ≥ 0.8 → skip cadence",
            "R5 enum only · no decay check",
        ],
        "tag": "CONTROL · PURE",
    },
    "agent": {
        "kind": "container",
        "x": 665, "y": 510, "w": 210, "h": 165,
        "title": "MemoryAgent",
        "tech": "agents/memory_agent.py",
        "lines": [
            "review(messages, LTM sample)",
            "JSON: LTM ops · relevance",
            "summarise_context() = STM fn",
            "never raises → empty decision",
        ],
        "tag": "CONTROL · LLM",
    },
    "scorer": {
        "kind": "container",
        "x": 890, "y": 510, "w": 215, "h": 165,
        "title": "LearningScorer",
        "tech": "agents/learning_scorer.py",
        "lines": [
            "collect() → 0–1 score + quote",
            "cadence: every 3 turns",
            "score feeds ≥0.65 promotion",
            "fallback client = main LLM",
        ],
        "tag": "CONTROL · LLM",
    },
    "orchestrator": {
        "kind": "container",
        "x": 215, "y": 705, "w": 600, "h": 150,
        "title": "Orchestrator",
        "tech": "agents/orchestrator.py · the only writer",
        "lines": [
            "force_fit() before every LLM call",
            "turn start · each tool iteration · post-turn",
            "RETRIEVE · skill hints · 30-step tool loop",
            "LoopGuard dedup · explicit memory commands",
            "applies every MemoryOpResult",
        ],
        "tag": "CONTAINER",
        "right_tag": "sole writer of STM + LTM",
        "right_color": RED,
    },
    "tools": {
        "kind": "container",
        "x": 830, "y": 705, "w": 275, "h": 150,
        "title": "ToolExecutor",
        "tech": "agents/tool_executor.py",
        "lines": [
            "34 tools · 5 modules",
            "web · corpus · introspection",
            "persistence · browser · email",
            "force_memory_persistence → LTM",
        ],
        "tag": "TOOLS",
    },
    # ── memory subsystem ──────────────────────────────────────────────────────
    "stm": {
        "kind": "container",
        "x": 215, "y": 945, "w": 210, "h": 180,
        "title": "STMContext",
        "tech": "memory/stm_context.py · stm.json",
        "lines": [
            "RETRIEVE · SUMMARY · FILTER",
            "force_fit: filter → summary → drop",
            "pinned system prompt is immortal",
            "pin LTM if similarity ≥ 0.75",
            "evict if relevance ≤ 0.30",
            "min 4 msgs · cap 9,000 (yaml 6,000)",
        ],
        "tag": "MEMORY · STM",
    },
    "ltm": {
        "kind": "container",
        "x": 440, "y": 945, "w": 210, "h": 180,
        "title": "LTMStore",
        "tech": "memory/ltm_store.py · ltm_store.json",
        "lines": [
            "ADD · UPDATE · DELETE · SEARCH",
            "dedup: cosine 0.92 / Jaccard 0.70",
            "prune at 500k · entry max 5k chars",
            "two-stage retrieve · learning score",
            "query expansion (opt-in)",
            "RLock · write-through sqlite",
        ],
        "tag": "MEMORY · LTM",
    },
    "vector": {
        "kind": "container",
        "x": 665, "y": 945, "w": 210, "h": 90,
        "title": "Vector index",
        "tech": "memory/vector_index.py · sqlite-vec",
        "lines": ["vec0 ltm_vec_index · migrations", "cosine · exact · 1024 dims"],
        "tag": "MEMORY · INDEX",
    },
    "embedding": {
        "kind": "container",
        "x": 665, "y": 1045, "w": 210, "h": 90,
        "title": "EmbeddingModule",
        "tech": "memory/embedding.py · Qwen3",
        "lines": ["Qwen3-Embedding-0.6B", "1024-dim · normalized · cached"],
        "tag": "MEMORY · MODEL",
    },
    "introspection": {
        "kind": "container",
        "x": 890, "y": 945, "w": 215, "h": 180,
        "title": "Introspection toolkit",
        "tech": "memory/ltm_introspection*.py",
        "lines": [
            "T1 drift · confidence · readiness",
            "T2 paraphrase · trigger retrieval",
            "T3 validate · refine · compress",
            "T4 log decision · suggest strategy",
            "T5 assess / force / validate persist",
            "11 advertised tools · session state",
        ],
        "tag": "MEMORY · SELF-MGMT",
    },
    "ctx": {
        "kind": "container",
        "x": 215, "y": 1145, "w": 210, "h": 135,
        "title": "ContextAwareRetriever",
        "tech": "memory/context_retrieval.py",
        "lines": [
            "window 0.50 / 0.30 / 0.15 / 0.05",
            "min similarity 0.65 · top_k 5",
            "fallback → query-only search",
        ],
        "tag": "MEMORY · RETRIEVAL",
    },
    "retrieval": {
        "kind": "container",
        "x": 440, "y": 1145, "w": 210, "h": 135,
        "title": "Retrieval pipeline",
        "tech": "memory/retrieval.py",
        "lines": [
            "broad pass top_k × 3",
            "rerank 0.5 sim + 0.3 recency",
            "+ 0.2 learning_score",
            "recency exp(-age_days · 0.01)",
        ],
        "tag": "MEMORY · RETRIEVAL",
    },
    "queryexp": {
        "kind": "container",
        "x": 665, "y": 1145, "w": 210, "h": 135,
        "title": "QueryExpander",
        "tech": "tools/query_expansion.py",
        "lines": [
            "ENABLE_QUERY_EXPANSION = false",
            "3 variants · LLM + regex fallback",
            "acronym dict · NER hints",
        ],
        "tag": "MEMORY · OPT-IN",
    },
    "contracts": {
        "kind": "contract",
        "x": 890, "y": 1145, "w": 215, "h": 135,
        "title": "Contracts & thresholds",
        "tech": "core/types.py · core/config.py",
        "lines": [
            "MemoryEntry · ContextMessage",
            "LearningFeedback · MemoryOpResult",
            "MemoryOp · TriggerKind",
            "AgememConfig (single source)",
        ],
        "tag": "CONTRACTS",
    },
    # ── durable state ─────────────────────────────────────────────────────────
    "vol_mem": {
        "kind": "store",
        "x": 215, "y": 1355, "w": 210, "h": 90,
        "title": "agent_memory/",
        "tech": "per user / tenant / org",
        "lines": ["ltm_store.json · stm_context.json", "ltm_semantic.db (sqlite-vec)"],
    },
    "vol_corpus": {
        "kind": "store",
        "x": 440, "y": 1355, "w": 210, "h": 90,
        "title": "corpus/",
        "tech": "documents + skill frontmatter",
        "lines": ["PDF/DOCX → markdown · entities", "corpus/users · corpus/tenants"],
    },
    "vol_cfg": {
        "kind": "store",
        "x": 665, "y": 1355, "w": 210, "h": 90,
        "title": "config + registries",
        "tech": "yaml · prompts · tenants",
        "lines": ["config.yaml · .env", "prompts/*.md · tenant.yaml"],
        "tag": "HOST FILES",
    },
    "vol_logs": {
        "kind": "store",
        "x": 890, "y": 1355, "w": 215, "h": 90,
        "title": "logs/ + model cache",
        "tech": "core/tracing.py · HF cache",
        "lines": ["debug.log · seeds.jsonl", "~/.cache/agemem/models"],
    },
    # ── external systems ──────────────────────────────────────────────────────
    "providers": {
        "kind": "external",
        "x": 1155, "y": 130, "w": 415, "h": 190,
        "title": "Model providers",
        "tech": "OpenRouter · OpenAI-compatible · HTTPS",
        "lines": [
            "main model: chat + tool calls",
            "scorer + memory-agent models",
            "API key from .env / config.yaml",
            "scorer falls back to main LLM",
        ],
        "tag": "EXTERNAL / MODEL",
    },
    "browser": {
        "kind": "external",
        "x": 1155, "y": 340, "w": 415, "h": 110,
        "title": "Chromium (Playwright)",
        "tech": "playwright · CDP :9222",
        "lines": ["navigate · click · type · scroll", "read_page · screenshot · close"],
        "tag": "EXTERNAL / TOOL",
    },
    "telegram": {
        "kind": "external",
        "x": 1155, "y": 470, "w": 415, "h": 105,
        "title": "Telegram Bot API",
        "tech": "HTTPS · long polling / webhook",
        "lines": ["updates → bot · replies", "polling or webhook"],
        "tag": "EXTERNAL / CHAT",
    },
    "mail": {
        "kind": "external",
        "x": 1155, "y": 595, "w": 415, "h": 105,
        "title": "IONOS IMAP / SMTP",
        "tech": "imap:993 · smtp:587 · TLS",
        "lines": ["read · send · reply · folders", "UID fetch · sent mail"],
        "tag": "EXTERNAL / MAIL",
    },
    "web": {
        "kind": "external",
        "x": 1155, "y": 720, "w": 415, "h": 110,
        "title": "Open web",
        "tech": "fetch_url · HTTPS allow-list",
        "lines": ["only URLs seen in conversation", "private-IP + homograph checks", "HTML → sanitized text"],
        "tag": "EXTERNAL / WEB",
    },
    "uwot": {
        "kind": "external",
        "x": 1155, "y": 850, "w": 415, "h": 140,
        "title": "uWOT MCP server",
        "tech": "search.doma.chat/mcp · Streamable HTTP",
        "lines": ["mcp__uwot__search_web · scrape_url", "catalog: mcp_servers/catalog.yaml", "bearer: UWOT_MCP_TOKEN"],
        "tag": "EXTERNAL / MCP",
    },
    "models": {
        "kind": "external",
        "x": 1155, "y": 1010, "w": 415, "h": 140,
        "title": "Docling + GLiNER",
        "tech": "local model cache · ingest/",
        "lines": ["PDF · DOCX · images → markdown", "GLiNER entities → frontmatter", "post-processor filters entities"],
        "tag": "EXTERNAL / INGEST",
    },
    "deploy": {
        "kind": "external",
        "x": 1155, "y": 1170, "w": 415, "h": 140,
        "title": "Deployment & backup",
        "tech": "infra/ · systemd · nginx",
        "lines": ["agemem.service · 2 uvicorn", "nginx.site · backup.sh · upgrade.sh"],
        "tag": "OPS / EXTERNAL",
    },
    "drift": {
        "kind": "drift",
        "x": 1155, "y": 1330, "w": 415, "h": 115,
        "title": "Not wired / doc drift",
        "tech": "verified against HEAD, not docs",
        "lines": [
            "semantic corpus search = keyword",
            "tracing is file-based, not OTel",
            "docs: 17 tools · code: 34",
            "R5 enum + idle trigger unused",
        ],
    },
}

# ---------------------------------------------------------------- anchors
def anchor(node_id: str, side: str, t: float = 0.5) -> tuple[float, float]:
    n = NODES[node_id]
    x, y, w, h = n["x"], n["y"], n["w"], n["h"]
    if side == "left":
        return (x, y + h * t)
    if side == "right":
        return (x + w, y + h * t)
    if side == "top":
        return (x + w * t, y)
    if side == "bottom":
        return (x + w * t, y + h)
    raise ValueError(side)


STUB = {"left": (-14, 0), "right": (14, 0), "top": (0, -14), "bottom": (0, 14)}


def rounded_path(points: list[tuple[float, float]], radius: float = 8.0) -> str:
    d = [f"M {points[0][0]:.1f} {points[0][1]:.1f}"]
    for i in range(1, len(points) - 1):
        p0, p1, p2 = points[i - 1], points[i], points[i + 1]
        v1 = (p1[0] - p0[0], p1[1] - p0[1])
        v2 = (p2[0] - p1[0], p2[1] - p1[1])
        l1 = math.hypot(*v1)
        l2 = math.hypot(*v2)
        if l1 < 0.01 or l2 < 0.01:
            continue
        rr = min(radius, l1 / 2, l2 / 2)
        a = (p1[0] - v1[0] / l1 * rr, p1[1] - v1[1] / l1 * rr)
        b = (p1[0] + v2[0] / l2 * rr, p1[1] + v2[1] / l2 * rr)
        d.append(f"L {a[0]:.1f} {a[1]:.1f}")
        d.append(f"Q {p1[0]:.1f} {p1[1]:.1f} {b[0]:.1f} {b[1]:.1f}")
    d.append(f"L {points[-1][0]:.1f} {points[-1][1]:.1f}")
    return " ".join(d)


# ---------------------------------------------------------------- edges
# from/to: (node, side, offset 0..1). via: absolute waypoints, in order.
# label: (pos, anchor, lines) drawn on a paper chip; pos is near its baseline.
EDGES: list[dict] = [
    # actors → entry points
    {"from": ("dev", "bottom", 0.5), "to": ("cli", "top", 0.5), "label": ((350, 244), "middle", ["REPL"]), "color": INK},
    {"from": ("client", "bottom", 0.5), "to": ("api", "top", 0.5), "label": ((660, 244), "middle", ["HTTPS"]), "color": INK},
    {"from": ("tg_user", "bottom", 0.5), "to": ("bot", "top", 0.5), "label": ((970, 244), "middle", ["Telegram"]), "color": INK},
    {"from": ("bot", "left", 0.3), "to": ("api", "right", 0.3), "label": ((815, 283), "middle", ["SSE"]), "color": INK},
    # entry points → assembly
    {
        "from": ("cli", "bottom", 0.5), "to": ("factory", "top", 0.15),
        "via": [(350, 405), (350, 430)], "color": INK,
    },
    {
        "from": ("api", "bottom", 0.4), "to": ("factory", "top", 0.47),
        "via": [(633, 405), (633, 430)], "color": INK,
    },
    # factory → orchestrator (left lane)
    {
        "from": ("factory", "left", 0.05), "to": ("orchestrator", "left", 0.5),
        "via": [(190, 433), (190, 780)], "color": INK,
    },
    # orchestrator ↔ control layers
    {"from": ("orchestrator", "top", 0.18), "to": ("engine", "bottom", 0.5), "color": INK},
    {"from": ("orchestrator", "top", 0.92), "to": ("scorer", "bottom", 0.5), "via": [(767, 698), (997, 698)], "color": INK},
    {"from": ("engine", "right", 0.5), "to": ("rules", "left", 0.5), "color": INK},
    {"from": ("engine", "top", 0.5), "to": ("agent", "top", 0.5), "via": [(320, 502), (770, 502)], "color": INK},
    # control layers → stores (executed by the engine / applied by the orchestrator)
    {
        "from": ("orchestrator", "bottom", 0.18), "to": ("stm", "top", 0.5),
        "label": ((330, 872), "start", ["force_fit · retrieve"]), "color": RED,
    },
    {
        "from": ("orchestrator", "bottom", 0.55), "to": ("ltm", "top", 0.4),
        "via": [(545, 900), (524, 900)],
        "label": ((555, 872), "start", ["search · add"]), "color": RED,
    },
    {
        "from": ("orchestrator", "bottom", 0.95), "to": ("introspection", "top", 0.5),
        "via": [(785, 875), (997, 875)], "color": TEAL,
    },
    {
        "from": ("orchestrator", "left", 0.7), "to": ("ctx", "left", 0.5),
        "via": [(190, 810), (190, 1212)], "color": TEAL,
    },
    {
        "from": ("engine", "left", 0.5), "to": ("stm", "top", 0.15),
        "via": [(182, 592), (182, 925), (246, 925)],
        "label": ((196, 930), "start", ["STM ops"]), "color": RED,
    },
    {
        "from": ("engine", "left", 0.7), "to": ("ltm", "top", 0.15),
        "via": [(174, 625), (174, 932), (471, 932)],
        "label": ((340, 936), "start", ["LTM ops"]), "color": RED,
    },
    # tools
    {
        "from": ("orchestrator", "right", 0.5), "to": ("tools", "left", 0.5),
        "color": INK,
    },
    {
        "from": ("tools", "bottom", 0.15), "to": ("ltm", "top", 0.9),
        "via": [(871, 872), (629, 872)],
        "label": ((700, 868), "start", ["force_memory_persistence"]), "color": RED,
    },
    {
        "from": ("tools", "bottom", 0.35), "to": ("introspection", "top", 0.75),
        "via": [(926, 880), (1051, 880)],
        "color": TEAL,
    },
    # tools → external systems
    {"from": ("tools", "right", 0.15), "to": ("mail", "left", 0.5), "via": [(1115, 728), (1115, 647)], "color": WEB},
    {"from": ("tools", "right", 0.4), "to": ("web", "left", 0.5), "via": [(1130, 765), (1130, 775)], "color": WEB},
    {"from": ("tools", "right", 0.65), "to": ("uwot", "left", 0.5), "via": [(1122, 803), (1122, 920)], "color": WEB},
    {"from": ("tools", "right", 0.28), "to": ("browser", "left", 0.5), "via": [(1140, 747), (1140, 395)], "color": WEB},
    {"from": ("tools", "right", 0.85), "to": ("models", "left", 0.4), "via": [(1148, 833), (1148, 1066)], "color": WEB},
    # model calls
    {
        "from": ("agent", "right", 0.5), "to": ("providers", "left", 0.85),
        "via": [(1125, 592), (1125, 291)], "color": BLUE,
    },
    {
        "from": ("scorer", "right", 0.5), "to": ("providers", "left", 0.72),
        "via": [(1135, 592), (1135, 267)], "color": BLUE,
    },
    # bot ↔ telegram
    {"from": ("bot", "right", 0.5), "to": ("telegram", "left", 0.5), "via": [(1110, 315), (1110, 522)], "color": WEB},
    # memory internals
    {
        "from": ("stm", "bottom", 0.75), "to": ("ctx", "top", 0.25),
        "via": [(372, 1134), (267, 1134)],
        "color": TEAL,
    },
    {
        "from": ("ctx", "right", 0.5), "to": ("ltm", "left", 0.2),
        "via": [(432, 1212), (432, 981)],
        "color": TEAL,
    },
    {
        "from": ("ctx", "top", 0.3), "to": ("embedding", "left", 0.5),
        "via": [(278, 1135), (655, 1135), (655, 1090)], "color": TEAL,
    },
    {"from": ("ltm", "right", 0.4), "to": ("vector", "left", 0.5), "via": [(657, 1017), (657, 990)], "color": TEAL},
    {"from": ("ltm", "right", 0.7), "to": ("embedding", "left", 0.25), "via": [(657, 1071), (657, 1068)], "color": TEAL},
    {"from": ("vector", "bottom", 0.5), "to": ("embedding", "top", 0.5), "color": TEAL},
    {"from": ("ltm", "bottom", 0.5), "to": ("retrieval", "top", 0.5), "color": TEAL},
    {
        "from": ("ltm", "bottom", 0.85), "to": ("queryexp", "top", 0.5),
        "via": [(618, 1138), (770, 1138)], "color": TEAL,
    },
    {
        "from": ("retrieval", "right", 0.5), "to": ("vector", "left", 0.85),
        "via": [(660, 1212), (660, 1022)], "color": TEAL,
    },
    {
        "from": ("introspection", "left", 0.55), "to": ("ltm", "bottom", 0.95),
        "via": [(882, 1044), (882, 1141), (639, 1141), (639, 1125)], "color": TEAL,
    },
    # durable state (dashed)
    {
        "from": ("ltm", "left", 0.05), "to": ("vol_mem", "top", 0.5),
        "via": [(436, 954), (436, 1318), (320, 1318)],
        "stub": 0.0, "dash": "5 5", "both": True,
        "label": ((356, 1338), "middle", ["rw"]), "color": MUTED_EDGE,
    },
    {
        "from": ("tools", "bottom", 0.19), "to": ("vol_corpus", "top", 0.5),
        "via": [(882, 1318), (545, 1318)],
        "stub": 0.0, "dash": "5 5", "both": True,
        "label": ((545, 1338), "middle", ["corpus tools"]), "color": MUTED_EDGE,
    },
]


def edge_points(edge: dict) -> list[tuple[float, float]]:
    src = anchor(*edge["from"])
    dst = anchor(*edge["to"])
    scale = edge.get("stub", 0.0)
    ss = tuple(component * scale for component in STUB[edge["from"][1]])
    ds = tuple(component * scale for component in STUB[edge["to"][1]])
    pts = [src, (src[0] + ss[0], src[1] + ss[1])]
    pts.extend(edge.get("via", []))
    pts.append((dst[0] + ds[0], dst[1] + ds[1]))
    pts.append(dst)
    return pts


# ---------------------------------------------------------------- node painters
def paint_person(n: dict) -> list[str]:
    out = [
        rect(n["x"], n["y"], n["w"], n["h"], AMBER_SOFT, INK),
        f'<circle cx="{n["x"] + 20:.1f}" cy="{n["y"] + 22:.1f}" r="5.6" fill="none" stroke="{INK}" stroke-width="1.3"/>',
        (
            f'<path d="M {n["x"] + 11:.1f} {n["y"] + 38:.1f} '
            f'Q {n["x"] + 20:.1f} {n["y"] + 28:.1f} {n["x"] + 29:.1f} {n["y"] + 38:.1f}" '
            f'fill="none" stroke="{INK}" stroke-width="1.3"/>'
        ),
        text(n["x"] + 40, n["y"] + 19, "PERSON", TAG, INK_SOFT, mono=True, tracking=1.1),
        text(n["x"] + 12, n["y"] + 56, n["title"], 11.2, INK, bold=True),
        text(n["x"] + 12, n["y"] + 69, n["tech"], 8.3, INK_SOFT, mono=True),
    ]
    y = n["y"] + 82
    for line in fit(n["lines"], n["w"] - 24, 9.0):
        out.append(text(n["x"] + 12, y, line, 9.0, INK))
        y += 11.0
    require(y - 11.0 <= n["y"] + n["h"] - 6, f'person {n["title"]}: content overflows ({y:.1f})')
    return out


def paint_header(n: dict, tag: str, tag_color: str, fill: str, stroke: str) -> list[str]:
    hh = 22
    out = [
        rect(n["x"], n["y"], n["w"], n["h"], fill, stroke),
        rect(n["x"], n["y"], n["w"], hh, PAPER_3, stroke),
        text(n["x"] + 10, n["y"] + 14.5, tag, TAG, tag_color, mono=True, tracking=1.25),
    ]
    right_tag = n.get("right_tag", "")
    if right_tag:
        out.append(
            text(
                n["x"] + n["w"] - 10, n["y"] + 14.5, right_tag, TAG,
                n.get("right_color", INK_SOFT), mono=True, anchor="end", tracking=0.9,
            )
        )
        require(
            tw(tag, TAG, mono=True) + 20 + tw(right_tag, TAG, mono=True) + 10 <= n["w"],
            f'{n["title"]}: header tags collide',
        )
    return out


def paint_box(n: dict) -> list[str]:
    tag = n.get("tag", "CONTAINER")
    tag_color = n.get("tag_color", INK_SOFT)
    fill = n.get("fill", PAPER_2)
    stroke = n.get("stroke", INK)
    out = paint_header(n, tag, tag_color, fill, stroke)
    out.append(text(n["x"] + 10, n["y"] + 41, n["title"], TITLE, INK, bold=True))
    out.append(text(n["x"] + 10, n["y"] + 55, n["tech"], TECH, INK_SOFT, mono=True))
    require(tw(n["tech"], TECH, mono=True) <= n["w"] - 20, f'{n["title"]}: tech line overflows')
    require(tw(n["title"], TITLE, bold=True) <= n["w"] - 20, f'{n["title"]}: title overflows')
    y = n["y"] + 71
    for line in fit(n["lines"], n["w"] - 20, BULLET):
        out.append(text(n["x"] + 10, y, line, BULLET, INK))
        y += STEP
    require(y - STEP <= n["y"] + n["h"] - 6, f'{n["title"]}: content overflows ({y:.1f})')
    return out


def paint_store(n: dict) -> list[str]:
    n = {**n, "tag": n.get("tag", "VOLUME"), "tag_color": TEAL, "fill": TEAL_SOFT, "stroke": TEAL}
    out = paint_header(n, n["tag"], n["tag_color"], n["fill"], n["stroke"])
    out.append(text(n["x"] + 10, n["y"] + 40, n["title"], 11.4, INK, bold=True, mono=True))
    out.append(text(n["x"] + 10, n["y"] + 53, n["tech"], 8.1, INK_SOFT, mono=True))
    require(tw(n["tech"], 8.1, mono=True) <= n["w"] - 20, f'{n["title"]}: tech line overflows')
    y = n["y"] + 67
    for line in fit(n["lines"], n["w"] - 20, 8.8):
        out.append(text(n["x"] + 10, y, line, 8.8, INK))
        y += 10.6
    require(y - 10.6 <= n["y"] + n["h"] - 4, f'store {n["title"]}: content overflows ({y:.1f})')
    return out


def paint_external(n: dict) -> list[str]:
    n = {**n, "tag": n.get("tag", "EXTERNAL SYSTEM"), "tag_color": n.get("tag_color", BLUE),
         "fill": n.get("fill", BLUE_SOFT), "stroke": n.get("stroke", BLUE)}
    return paint_box(n)


def paint_contract(n: dict) -> list[str]:
    n = {**n, "tag": n.get("tag", "CONTRACTS"), "tag_color": AMBER,
         "fill": AMBER_SOFT, "stroke": AMBER}
    return paint_box(n)


def paint_drift(n: dict) -> list[str]:
    out = [
        rect(n["x"], n["y"], n["w"], n["h"], PAPER_2, RED, dash="4 4"),
        rect(n["x"], n["y"], n["w"], 22, PAPER_3, RED, dash="4 4"),
        text(n["x"] + 10, n["y"] + 14.5, "NOT WIRED · DOC DRIFT", TAG, RED, mono=True, tracking=1.1),
        text(n["x"] + 10, n["y"] + 41, n["title"], TITLE, INK, bold=True),
        text(n["x"] + 10, n["y"] + 55, n["tech"], TECH, INK_SOFT, mono=True),
    ]
    y = n["y"] + 71
    for line in fit(n["lines"], n["w"] - 20, 9.0):
        out.append(text(n["x"] + 10, y, line, 9.0, INK))
        y += 11.4
    require(y - 11.4 <= n["y"] + n["h"] - 6, f'drift box overflows ({y:.1f})')
    return out


# ---------------------------------------------------------------- boundaries
def boundary(x, y, w, h, label, note, color) -> list[str]:
    """A dashed boundary whose caption sits on an opaque chip: arrows pass
    behind the caption instead of striking through the letters."""
    tracking = 0.6
    label_w = tw(label, 9.0, mono=True) + len(label) * tracking + 12
    note_w = tw(note, 8.4, mono=True) + len(note) * tracking + 12 if note else 0
    out = [rect(x, y, w, h, "none", color, rx=3, sw=1.1, dash="7 6")]
    out.append(f'<rect x="{x + 7:.1f}" y="{y + 2:.1f}" width="{label_w:.1f}" height="17" fill="{PAPER}"/>')
    out.append(text(x + 13, y + 15, label, 9.0, INK_SOFT, mono=True, tracking=tracking))
    if note:
        out.append(
            f'<rect x="{x + w - 10 - note_w:.1f}" y="{y + 2:.1f}" width="{note_w:.1f}" height="17" fill="{PAPER}"/>'
        )
        out.append(text(x + w - 16, y + 15, note, 8.4, INK_SOFT, mono=True, anchor="end", tracking=tracking))
    require(label_w + note_w + 34 <= w, f"boundary labels collide: {label}")
    return out


# ---------------------------------------------------------------- compose svg
def build_svg() -> str:
    colors = {
        INK: "ink",
        RED: "red",
        TEAL: "teal",
        BLUE: "blue",
        WEB: "web",
        MUTED_EDGE: "muted",
    }
    defs = ["<defs>"]
    for color, name in colors.items():
        defs.append(
            f'<marker id="ar-{name}" viewBox="0 0 10 10" refX="9.5" refY="5" markerWidth="6" '
            f'markerHeight="6" orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 Z" fill="{color}"/></marker>'
        )
    defs.append(
        f'<pattern id="grid" width="28" height="28" patternUnits="userSpaceOnUse">'
        f'<path d="M28 0 H0 V28" fill="none" stroke="{RULE_SOFT}" stroke-width="0.7"/></pattern>'
    )
    defs.append("</defs>")

    body: list[str] = [
        f'<rect width="{W}" height="{H}" fill="{PAPER}"/>',
        f'<rect width="{W}" height="{H}" fill="url(#grid)"/>',
    ]

    # header
    body.append(text(40, 30, "AGEMEM · C4 MODEL", 8.8, INK_SOFT, mono=True, tracking=2.2))
    body.append(text(40, 64, "Container Diagram", 31, INK, bold=True))
    body.append(text(430, 42, "One Orchestrator, one writer: a double overflow guard, hybrid LTM retrieval, three control layers", 10.4, INK_SOFT))
    body.append(text(430, 56, "and a post-turn feedback loop — every mutation returns a MemoryOpResult and survives in a per-user store.", 10.4, INK_SOFT))
    body.append(text(1560, 30, "C4 · CONTAINERS", 8.8, INK_SOFT, mono=True, anchor="end", tracking=2.2))
    body.append(text(1560, 56, "scope: pyproject 0.1.0 · code at HEAD · prezzari excluded", 8.4, INK_SOFT, mono=True, anchor="end"))

    # legend
    legend = [
        ("turn flow", INK, None),
        ("memory write", RED, None),
        ("retrieval", TEAL, None),
        ("model call", BLUE, None),
        ("tool / web", WEB, None),
        ("volume / store", MUTED_EDGE, "4 4"),
    ]
    lx = 905.0
    for label, color, dash in legend:
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        body.append(f'<path d="M {lx:.1f} 78 H {lx + 18:.1f}" stroke="{color}" stroke-width="2"{dash_attr} fill="none"/>')
        body.append(f'<circle cx="{lx + 9:.1f}" cy="78" r="2.2" fill="{color}"/>')
        body.append(text(lx + 23, 81, label, 8.4, INK_SOFT, mono=True))
        lx += 23 + tw(label, 8.4, mono=True) + 14
    require(lx - 14 <= W - 40, f"legend overflows ({lx:.1f})")

    # edges go under the boundaries and the nodes; labels come last so no
    # chip is clipped and boundary captions hide any arrow crossing them.
    label_svg: list[tuple[dict, str]] = []
    for edge in EDGES:
        pts = edge_points(edge)
        color = edge["color"]
        name = colors[color]
        dash_attr = f' stroke-dasharray="{edge["dash"]}"' if edge.get("dash") else ""
        start_marker = f' marker-start="url(#ar-{name})"' if edge.get("both") else ""
        body.append(
            f'<path d="{rounded_path(pts)}" fill="none" stroke="{color}" stroke-width="1.5"{dash_attr}'
            f' stroke-linejoin="round" marker-end="url(#ar-{name})"{start_marker}/>'
        )
        label_svg.append((edge, color))

    # boundaries on top of the edges, under the nodes
    body.extend(boundary(200, 105, 915, 285, "INTERFACES — REPL · REST · TELEGRAM", "3 entry points · same Orchestrator", INK))
    body.extend(boundary(200, 405, 915, 480, "ORCHESTRATION — one writer · three control layers · tools", "the only code path that mutates memory", RED))
    body.extend(boundary(200, 900, 915, 390, "MEMORY SUBSYSTEM — STM + LTM + semantic search + introspection", "semantic → overlap fallback", TEAL))
    body.extend(boundary(200, 1315, 915, 130, "DURABLE STATE", "per user or tenant/org partition", MUTED_EDGE))

    # nodes
    painters = {
        "person": paint_person,
        "container": paint_box,
        "store": paint_store,
        "external": paint_external,
        "contract": paint_contract,
        "drift": paint_drift,
    }
    for node in NODES.values():
        body.extend(painters[node["kind"]](node))

    # edge labels on top of nodes
    for edge, color in label_svg:
        if "label" not in edge:
            continue
        (lx, ly), lanchor, lines = edge["label"]
        size = 8.6
        line_h = 10.2
        widths = [tw(line, size, mono=True) for line in lines]
        chip_w = max(widths) + 10
        chip_h = line_h * len(lines) + 4
        if lanchor == "middle":
            cx = lx - chip_w / 2
        elif lanchor == "end":
            cx = lx - chip_w
        else:
            cx = lx
        cy = ly - chip_h + 4
        body.append(
            f'<rect x="{cx:.1f}" y="{cy:.1f}" width="{chip_w:.1f}" height="{chip_h:.1f}" rx="2" '
            f'fill="{PAPER}" stroke="{color}" stroke-opacity="0.35" stroke-width="0.8"/>'
        )
        for i, line in enumerate(lines):
            body.append(text(cx + 5, cy + 9.6 + i * line_h, line, size, color, mono=True))

    # notes
    notes = [
        (1470, "TURN LIFECYCLE", [
            "1 force_fit at turn start · 2 explicit-memory check · 3 context-aware LTM search (top_k 5) · 4 skill hints · 5 tool loop (force_fit before every LLM call, LoopGuard dedup, max 30)",
            "6 force_fit after the assistant response · 7 background LearningScorer.collect() + MemoryTriggerEngine.process_turn() · 8 persist STM + trace",
        ]),
        (1502, "THREE LAYERS, ONE WRITER", [
            "R1–R4 are pure functions · R5 is an enum stub · MemoryAgent returns decisions · LearningScorer returns 0–1 · only the Orchestrator applies mutations",
            "Pressure: ≥75% SUMMARY · ≥90% FILTER + hard-drop · pin 0.75 · evict ≤0.30 · promote 0.65 · dedup 0.92 / 0.70 · review 5 · spike 0.8 · STM saves each turn, LTM JSON+vec each mutation",
            "Excluded by request: Prezzario-Articoli-2026* and the prezzario search/analysis scripts (memory/prezziari_search.py, scripts/prezziario_*).",
        ]),
    ]
    for y, label, lines in notes:
        body.append(text(40, y, label, 8.6, INK_SOFT, mono=True, tracking=1.4))
        for i, line in enumerate(lines):
            require(tw(line, 8.1, mono=True) <= W - 80, f"footer note overflows: {line[:40]}")
            body.append(text(40, y + 12 + i * 10.8, line, 8.1, INK_SOFT, mono=True))

    body.append(
        text(
            40, 1544,
            "Sources: agents/{orchestrator,memory_agent,learning_scorer,tool_executor,llm_client}.py · memory/{stm_context,ltm_store,vector_index,embedding,context_retrieval,retrieval,ltm_introspection*}.py ·",
            7.8, INK_SOFT, mono=True,
        )
    )
    body.append(
        text(
            40, 1554,
            "triggers/{system_rules,memory_trigger_engine}.py · core/{config,types,factory,yaml_config,tracing}.py · api/app.py + api/v1/* · tgbot/* · tools/* · ingest/* · skills/* · prompts/* · tenants/*",
            7.8, INK_SOFT, mono=True,
        )
    )
    body.append(text(1560, 1554, "docs/diagrams/c4_containers.py · generated SVG", 7.8, INK_SOFT, mono=True, anchor="end"))

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
        f'role="img" aria-labelledby="c4title c4desc">'
        f'<title id="c4title">agemem — C4 container diagram</title>'
        f'<desc id="c4desc">AgeMem memory-first stack: three entry points, the Orchestrator as sole writer, '
        f'the deterministic rules, LLM memory agent and learning scorer, STM and LTM stores with sqlite-vec '
        f'embeddings, context-aware and two-stage retrieval, the 5-tier introspection toolkit, tool executor, '
        f'durable per-user state, and the model, search, browser, mail, ingest and Telegram systems it calls.</desc>'
        + "\n".join(defs)
        + "\n".join(body)
        + "\n</svg>"
    )


HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>agemem — C4 container diagram</title>
<style>
  html, body {{ margin: 0; padding: 0; background: {paper}; }}
  svg {{ display: block; width: 100%; height: auto; }}
</style>
</head>
<body>
{svg}
</body>
</html>
"""


def main() -> None:
    svg = build_svg()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(HTML.format(paper=PAPER, svg=svg), encoding="utf-8")
    for warning in WARNINGS:
        print(f"WARN {warning}")
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
