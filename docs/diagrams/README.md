# Diagrams

Generated illustrations for the design records. Each one is a Python script that
emits a self-contained HTML file with an inline SVG, so the diagram scales with
the page and needs no JS or external assets.

| Script | Output | What it shows |
|---|---|---|
| `c4_containers.py` | `c4-containers.html` | C4 container diagram: the three entry points, the `OrchestratorFactory`, the Orchestrator as sole writer, the three control layers (rules, memory agent, learning scorer), the memory subsystem (STM, LTM, sqlite-vec, embeddings, context-aware and two-stage retrieval, introspection, query expansion, contracts), the tool executor, the durable per-user state, and the model, search, browser, mail, ingest and Telegram systems it calls. |

## What the C4 diagram covers

The drawing is a snapshot of the code at HEAD, not of an RFC. Every box maps to
a module, a data directory or an external service; every arrow is a call that
exists in the source. Known doc-drift is collected in the `NOT WIRED · DOC DRIFT`
box, never presented as a container.

| Area | Where it appears |
|---|---|
| Double overflow guard (`force_fit` at turn start, before every LLM call, post-turn) | Orchestrator bullets and the `TURN LIFECYCLE` footnote |
| STM: RETRIEVE / SUMMARY / FILTER / hard-drop, pin 0.75, evict 0.30 | `STMContext` |
| LTM: ADD / UPDATE / DELETE / SEARCH, cosine 0.92 / Jaccard 0.70 dedup, prune 500k | `LTMStore` |
| Semantic search: sqlite-vec `vec0`, Qwen3-Embedding-0.6B, 1024-dim | `Vector index`, `EmbeddingModule` |
| Context-aware retrieval (0.50 / 0.30 / 0.15 / 0.05, min 0.65) | `ContextAwareRetriever` |
| Two-stage retrieval (top_k × 3, 0.5 / 0.3 / 0.2 re-rank) | `Retrieval pipeline` |
| 5-tier introspection toolkit, 11 advertised tools | `Introspection toolkit` |
| Query expansion (opt-in, 3 variants, regex fallback) | `QueryExpander` |
| Deterministic layer R1–R4; R5 enum only | `SystemRules`, `NOT WIRED` |
| LLM memory decisions and summaries | `MemoryAgent` |
| 0–1 self-assessment and promotion signal | `LearningScorer` |
| Tool surface: 34 tools across 5 modules | `ToolExecutor` |
| Every mutation returns `MemoryOpResult` | `Contracts & thresholds`, footnotes |
| Per-user / per-tenant+org isolation and LRU 50 | `agent_memory/`, `corpus/`, entry-point boxes |
| External calls: chat models, uWOT, Playwright, IONOS, Telegram, Docling/GLiNER | right column |

### Excluded by request

The Prezzario 2026 data files and the prezzario tooling are intentionally not in
the diagram: `Prezzario-Articoli-2026*`, `memory/prezziari_search.py`,
`scripts/prezziario_*`, `scripts/analyze_prezziario.py` and the related
`document_embeddings.db` experiments. The footer also states this exclusion.

### Known doc drift

The `NOT WIRED · DOC DRIFT` box records what is deliberately not drawn as a
container: semantic corpus search is a keyword fallback, tracing is file-based
(despite the OpenTelemetry label in older docs), the docs still say "17 tools"
while the code advertises 34, and the `R5_relevance_decay` enum is never
evaluated. `TRIGGER_IDLE_SECONDS` is unused in the inference-only loop.

## Regenerate

```bash
python3 docs/diagrams/c4_containers.py
```

The script needs Python 3 with Pillow (`from PIL import ImageFont`) and the
DejaVu fonts under `/usr/share/fonts/truetype/dejavu` for its text-width
checks. It writes `c4-containers.html` next to itself and prints `WARN` lines
when a label, bullet, header tag or footnote does not fit its box, so a text
change that overflows is caught at generation time instead of by eye.

The HTML is generated: edit `c4_containers.py`, not `c4-containers.html`.

## Visual check

```bash
google-chrome --headless=new --disable-gpu --no-sandbox --hide-scrollbars \
  --window-size=1600,1560 --screenshot=/tmp/c4.png docs/diagrams/c4-containers.html
```

The SVG viewBox is fixed at 1600×1560; the canvas is documented in
`c4_containers.py` (node boxes with `x/y/w/h`, edges by node id plus anchor side
and waypoints, all paths routed orthogonally with rounded corners). Boundary
captions sit on opaque chips: arrows pass behind them rather than striking
through the text.
