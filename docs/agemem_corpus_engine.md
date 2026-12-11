# The Corpus Engine: A Multi-Document Reasoning Pattern for Tool-Using LLM Agents

**Version:** 1.0
**Status:** Conceptual architecture — domain-agnostic replication guide
**Reference implementation:** AgeMem (`tools/corpus.py`, `agents/orchestrator.py`, `agents/tool_executor.py`, `tools/query_expansion.py`)
**Main goal:** Reproduce the agemem agent corpus multi-document reasoning pattern in any domain.

---

## Abstract

This document extracts, formalizes, and generalizes the *exploration funnel* used by the
agemem agent to reason over a corpus of many documents with a bounded context window.
The pattern replaces monolithic retrieval (embed-everything, top-k chunks) with an
**agent-driven, progressively narrowing search**: the LLM itself moves through four
granularity levels — *inventory → metadata → content probe → surgical read* — where each
level answers one question ("what exists?", "which documents?", "where in the document?",
"what exactly does it say?") and returns a **bounded, structured result** that the agent
uses to decide the next step. The funnel is wrapped in a set of engineering invariants
(canonical document model, output caps, continuation breadcrumbs, loop guards, ephemeral
context injection) that make it robust, cheap, and terminating. We present the formal
model, the control loop, the invariants, a replication protocol, domain mappings, and an
evaluation methodology, so the pattern can be re-implemented in any domain without
reference to agemem's codebase.

---

## 1. Problem Statement

An agent that must answer questions over N documents (N large, documents large) faces
four coupled constraints:

| Constraint | Consequence |
|---|---|
| **Context window** is finite and small relative to corpus size | Cannot load all documents; must select |
| **Selection quality** determines answer quality | Wrong selection → hallucination or "not found" |
| **Cost/latency** scales with tokens moved per turn | Every tool result must earn its tokens |
| **Termination** is not guaranteed for autonomous loops | Agent can loop, thrash, or over-read |

Pure vector RAG addresses selection with embeddings but has known failure modes:
chunking artifacts, loss of document-level structure, no notion of *where* inside a
document evidence lives, no progressive refinement, and no grounding of the retrieval
decision in an explicit reasoning trace.

The corpus engine pattern takes the opposite stance: **retrieval is not a preprocessing
step, it is the agent's reasoning process.** The LLM navigates the corpus the way a
human researcher navigates a library: scan the shelves, read the spines, skim the index,
then read the page.

---

## 2. Core Idea: The Four-Level Exploration Funnel

Define a corpus **C** as a set of documents normalized to a canonical form
(Section 3). Define four operations, ordered by *decreasing breadth* and *increasing
precision and token cost per result*:

```
Level 0 — INVENTORY      list(D) for all D ∈ C
         "What exists?"
             │
Level 1 — METADATA       search_meta(keyword) → {D : keyword ∈ meta(D)}
         "Which documents are relevant?"          (cheap, high recall, low precision)
             │
Level 2 — CONTENT PROBE  grep(pattern) → {(D, location, snippet)}
         "Where in the document is the evidence?" (regex over body text)
             │
Level 3 — SURGICAL READ  read(D, offset, limit) → exact lines
         "What exactly does it say?"              (verbatim, grounded, expensive)
```

**Key properties:**

1. **Each level consumes the output of the previous level.** Inventory yields `doc_id`s;
   metadata search filters them; grep yields line locations inside survivors; read
   consumes `doc_id + line range`. The funnel is *compositional addressing*:
   `corpus → document → location → lines`.
2. **Every level has a hard output bound** (Section 5). The agent can never blow the
   context window with a single tool result, regardless of corpus size.
3. **Movement between levels is decided by the LLM, not by code.** The orchestrator
   imposes only safety rails (bounds, guards); the *strategy* — which keyword, which
   pattern, how many reads — is emergent reasoning. This is what makes the pattern
   domain-portable: strategy is learned behavior, rails are code.
4. **The funnel may be re-entered.** After reading, the agent may discover it needs a
   different keyword and drop back to Level 1. The pattern is a *loop*, not a pipeline.

### 2.1 Information-theoretic reading

Each level is a lossy compression of the corpus tuned to a decision:

| Level | Cardinality of result | Decision it supports |
|---|---|---|
| L0 | O(N) small records | Orientation; building a mental map |
| L1 | O(matches) doc records | Document selection |
| L2 | O(snippets), ≤5 per doc, ~4KB total | Passage localization |
| L3 | O(lines), ≤75 per call, ≤256KB | Evidence extraction / answer synthesis |

Total tokens touched per turn remain bounded by construction, not by luck.

---

## 3. Canonical Document Model (the substrate)

The funnel requires a **uniform document representation** with two strictly separated
channels:

```yaml
---
# METADATA CHANNEL (structured, small, searchable)
doc_id:  unique, stable identifier
title:   human-readable
type:    domain taxonomy (contract, research, log, ...)
date:    temporal anchor
tags:    [...]
entities: [NER-extracted names, orgs, codes, ...]   # optional enrichment
---
# CONTENT CHANNEL (unstructured, large, greppable)
<body text, plain text/markdown, line-addressable>
```

**Invariants:**

- **I1 — Dual-channel separation.** Metadata search never scans body text; body search
  (grep) *skips* the metadata block. This halves noise in both directions.
- **I2 — Line-addressability.** Body text must be addressable by line number, 1-indexed
  externally, so `read(doc, start, end)` is O(1) in corpus size.
- **I3 — Stable identity.** `doc_id` resolves through an indirection layer (exact file →
  frontmatter lookup) so physical layout can change without breaking agent reasoning.
- **I4 — Ingestion normalizes everything.** PDF, DOCX, HTML, DB dumps, logs — whatever
  the source, ingestion produces the canonical form (+ optional NER enrichment).
  Heterogeneity is absorbed at write time, never at query time.
- **I5 — Multi-tier corpora with priority fallback.** Namespaces (tenant → global,
  project → shared) are searched in order and deduplicated by `doc_id` at *every*
  level. Isolation plus reuse without duplication.

---

## 4. Tool Contracts (level by level)

Each level is a tool with a contract the LLM can rely on. Contracts are part of the
pattern; implementations are domain-specific.

### L0 — `list_documents()`
- Returns: JSON `{documents: [{doc_id, title, type, date, path}], count}`.
- Contract: complete inventory, deduplicated across tiers, sorted deterministically.

### L1 — `search_metadata(keyword)`
- Input: a single keyword.
- Returns: documents whose **raw frontmatter text** contains the keyword
  (case-insensitive), with `matched_in: "frontmatter"`.
- Contract: matches on the *rendered* metadata (safe for nested structures), never on
  body. Cheap enough to call multiple times with different facets (type, entity, tag).

### L2 — `grep_corpus(pattern, context_lines=3)`
- Input: regex pattern, context window size (≤5).
- Returns: grouped snippets — per document: `doc_id`, match count, ≤5 merged snippets
  with context, overflow note (`+k more matches`), globally capped (~4KB).
- **Contract details that matter (the pattern's "secret sauce"):**
  - **OR-semantics convention:** multiple concepts are pipe-separated
    (`"penalty|termination|guarantee"`). The tool description *teaches* this with
    GOOD/BAD examples.
  - **Auto-repair:** if the pattern contains spaces but no regex operators, spaces are
    rewritten to pipes — recover from LLM syntax mistakes instead of failing.
  - **Frontmatter skip:** matches only body text (I1).
  - **Snippet merging:** overlapping context windows are merged into one block — no
    redundant fragments.
  - **Graceful miss:** `"No matches found for pattern: X"` is a *useful* result the
    agent can learn from, not an error.

### L3 — `read_document(doc_id, offset, limit)` / `read_lines(doc_id, start, end)`
- Input: address (`doc_id` + 0-indexed offset/limit, or 1-indexed line range ≤75).
- Returns: verbatim lines, `cat -n`-numbered, plus a header:
  `📄 doc_id (lines a–b of total)` and, when more remains, a **continuation
  breadcrumb**: `Next: read_document(doc_id, offset=b, limit=L)`.
- **Multi-layer output protection:**
  - Layer 1: byte cap (default 256KB) — error with *actionable suggestion*
    (halve the limit) unless `truncate_on_byte_limit=true`.
  - Layer 2: token estimate cap (~25K tokens).
  - Layer 3: streaming reader for very large files (>10MB) — never load whole file.
- Contract: numbered lines make grep locations and read outputs *mutually
  addressable*; the breadcrumb makes pagination a decision the agent can take without
  arithmetic (it copies the suggested call).

---

## 5. Output Bounds (the budget table)

Bounded outputs are the load-bearing wall of the pattern. Reference values from the
agemem implementation:

| Bound | Value | Purpose |
|---|---|---|
| grep total output | ~4000 chars | L2 can never flood context |
| grep matches per file | 5 | Force narrowing, not dumping |
| grep context lines | 3 (max 5) | Snippet ≈ passage, not chapter |
| read_lines range | 75 lines | Surgical reads only |
| read_document page | 2000 lines (default=max) | Full-page reads paginated |
| read byte cap | 256KB | Layer-1 context explosion guard |
| read token cap | ~25K tokens (chars/4 estimate) | Layer-2 model-processing guard |
| streaming threshold | 10MB | Memory protection |
| tool-loop iterations | 30 per turn | Hard termination bound |
| corpus-fallback docs read | 3 docs × 3000 chars | Pre-seeding stays small |

**Design rule:** every bound should come with an *error message that teaches the
recovery action* ("use offset=X limit=Y"), so bound hits are feedback, not failure.

---

## 6. The Reasoning Loop (control flow)

### 6.1 Per-turn sequence

```
user query
   │
   ├─ 1. Context-window guard (evict low-relevance; pinned items survive)
   ├─ 2. Memory retrieval (semantic → overlap fallback) → seed STM
   ├─ 3. If memory has nothing → CORPUS FALLBACK (6.2)
   ├─ 4. Skill/hint injection ("full skill: read_document(id)")
   │
   ├─ 5. TOOL LOOP (≤30 iterations):
   │       LLM(messages, tool_defs)
   │         ├── final text ──────────────► answer, exit loop
   │         └── tool call ──► dup? → warn & continue
   │                          │ else execute
   │                          ▼
   │                    append (assistant tool_call, tool result)
   │                          └── loop: LLM sees result, chooses next move
   │
   ├─ 6. Post-response context guard (reply may have overflowed)
   └─ 7. Background post-turn: score the turn, consolidate memory
```

### 6.2 Corpus fallback (query expansion seed)

When memory is empty, the orchestrator pre-seeds context *without agent effort*:

1. **Expand** the query into k variants: LLM paraphrases (domain synonyms,
   nominalization, acronym expansion), or deterministic fallback transforms if the LLM
   call fails/times out (2s budget). First variant is always the original query.
2. **grep** every variant; union the result lines; deduplicate by exact string.
3. Extract hit `doc_id`s; read ≤3 documents (frontmatter stripped, truncated).
4. Inject as an **ephemeral** system message `[CORPUS CONTEXT] ...`.
   - Critical rule: this context is **turn-scoped, never persisted to memory** — the
     corpus remains the source of truth; memory stores conclusions, not copies.

This gives the agent a warm start while the funnel remains available for deep dives.

### 6.3 Termination and safety (the rails)

- **Iteration cap:** hard max (30) tool calls per turn; on breach, synthesize a final
  answer from what is already in context.
- **Duplicate-call guard:** exact `(tool, arguments)` match within a turn → inject a
  corrective message ("you already called this; try a different approach or answer").
- **Failure containment:** every tool wraps errors as text (`[TOOL ERROR] ...`) — the
  loop never crashes, the LLM adapts.
- **Double overflow guard:** context budget enforced *before* the turn and again
  *after* the assistant reply.

---

## 7. Why the Pattern Works (design rationale)

1. **Bounded rationality by construction.** The agent's exploration is a sequence of
   small, information-dense decisions instead of one giant retrieval. Context spent ≈
   context needed.
2. **Grounding.** Answers cite verbatim numbered lines. Grep locations are stable
   addresses; reads return exact text — hallucination surface shrinks.
3. **Strategy/rails separation.** Domain intelligence (which keyword? which pattern?)
   lives in the LLM and the *tool descriptions* (which teach conventions by example).
   Safety lives in code. Porting to a new domain rewrites descriptions and ingestion —
   not the loop.
4. **Self-explaining failures.** "No matches", byte-limit errors with suggestions,
   duplicate warnings — every rail returns *learnable* feedback, so the loop converges.
5. **Cheap first, expensive last.** Metadata scan is nearly free; verbatim reads are
   rare and small. Average-case cost is dominated by L0–L2.
6. **Amnesia-safe.** Corpus is never duplicated into memory; memory stores distilled
   conclusions with provenance. The two systems compose without syncing.

---

## 8. Replication Protocol

To reproduce the pattern in a new domain, implement in this order:

**Step 1 — Canonical model.** Define the two-channel document (metadata schema with a
stable `doc_id`; line-addressable body). Define ingestion for your sources
(normalization + optional enrichment, e.g. NER, parsing, OCR). *Verify:* any source
format round-trips into the canonical form; `doc_id` stable across re-ingestion.

**Step 2 — The four tools.** Implement `list`, `search_meta`, `grep`, `read(range)`
against the canonical model. Enforce the bounds of Section 5. Write tool descriptions
that teach the funnel conventions (OR-patterns with GOOD/BAD examples; offset/limit
usage). *Verify:* every tool output fits a fixed budget for adversarial inputs
(giant files, thousands of matches).

**Step 3 — Rails.** Iteration cap; duplicate-call detection with corrective injection;
`[TOOL ERROR]` text wrapping; continuation breadcrumbs in every partial read.
*Verify:* a pathological agent (always re-calls same tool) terminates with an answer.

**Step 4 — The loop.** Orchestrator that appends `(assistant tool_call, tool result)`
messages and re-invokes the LLM until text-only output or cap. *Verify:* trace shows
strictly narrowing addressing (`corpus → doc → lines`) in ≥90% of successful turns.

**Step 5 — Warm start (optional but recommended).** Query expansion (LLM variants +
deterministic fallback) → multi-grep → read ≤3 docs → ephemeral injection.
*Verify:* injected context disappears after the turn; memory unchanged.

**Step 6 — Memory wrap (optional).** Pre-turn retrieval into context; post-turn
scoring/consolidation; corpus never copied into memory. *Verify:* answers remain
correct with memory disabled (funnel alone must suffice).

---

## 9. Domain Mappings

The levels are invariant; only the *interpretation* of metadata and "line" changes:

| Domain | Metadata channel | Content probe (L2) | Surgical read (L3) | Notes |
|---|---|---|---|---|
| **Legal/tender corpus** (agemem's domain) | doc_type, CIG codes, parties, entities (GLiNER) | `"penalità\|risoluzione\|garanzia"` | article/clause lines | Reference case |
| **Codebase intelligence** | package, module, exports, deps | symbol/type grep | source lines | Skip imports in L2; `doc_id` = file path |
| **Log/telemetry analysis** | service, severity, time window | pattern over log lines | exact time range | Time-bucketed "lines"; L1 = index query |
| **Medical guidelines** | guideline, year, specialty, ICD codes | drug/symptom regex | recommendation lines | Provenance critical — keep citations verbatim |
| **Financial reports** | company, period, statement type | `"revenue\|turnover\|net income"` | table lines | Consider a table-aware L3 |
| **ERP / structured data** | table, schema, row facets | value/ID patterns | row windows | "Line" = record; L1 = schema catalog |
| **Email/communication archive** | from, to, date, subject, thread | body keyword/regex | message body | agemem exposes this natively |

General rule: **L1 searches the catalog; L2 searches the content; L3 returns the
content verbatim.** Whatever plays those three roles in your domain is the funnel.

---

## 10. Evaluation Methodology

A replication should be evaluated on five axes:

1. **Funnel correctness (recall@funnel):** over a labeled QA set, fraction of answers
   whose supporting evidence was actually read at L3 (grounded-answer rate).
2. **Efficiency:** tokens consumed per answered question; distribution of calls across
   L0–L3 (healthy: L2-heavy, L3 small and few).
3. **Termination:** zero non-terminating turns; duplicate-guard trigger rate; cap-hit
   rate near zero on benign inputs.
4. **Budget adherence:** max context occupancy per turn never exceeds the configured
   ceiling (test with adversarial documents: 100MB file, 10k-match grep).
5. **Degradation:** with the expansion LLM down, warm-start quality (regex fallback)
   still ≥ baseline no-expansion.

Suggested test fixtures: multi-document QA where evidence is a single line in one
document among ≥100 (needle tests); adversarial documents designed to trigger each
bound; near-duplicate corpora to exercise tier dedup.

---

## 11. Anti-Patterns (what breaks the pattern)

- **Unbounded tool output** ("read whole corpus") — one call can destroy the budget.
- **Chunk-embedding as the only access path** — loses addressing; the funnel needs
  location-stable reads. (Semantic search may *complement* L1–L2 as a ranking hint.)
- **Metadata mixed into grep scope** — noise in both channels (violates I1).
- **Persisting raw corpus excerpts into memory** — duplication and staleness; memory
  stores conclusions with provenance instead.
- **Silent failures** — errors must return text the LLM can act on.
- **Hard-coded search strategies in the orchestrator** — strategy belongs to the model
  (via descriptions); rails belong to code. Inverting this kills portability.
- **No auto-repair on query syntax** — LLM regex mistakes become dead ends instead of
  gentle corrections.

---

## 12. Reference Implementation Map (agemem)

| Concept (this doc) | agemem artifact |
|---|---|
| Canonical model, ingestion | `ingest/ingest.py`, `_parse_frontmatter` in `tools/corpus.py` |
| L0 `list_documents` | `tools/corpus.py::list_documents` |
| L1 `search_metadata` | `tools/corpus.py::search_metadata` |
| L2 `grep_corpus` (auto-repair, merge, caps) | `tools/corpus.py::grep_corpus` |
| L3 `read_document` / `read_lines` (caps, breadcrumbs, streaming) | `tools/corpus.py::read_document`, `read_lines`, `_read_document_streaming` |
| Bounds (256KB, 25K tok, 75 lines, 10MB) | `core/config.py` (`CORPUS_READ_*`, `MAX_READ_LINES`) |
| Tool dispatch + error wrapping | `agents/tool_executor.py::execute` |
| Reasoning loop, iteration cap, duplicate guard | `agents/orchestrator.py::chat` (`ToolCallTracker`, `max_tool_iterations=30`) |
| Corpus fallback + query expansion | `orchestrator._search_corpus_for_context`, `tools/query_expansion.py::QueryExpander` |
| Multi-tier corpora | `_get_corpus_search_paths` (tenant → global, dedup by `doc_id`) |
| Double overflow guard, memory wrap | `orchestrator.chat` (pre/post `force_fit`), `_run_post_turn` |

---

## 13. Summary

> **The corpus engine is a four-level, agent-driven, budget-bounded exploration funnel
> over a dual-channel canonical document store, wrapped in corrective rails, with a
> transient warm-start seed and an optional memory layer that stores conclusions —
> never copies.** Replicate the levels, honor the invariants, keep strategy in the
> model and safety in code, and the pattern ports to any corpus-shaped domain.
