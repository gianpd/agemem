# RFC: `corpus_search` retrieval quality (doc_id, scoring, query semantics)

**Status:** RESOLVED (Fixes A, B, C landed & verified live 2026-07-05). Fix D deferred as a tracked epic. See §7 Resolution.
**Raised by:** downstream tenant (`@tenant-user` profile, downstream consumer)
**Date:** 2026-07-05
**Scope:** `api/v1/tenant_chat.py::tenant_corpus_search` + `tools/corpus.py::grep_corpus`

---

## Resolution (2026-07-05)

Guardian answers + live verification against the original E1–E4 reproducers:

| Fix | Question | Outcome | Live evidence |
|---|---|---|---|
| **A** | `doc_id="hit-{i}"` a bug? | **Yes — fixed.** Endpoint now routes through `search_corpus_structured`; real `doc_id` + real body snippet returned. | E1: `doc_id` = real stored id; snippet = body text (was `📄[…] (N matches)`) |
| **B** | AUTO-FIX load-bearing? | **Partially** — load-bearing in `grep_corpus` for the orchestrator's query-expansion paraphrase variants, so **untouched there**. AND semantics applied to the endpoint path (`_keyword_search_structured`) only. | E2: gibberish query → **0 hits** (was 3 / 21 matches) |
| **C** | `score=0.0` intentional? | **No — unfinished.** `_keyword_search_structured` upgraded to frequency-based scoring (query-term density). | E4: non-zero scores, ranked; query-densest doc ranks first |
| **D** | Semantic search on roadmap? | **Deferred epic.** `semantic`/`hybrid` branches still keyword fallback; `sentence_transformers` vendored but unwired. | E3 unchanged (Italian query still misses English-titled doc) — **expected** |

**Files changed (agemem repo):**
- `api/v1/tenant_chat.py:50-54` — added `search_corpus_structured` import (Fix A)
- `api/v1/tenant_chat.py:437-461` — endpoint uses `search_corpus_structured`, real `doc_id`/`score` (Fix A, C)
- `tools/corpus.py:961-1018` — `_keyword_search_structured`: AND semantics + frequency scoring (Fix B, C)

**Untouched (deliberate):** `grep_corpus` AUTO-FIX (still needed by orchestrator query expansion), `read_document`, `read_lines`, `list_documents`.

### Downstream impact (the downstream tenant)

No downstream tenant code change required — the client was already correct against the documented contract (real `doc_id`, ranked `score`). The deferred client-side post-filter mentioned in the RFC is **not needed**; A+B+C are sufficient for v1. Fix D remains a real recall gap for the cross-lingual @tenant-user case (Italian persona query vs English-language hydrology sources) — tracked separately when semantic search is unblocked.

---

## TL;DR

The tenant corpus **ingest path works correctly** — documents upload, are stored,
and list cleanly via `GET /corpus/documents`. But the **search path has three
concrete defects and one known gap** that together make `corpus_search` return
results that do not discriminate, do not rank, and do not identify their source
document. A downstream agent (the downstream tenant's drafter) that grounds on this
endpoint receives filename-ordered grep lines with fake `doc_id`s instead of
ranked, traceable hits.

This RFC asks the guardian four yes/no questions (§6) and proposes four
independent, repo-local fixes (§5) ordered from surgical to substantial.

---

## Context — why a downstream tenant cares

the downstream tenant (`research/downstream-tenant`) is an autonomous X profile whose Stage-B
**drafter** asks the agemem tenant to draft threads, grounded via
`corpus_search` + `search_ltm`. The architecture assumes `corpus_search` returns
*ranked, source-identified* hits the agent can reason over. During a real ingest
of 8 water-engineering reports (Italian + English), every one of the defects
below was hit within minutes. The ingest itself is fine; retrieval is not.

---

## Evidence (reproduced against agemem `0.1.0`, port 8010)

Tenant headers: `X-Agemem-Tenant-ID: downstream-tenant`, `X-Agemem-Org-ID: tenant-user`.
8 documents confirmed stored via `GET /corpus/documents`.

### E1 — every `doc_id` is the literal string `hit-{i}`

```
POST /api/v1/tenant/chat/corpus/search  {"query":"dissesto idrogeologico","max_results":3}
→ results[0].doc_id = "hit-0"
  results[0].score  = 0.0
  results[0].snippet = "📄[20260627t150529_3a15__rischio_idrogeologico__report_2f3c6e] (14 matc…"
```

The real document id (`..._2f3c6e`) is embedded **inside the snippet text**, not
in the `doc_id` field. Any client that wants to cite, trace, or fetch a hit's
source must regex-parse the snippet.

### E2 — a gibberish query matches everything

```
POST .../corpus/search  {"query":"ZZZQX gibberish no doc should match"}
→ 3 hits, top snippet: "📄[...crisi_climatica...] (21 matches)"
```

A query that should return zero hits returns the corpus with "21 matches".

### E3 — an exact-topic Italian query misses a stored doc

```
POST .../corpus/search  {"query":"umidità risalita scantinati"}
→ 0 hits
```

…even though the document `..._umidita_risalita_scantinati_..._e224a8` is stored
and its body is the English-titled "Rising Damp in Basements…". Cross-lingual /
synonym matching does not occur.

### E4 — ranking is absent

Every hit returns `score = 0.0`. Results are ordered by `sorted(glob("*.md"))`
then by line order inside each file — i.e. alphabetical filename order, not
relevance.

---

## Root causes (all in this repo)

### RC1 — `doc_id` is hardcoded, the real one is thrown away
`api/v1/tenant_chat.py:451-456` builds results from the *string output* of
`grep_corpus` by splitting on newlines and indexing:

```python
search_results = [
    CorpusSearchResult(
        doc_id=f"hit-{i}",     # ← not the real doc id
        snippet=snippet,
        score=0.0,             # ← no scoring (RC3)
    )
    for i, snippet in enumerate(snippets)
]
```

The structured helper **already exists and is unused here**:
`tools/corpus.py::search_corpus_structured` returns `[{doc_id, title, snippet,
score, source_type}]` per hit. The endpoint ignores it and re-parses a flat
string.

### RC2 — the "AUTO-FIX" turns natural-language queries into OR regexes
`tools/corpus.py` `grep_corpus`, lines 330-333:

```python
if not any(c in pattern for c in "|.*+?()[]{}") and " " in pattern:
    pattern = "|".join(pattern.split())
```

So `"ZZZQX gibberish no doc should match"` compiles to
`ZZZQX|gibberish|no|doc|should|match`. Common words (`no`, `doc`, `should`,
`match`) match almost every file → E2. This transform is hostile to the
natural-language queries an LLM agent issues during grounding.

### RC3 — no scoring
`grep_corpus` counts matches per file for its header line but never exposes a
per-hit relevance score; the endpoint pins `0.0` → E4.

### RC4 — semantic/hybrid search is a documented placeholder
`tools/corpus.py::search_corpus_structured` accepts `search_type="semantic"`
and `"hybrid"`, but both branches fall back to `_keyword_search_structured`
(commented "placeholder for future implementation"). agemem already vendors
`sentence_transformers` (present in `.venv`), so the dependency cost is zero, but
the wiring is absent → E3.

---

## Impact on the downstream tenant (the dependent system)

| Stage | Depends on | Current status |
|---|---|---|
| Corpus ingest (Stage A) | `corpus_upload`, `GET /corpus/documents` | ✅ works (8/8 docs stored) |
| Drafter grounding (Stage B) | `corpus_search` returning ranked, traceable hits | ⚠️ degrades: agent gets filename-ordered grep lines, fake doc_ids, OR-overmatched noise |

Keyword grep *does* surface relevant lines for exact term matches, so grounding
is not broken — it is just low-precision and untraceable. The Italian-persona /
English-source cross-lingual case (E3) is a real recall gap for the
`@tenant-user` use case.

---

## Proposed fixes (independent, repo-local, ordered by effort)

### Fix A — route the endpoint through `search_corpus_structured` *(surgical)*
Replace the `grep_corpus` + string-split block in `tenant_corpus_search` with:

```python
hits = search_corpus_structured(
    query=req.query,
    corpus_path=corpus_dir,
    max_results=req.max_results,
    search_type="keyword",
)
return CorpusSearchResponse(
    results=[CorpusSearchResult(
        doc_id=h["doc_id"], snippet=h["snippet"], score=h.get("score", 0.0),
    ) for h in hits],
    total=len(hits), query=req.query,
)
```

- **Fixes:** RC1 (real `doc_id`), RC3 (score, if `_keyword_search_structured`
  populates it — verify), and the snippet-noise part of E1/E4.
- **Effort:** ~15 lines, one endpoint.
- **Acceptance criterion:** E1 query returns `doc_id` equal to a real stored doc
  id; a gibberish single-token query returns 0 hits.
- **Risk:** behavioral change for any caller that parses `hit-N` (none known in
  this repo's own tests — grep `hit-` to confirm).

### Fix B — kill or invert the space→OR AUTO-FIX *(needs guardian call)*
The transform in RC2 assumes tag-list queries. For LLM grounding queries it
causes massive overmatch. Three options, guardian's choice:

1. **Remove it** — require callers to pass explicit regex; default to literal
   substring match. Simplest, most predictable.
2. **AND the terms** — require every whitespace token to appear in the document
   (any order). Highest precision for multi-word queries.
3. **Keep OR but strip a stopword list** before splitting — lowest behavioral
   change, still overmatches on rare-but-shared terms.

- **Fixes:** E2 fully (options 1/2), partially (option 3).
- **Acceptance criterion:** `"ZZZQX gibberish no doc should match"` → 0 hits.

### Fix C — populate a real score in `_keyword_search_structured`
Even pure-keyword search can score by matched-term coverage / frequency /
document length. The field is already in the schema; just compute it.

- **Fixes:** E4.
- **Acceptance criterion:** results sorted by score desc; the document whose
  title/body contains the most query terms ranks first.

### Fix D — implement real semantic search *(substantial, deferred)*
Wire `sentence_transformers` (already vendored) into the `semantic`/`hybrid`
branches of `search_corpus_structured`. Index doc embeddings at ingest time;
cosine-rank at query time.

- **Fixes:** E3 (cross-lingual / synonym recall).
- **Effort:** days, not hours. New storage for embeddings; ingest-time hook;
  re-index path for existing docs.
- **Recommendation:** do A+B+C now; treat D as a tracked epic with its own RFC.

---

## Questions for the guardian

1. **Is `doc_id = "hit-{i}"` intentional or a bug?** If a bug, can Fix A land
   now (it is local to one endpoint and uses an existing helper)?
2. **Is the space→OR AUTO-FIX (RC2) load-bearing anywhere?** grep shows it only
   in `grep_corpus`. If nothing depends on OR semantics, can we switch to
   AND-the-terms (Fix B option 2)?
3. **Is the hardcoded `score = 0.0` (RC3) intentional** pending a scoring
   design, or just unfinished? If unfinished, is a TF/coverage score (Fix C)
   acceptable as the v1?
4. **Is semantic search (RC4/D) on the roadmap** with a target, or
   indefinitely deferred? the downstream tenant's cross-lingual case (E3) needs it for
   full recall, but keyword + AND (A+B+C) is acceptable as a v1 if D is tracked.

---

## Reproducer (self-contained)

```bash
# 1. confirm docs are stored
curl -s http://localhost:8010/api/v1/tenant/chat/corpus/documents \
  -H "X-Agemem-Tenant-ID: downstream-tenant" -H "X-Agemem-Org-ID: tenant-user" | jq '.count'

# 2. E1 — doc_id should be a real id, not "hit-0"
curl -s http://localhost:8010/api/v1/tenant/chat/corpus/search \
  -H "X-Agemem-Tenant-ID: downstream-tenant" -H "X-Agemem-Org-ID: tenant-user" \
  -H "Content-Type: application/json" \
  -d '{"query":"dissesto idrogeologico","max_results":1}' | jq '.results[0]'

# 3. E2 — gibberish should return 0 hits
curl -s http://localhost:8010/api/v1/tenant/chat/corpus/search \
  -H "X-Agemem-Tenant-ID: downstream-tenant" -H "X-Agemem-Org-ID: tenant-user" \
  -H "Content-Type: application/json" \
  -d '{"query":"ZZZQX gibberish no doc should match","max_results":3}' | jq '.total'
```

---

## What the downstream tenant will do regardless

the downstream tenant's ingest + drafting code is correct against the *documented* contract
(real `doc_id`, ranked `score`). It does not work around these defects today.
If A+B+C are accepted, no the downstream tenant change is needed. If they are declined,
the downstream tenant will add a thin client-side post-filter (parse `doc_id` from snippet,
drop zero-information hits) — but that belongs in the client only as a last
resort, hence this RFC first.
