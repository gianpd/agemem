# RFC: `web_search` backend selection — uWOT vs SearXNG (search-browser)

> **Superseded (2026-12-11):** the local search stack was removed. Web search now runs
> through the uwot MCP server declared in `mcp_servers/catalog.yaml`
> (`mcp__uwot__search_web`, `mcp__uwot__scrape_url`), not `tools/web_tools.py::web_search`
> or a local `uwot-search` service. The options below are kept for history.

**Status:** OPEN — awaiting guardian decision on Options A/B/C/D (§6).
**Raised by:** agemem agent (web-search migration investigation)
**Date:** 2026-07-16
**Scope:** `tools/web_tools.py::web_search`, `core/config.py` (UWOT_* constants), `agents/tool_executor.py::_execute_web_search`, and the choice of external search backend.

---

## TL;DR

agemem's `web_search` is wired to the **uWOT** search service (`http://localhost:8001`),
which is **currently down** — its container is missing and `:8001` is unreachable,
so every `web_search` call returns `[WEB SEARCH ERROR] Cannot connect to uWOT
Search Service`. A self-hosted **SearXNG** instance (`search-browser` stack,
`:8080`) is up and was proposed as a replacement, partly motivated by a "100%
open-rate coverage" claim.

Investigation corrects two premises and surfaces one hard tradeoff:

1. **"100% open-rate coverage" is a cost claim, not a result claim.** It means
   *free / self-hosted / unlimited* — not that 100% of queries return results.
   Live probing disproved the results reading (§4.1).
2. **SearXNG is architecturally *less* resilient to engine suspension than uWOT.**
   SearXNG is a single metasearch process that centrally suspends engines;
   uWOT runs N independent provider clients with an in-query fallback chain.
   This difference is **proven deterministically by a test** (§4.3).
3. **But uWOT is a heavier operational footprint** (FastAPI + Postgres + Redis
   + Docker) and is the thing that is *down right now*; SearXNG is one container.

This RFC does **not** recommend a backend. It presents the evidence neutrally and
asks the guardian to pick an option (§6), because the choice trades proven
algorithmic resilience against operational simplicity.

---

## Context — why this decision is live

`web_search` is agemem's primary external-information tool (the tool description
calls it "your primary source"). The orchestrator dispatches it through
`tool_executor.py::_execute_web_search` → `tools.web_tools.web_search()`, which
POSTs to `{UWOT_SEARCH_SERVICE_URL}/api/v1/search`. `UWOT_SEARCH_SERVICE_URL`
defaults to `http://localhost:8001` (`core/config.py:57`, `config.yaml:65`).

The `search-browser` skill ships a three-tool stack (SearXNG + Camofox +
CloakBrowser) installed at `$HOME/develops/browser-search/`. A SearXNG
container (`searxng-test`, `searxng/searxng:latest`) is running on `127.0.0.1:8080`
with `use_default_settings: true` and `limiter: false`. The proposed migration
would point `web_search` at SearXNG's `/search?format=json` endpoint instead of
uWOT.

---

## Evidence (reproduced live 2026-07-16)

### E1 — agemem's current backend (uWOT) is down

```
$ ss -tlnp | grep 8001          # nothing listening
$ curl -s -o /dev/null -w '%{http_code}' --max-time 4 http://localhost:8001/
000
$ docker ps --format '{{.Names}}' | grep uwot
uwot-adminer
uwot-postgres
uwot-redis
                                # NOTE: no 'uwot-search' container
```

Only the uWOT sidecars are up; the search service itself is absent. agemem's
`web_search` is therefore **non-functional in the current environment** — it
returns the connect-error path regardless of query.

### E2 — SearXNG is up and answers, but "100% coverage" does not hold

The **first** query against a freshly-started SearXNG returns results:

```
$ curl -s -G http://127.0.0.1:8080/search --data-urlencode 'q=python asyncio tutorial' \
    --data-urlencode 'format=json' -o /tmp/sx.json -w 'HTTP:%{http_code}\n'
HTTP:200
$ python3 -c "import json;d=json.load(open('/tmp/sx.json'));from collections import Counter;\
print('results:',len(d['results']),'engines:',dict(Counter(x['engine'] for x in d['results'])),\
'unresponsive:',[e[0] for e in d['unresponsive_engines']])"
results: 20  engines: {'brave': 20}  unresponsive: ['duckduckgo', 'google cse', 'startpage']
```

The **next four** queries (rapid-fire, same datacenter IP) return **HTTP 200 with
zero results** because all engines are now suspended:

```
q='rust async runtime'          → results: 0   unresponsive: ['brave','duckduckgo','google cse','startpage']
q='kubernetes ingress nginx'    → results: 0   unresponsive: ['brave','duckduckgo','google cse','startpage']
q='postgresql jsonb indexing'   → results: 0   unresponsive: ['brave','duckduckgo','google cse','startpage']
# +5s pause, retry same query   → results: 0   unresponsive: ['brave (Suspended: too many requests)', ...]
```

**The `limiter: false` setting is a red herring.** It disables SearXNG's
*incoming-request* rate limiter. The *per-engine* suspension (`suspend_after`)
is independent and ON by default — Google/DuckDuckGo/Brave get CAPTCHA'd from
the datacenter IP, SearXNG suspends them, and the suspension persists across a
cooldown window. There is no surviving fallback inside that query.

### E3 — SearXNG failure mode is silent (HTTP 200 + empty)

SearXNG returns `HTTP 200` with `results: []` when engines are suspended. The
current `web_search()` in `tools/web_tools.py` treats only `status_code != 200`
and connect/timeout exceptions as errors. A suspended cluster therefore reads to
the LLM as "no results found" — a misleading positive. This is the **R1
production risk** any migration must handle explicitly.

### E4 — uWOT's contract vs SearXNG's contract (field-level diff)

| Aspect | uWOT (current) | SearXNG |
|---|---|---|
| Method/URL | `POST :8001/api/v1/search` | `GET :8080/search` |
| Result list key | `results[]` | `results[]` (same) |
| Title | `title` | `title` |
| URL | `url` *or* `link` | `url` |
| Snippet | `snippet` *or* `description` | `content` *(must be mapped → `snippet`)* |
| Scraped body | `scraped_content` *or* `content` (top-3 scraped server-side) | **none** — snippets only |
| Failure signal | HTTP ≠ 200 / connect error | **HTTP 200 + `results:[]` + `unresponsive_engines`** |
| Auth | `UWOT_API_KEY` | none |

`format_web_search_results()` is already field-tolerant (`url`/`link`,
`snippet`/`description`), so the only field gap is SearXNG's `content` → `snippet`.
The real loss is **server-side scraping** (uWOT embeds `scraped_content` for the
top results; SearXNG does not scrape at all). agemem already has `fetch_url` with
context-validation, so the LLM can retrieve bodies on demand — but the inline
content disappears.

### E5 — uWOT is architecturally more resilient, and this is proven by a deterministic test

The robustness difference is structural, not incidental:

- **SearXNG** = ONE process querying N engines with a SHARED suspension state.
  When engines CAPTCHA, the whole metasearch is the single point of failure.
- **uWOT** = N INDEPENDENT provider clients (`PremiumWebSearch`: DuckDuckGo API
  → Bing HTML → Google fallback). Each has its own connection and health tracker.
  `search()` catches `WebSearchError` per engine and **falls through to the next**
  (`premium_search.py:866-883`). Success is reported iff any engine produced
  results. Per-engine failures heal on the next success (no cooldown gate).

This is pinned by **4 deterministic, fully-offline tests** in the uWOT repo:
`uwot-search/tests/test_engine_suspension_fallback.py`.

| Test | Proves |
|---|---|
| `test_fallback_recovers_when_primary_engines_suspended` | 2/3 engines raise `WebSearchError` → search still succeeds via the survivor; suspended engines not credited in `engines_used`. |
| `test_total_suspension_surfaces_as_clear_failure` | All engines suspended → `success=False`, empty results, non-empty `error_message` (the failure SearXNG makes silent, uWOT makes explicit). |
| `test_single_engine_suspension_is_isolated` | One engine suspended, next works → only survivor credited. No shared poisoning. |
| `test_failures_lower_health_but_engine_still_callable` | Failures decay health; one success resets immediately — no cooldown window (the contrast with SearXNG's `suspend_after`). |

Validation: 17+ consecutive clean runs; the assertions bite (mutating the
`WebSearchError` handler from `break` → `raise` flips 4-pass to 3-fail-1-pass);
no network or search libraries required.

---

## Root cause — the tradeoff is unavoidable, not a bug

The difference in §E5 is not something either side can "fix" cheaply:

- **SearXNG cannot gain uWOT's fallback** without ceasing to be a metasearch —
  its value *is* aggregating engines centrally. Its resilience ceiling is
  "rotate which engines are queried" (`engines=` param) or "wait out the
  cooldown," neither of which recovers inside a single request.
- **uWOT cannot lose its operational weight** without losing the independent
  clients that give it the fallback — and it is precisely that weight (a full
  FastAPI service + DB + cache + Docker) that makes it the component that is
  *down right now* (§E1).

So the decision is: **algorithmic resilience (uWOT, proven) vs operational
simplicity (SearXNG, lighter, currently the only thing actually running).**

---

## Impact on agemem

| Concern | uWOT (current) | SearXNG (proposed) |
|---|---|---|
| Currently serving traffic? | ❌ down (§E1) | ✅ up |
| Engine-suspension resilience | ✅ in-query fallback (§E5) | ❌ none; silent 0-result (§E2/E3) |
| Inline scraped content | ✅ `scraped_content` | ❌ snippets only (must use `fetch_url`) |
| Failure detectability | ✅ explicit `success=False` | ⚠️ HTTP 200 + empty — needs a guard |
| Auth / config surface | `UWOT_API_KEY`, `UWOT_SEARCH_SERVICE_URL` | none (localhost-only) |
| Ops footprint | FastAPI + Postgres + Redis + Docker | 1 container |

`fetch_url`, `write_file`, and the rest of the tool layer are **unaffected** by
this decision — only `web_search()`'s request path and the
empty-result/suspension handling change.

---

## Options (independent, ordered — guardian picks one)

### Option A — Repair uWOT and keep it as the backend *(status quo, but un-broken)*
Restart the missing `uwot-search` container; leave `web_search()` untouched.

- **Pro:** zero code change; keeps the proven §E5 resilience and inline scraping.
- **Con:** does not address *why* the service keeps going down; keeps the heaviest
  ops footprint of any option.
- **Acceptance criterion:** `curl :8001/` → 200; agemem `web_search` returns
  results for a live query.
- **Risk:** recurring downtime is the stated motivation for the migration.

### Option B — Migrate to SearXNG + mandatory empty-result guard *(surgical, single-file)*
Rewrite only the body of `web_search()` in `tools/web_tools.py`; keep its
signature, `format_web_search_results()`, and the `_execute_web_search` dispatch
unchanged. Add 3 env constants (`SEARXNG_ENABLED`, `SEARXNG_URL`,
`SEARXNG_TIMEOUT`) to `core/config.py`.

- **Mandatory guard (the R1 fix):** if `results == []`, read
  `unresponsive_engines` and return
  `[WEB SEARCH ERROR] all search engines suspended: <names>` — this trips
  `ToolResult.success=False` via the existing `__post_init__` prefix check, so
  the orchestrator sees a real failure instead of "no results."
- **Pro:** agemem search works again (SearXNG is the only thing up); lightest
  footprint; drops the `UWOT_API_KEY` surface.
- **Con:** **forfeits the §E5 in-query fallback** — under datacenter-IP
  suspension, agemem search returns the guard error until the cooldown clears.
  Loses inline `scraped_content`.
- **Acceptance criterion:** live query → formatted results (field-mapped); during
  a suspended state → `ToolResult.success == False` with an engine list.
- **Risk:** sustained CAPTCHA suspension is the steady state, not the exception,
  for datacenter IPs querying Google/DDG/Brave. Coverage may be bursty.

### Option C — SearXNG primary, uWOT fallback *(resilience, both must run)*
`web_search()` tries SearXNG first; on the §B guard error (or connect failure),
falls back to uWOT. Mirrors uWOT's own fallback philosophy but across backends.

- **Pro:** recovers the resilience property uWOT provides, using SearXNG when it
  is healthy.
- **Con:** **both services must be operational** for the fallback to help — which
  is exactly the state that does not hold today (§E1). Adds a second failure
  mode and latency on the fallback path.
- **Acceptance criterion:** SearXNG-suspended query → uWOT result; both-down →
  single clear error.
- **Risk:** doubles the ops surface; the fallback only fires when SearXNG is
  already degraded, so it optimizes for the failure case.

### Option D — SearXNG primary, accept degraded suspension resilience *(B + optional pinning)*
Same as Option B, plus pin SearXNG to engines least likely to CAPTCHA from a
datacenter IP (e.g. `engines=brave,wikipedia`) as a tunable, and let the LLM
retry/rephrase on the guard error.

- **Pro:** pragmatic; keeps footprint low; pushes resilience to the agent layer
  (retry/rephrase) rather than the search layer.
- **Con:** still has no in-query fallback; pinning reduces result diversity.
- **Acceptance criterion:** as B, plus a config knob `SEARXNG_ENGINES` that, when
  set, is passed through to SearXNG.

---

## Questions for the guardian

1. **Is the uWOT downtime (§E1) transient or chronic?** If chronic, Option A is
   not durable regardless of its algorithmic merits — pick B/C/D. If transient,
   Option A is the zero-code-choice.
2. **Is the §E5 in-query fallback a hard requirement for agemem's agents,** or is
   "retry/rephrase on a clear failure" acceptable? If hard → A or C. If
   acceptable → B or D.
3. **Is the loss of inline `scraped_content` (§E4) acceptable?** agemem has
   `fetch_url` for on-demand bodies, but the LLM loses the "search returns
   top-3 bodies for free" affordance. If unacceptable → A or C.
4. **Who owns the SearXNG `suspend_after` / engine configuration?** If agemem
   controls the container, Option D's engine-pinning is cheap. If the container
   is shared/external, pinning may not be available.
5. **Is the silent-empty-result failure (§E3) acceptable as a *known* limitation
   behind a guard,** or must the search layer always return a best-effort result?
   This separates B/D (accept-and-guard) from A/C (recover).

---

## Reproducer (self-contained)

```bash
# E1 — agemem's current backend is down
curl -s -o /dev/null -w 'uWOT :8001 -> HTTP %{http_code}\n' --max-time 4 http://localhost:8001/
docker ps --format '{{.Names}}' | grep uwot   # expect: no 'uwot-search'

# E2 — SearXNG is up but suspends engines after the first burst
curl -s -G http://127.0.0.1:8080/search --data-urlencode 'q=python asyncio tutorial' \
  --data-urlencode 'format=json' -o /tmp/sx1.json -w 'first  -> HTTP %{http_code}\n'
python3 -c "import json;d=json.load(open('/tmp/sx1.json'));print('  results:',len(d['results']),'| suspended:',[e[0] for e in d['unresponsive_engines']])"
# now hammer it:
for q in "rust async" "kubernetes ingress" "postgres jsonb"; do
  curl -s -G http://127.0.0.1:8080/search --data-urlencode "q=$q" --data-urlencode 'format=json' \
    -o /tmp/sx2.json -w "  $q -> HTTP %{http_code}\n"
  python3 -c "import json;d=json.load(open('/tmp/sx2.json'));print('     results:',len(d['results']),'suspended:',[e[0] for e in d['unresponsive_engines']])"
done

# E5 — uWOT's fallback is proven deterministically (offline, no network)
cd $HOME/develops/uwot-search
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest tests/test_engine_suspension_fallback.py -v -p no:warnings
```

---

## What agemem will do regardless

Regardless of the backend choice, **§E3 must be handled** if SearXNG is in the
path: `web_search()` must treat `HTTP 200 + results:[]` as a failure when
`unresponsive_engines` is non-empty, and return a `[WEB SEARCH ERROR]`-prefixed
string so `ToolResult.success` flips false (the existing prefix check in
`tool_executor.py`'s `ToolResult.__post_init__` already covers this). Without
that guard, any of Options B/C/D silently misreport suspended searches as
"no results."

The field-mapping change (SearXNG `content` → `snippet`) is needed only for
B/C/D and is a one-line change inside `web_search()`; `format_web_search_results()`
already accepts the `snippet` key.
