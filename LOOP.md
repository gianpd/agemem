▸ SELF-CHECKING LOOP

You will work in a loop until the task meets the bar. Do not ask questions.
Do not stop early. Each turn is one full pass of PLAN → DO → VERIFY → DECIDE.

TASK:
Optimize the agemem API server's RAM consumption in this repo, driven by a
measurement-first procedure: profile what consumes high RAM, evaluate (with
measured evidence) splitting the /embed stack into a separate service and/or
removing redundancy/incongruence, implement the change(s), and prove
functional equivalence with lower RAM via `scripts/server_ram_probe.py`
plus the evidence report `docs/ram_optimization_report.md`.

DELIVERABLE (all three must exist before FINAL):
1. `scripts/server_ram_probe.py` — offline monitor script that samples RSS/CPU
   of the agemem server process(es), replays a deterministic functional probe
   set, and writes raw + computed results to `ram_optimization_data/baseline.json`
   and `ram_optimization_data/after.json`.
2. `docs/ram_optimization_report.md` — profiling findings, option evaluations,
   implemented change, before/after proof tables.
3. The implemented optimization itself (surgical source changes in the repo).

REFERENCE FACTS (verified; re-check if in doubt):
- Server: FastAPI `api/app.py`, started with `./start_server.sh` (port 8010, /health).
- `/embed` = `api/v1/embed.py` → `memory/prezziari_search.py` (FAISS + pandas +
  Prezzario-Articoli-2026_ocr.parquet ~132 MB) + `memory/embedding.py`
  (torch + sentence-transformers, Qwen/Qwen3-Embedding-0.6B, cached offline at
  ~/.cache/agemem/models, HF_HUB_OFFLINE=1).
- Heavy deps in .venv: torch, sentence-transformers, faiss-cpu, pandas/pyarrow,
  docling, gliner — many already imported lazily; quantify the rest.
- Existing precedent: `scripts/embedding_memory_monitor.py` (RSS via /proc,
  optional psutil — psutil 7.2.2 IS installed).
- Core offline suite (per AGENTS.md): `.venv/bin/python -m unittest tests.test_agemem -v`.

SUCCESS CRITERIA (be strict, no soft passes):
- C1 [process] — `scripts/server_ram_probe.py` exists and runs offline end-to-end
  in one command. It samples RSS + CPU% of the agemem server PID(s) (psutil or
  /proc) at a fixed cadence across a warm-up phase plus a ≥60 s steady-state
  window, replays a deterministic probe set (GET /health, POST /api/v1/embed with
  fixed query/top_k, plus any other offline-safe endpoint), and writes
  `ram_optimization_data/{baseline,after}.json` containing every raw sample and
  computed median/peak. Identical procedure must be usable for baseline AND after.
- C2 [analysis] — The report quantifies the top RAM consumers with measured MB
  numbers, minimum 4 ranked subsystems, including: baseline idle RSS, RSS delta
  of loading the embedding stack (torch + model), RSS delta of the FAISS/parquet
  index load, and eager-import cost of the heavy modules imported into the API
  process. No guesswork: every number traceable to a probe run or import-time
  measurement.
- C3 [result, assumption] — Median steady-state TOTAL RSS of agemem service
  process(es) after the change is ≤ 85% of baseline (≥15% reduction), measured
  by the same script under the same workload (assumption — edit if a different
  target is wanted).
- C4 [decision] — `docs/ram_optimization_report.md` evaluates BOTH candidate
  strategies with measured evidence and states an explicit decision for each:
  (a) split the /embed stack (embedding model + FAISS/parquet) into a separate
  process/service, and (b) redundancy/incongruence removal (duplicate or eager
  heavy imports, double model loads, full-parquet-in-RAM where a lighter load is
  equivalent). The chosen strategy is implemented and verified; the unchosen one
  is documented with the measured reason it was rejected.
- C5 [equivalence] — Functional equivalence is proven: `.venv/bin/python -m unittest tests.test_agemem -v` exits 0, `.venv/bin/python -m pytest tests/test_prezziari_search.py tests/test_api_documents.py -q` exits 0, and deterministic probe responses are identical before/after (same status codes and bodies, or equal within a documented numeric tolerance, e.g. embedding floats). No feature is silently disabled: every config/behavior change is listed in the report with justification. All tests remain offline (no LLM calls, no network).

PRE-FLIGHT (run once before first PLAN):
Verify every tool the loop depends on. Run each check exactly as written:
  - `.venv/bin/python -c "import psutil, fastapi, sentence_transformers, faiss"` → exit 0
  - `test -d ~/.cache/agemem/models/hub/models--Qwen--Qwen3-Embedding-0.6B` → exit 0
  - `.venv/bin/python -m unittest tests.test_agemem -q` → exit 0 (baseline health of the gate)
  - Port free: `ss -tln | grep -q :8010` must NOT find a listener (if occupied, run `./start_server.sh stop` first and re-check)
  - Server boot: `./start_server.sh` then `curl -sf http://localhost:8010/health` must return 200, then `./start_server.sh stop`
If any check fails, print "PRE-FLIGHT FAILED: [check name] — stopping" and exit.
Do NOT substitute improvised alternatives (custom venvs, model re-downloads, other test commands).

LOOP PROTOCOL, repeat every turn:
1. PLAN   - state the single next step you will take this pass.
2. DO     - execute it: measure, change, or write. Save progress to the deliverable files.
3. VERIFY - score the result 1-10 on EACH criterion. Print a table:
            | Criterion | Score | What is still weak |
            Be brutally honest. List exactly what is missing or low quality.
4. DECIDE - if EVERY criterion is 8 or higher, print "FINAL" and stop.
            Otherwise print "ITERATING" and go again, fixing the weakest
            score first.

RULES:
- Maximum 5 iterations. If after 5 passes any criterion is still below 8, print "FINAL (forced after 5 iterations)" with an explanation of what could not be achieved and why, and stop.
- Never call it done until every criterion scores 8 or higher.
- Each pass must fix the weakest score from the last VERIFY.
- Do not ask the user questions. Make a sensible assumption, note it in the PLAN step, and keep going.
- BASELINE FIRST: capture `ram_optimization_data/baseline.json` on the pristine tree (git status clean) BEFORE modifying any source file. A baseline captured after changes is worthless and scores C3 a 1.
- ONE change per pass, then re-measure with the identical probe procedure. Never bundle unrelated optimizations.
- Do not invent numbers. Every MB/CPU% in the report comes from a script run; raw artifacts are saved next to the report. Empty-and-honest scores higher than fabricated.
- Persist progress to the deliverable files every pass so work is never lost.
- Surgical changes only: follow AGENTS.md invariants (orchestrator sole writer of memory mutations, pure system rules, MemoryOpResult contract, all tests offline). Do not "improve" adjacent code. Remove only what YOUR change made unused.
- Do not add dependencies: stdlib + psutil (already in .venv) only.
- Do not git commit; leave the work as working-tree changes for human review.
- Stop the server at the end of every pass (`./start_server.sh stop`) so measurements never pollute each other.

Begin. Run the loop until FINAL.
