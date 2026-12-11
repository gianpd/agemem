"""
scripts/server_ram_probe.py
───────────────────────────
Offline RAM/CPU probe for the Agemem API server.

Two modes, both runnable end-to-end with one command:

1. ``serve`` (default) — deterministic end-to-end server probe:
     * starts a clean server via ./start_server.sh (port from config.yaml)
     * warm-up phase: replays the fixed probe set until /embed succeeds
       (this triggers the lazy torch+model and FAISS+parquet loads)
     * steady-state phase: >= 60 s of RSS/CPU sampling at a fixed cadence
       while replaying the same probe set at a fixed interval
     * records every raw sample + computed median/peak per phase
     * records each probe response (status, sha256, latency) so baseline vs
       after functional equivalence can be compared exactly
     * stops the server
     * writes ram_optimization_data/{label}.json

2. ``profile`` — import-time / load-cost measurements in fresh subprocesses
   (eager import RSS of heavy modules, which of them the bare ``api.app``
   import pulls in, model-load cost, parquet+FAISS index-load cost).
     * writes ram_optimization_data/profile_{label}.json

Usage:
    .venv/bin/python scripts/server_ram_probe.py --label baseline
    .venv/bin/python scripts/server_ram_probe.py --label after
    .venv/bin/python scripts/server_ram_probe.py --mode profile --label baseline

Determinism: fixed probe payloads, fixed sampling cadence, fixed phase rules.
No LLM calls, no network beyond localhost.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import psutil

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "ram_optimization_data"

MB = 1024 * 1024

# ── Fixed probe set (identical for baseline and after) ────────────────────────

EMBED_QUERY = "calcestruzzo armato getto in opera per fondazioni"
EMBED_TOP_K = 3

PROBE_SET = [
    {"name": "health", "method": "GET", "path": "/health", "body": None},
    {"name": "documents_list", "method": "GET", "path": "/api/v1/documents/list", "body": None},
    {"name": "embed", "method": "POST", "path": "/api/v1/embed",
     "body": {"text": EMBED_QUERY, "top_k": EMBED_TOP_K}},
]

# ── Server management ─────────────────────────────────────────────────────────

def _server_port() -> int:
    """Read the port from config.yaml exactly like start_server.sh does."""
    try:
        sys.path.insert(0, str(PROJECT_ROOT))
        from core.yaml_config import load_config
        return int(load_config().server.port)
    except Exception:
        return 8010


def _port_pids(port: int) -> list[int]:
    pids = set()
    for conn in psutil.net_connections(kind="tcp"):
        if conn.laddr and conn.laddr.port == port and conn.status == psutil.CONN_LISTEN:
            if conn.pid:
                pids.add(conn.pid)
    return sorted(pids)


def stop_server(port: int) -> None:
    subprocess.run(["./start_server.sh", "stop"], cwd=PROJECT_ROOT,
                   capture_output=True, text=True)
    deadline = time.time() + 15
    while time.time() < deadline:
        if not _port_pids(port):
            return
        time.sleep(0.5)
    for pid in _port_pids(port):
        try:
            psutil.Process(pid).kill()
        except psutil.NoSuchProcess:
            pass
    time.sleep(1)


def start_server(port: int, label: str) -> None:
    log_path = DATA_DIR / f"server_{label}.log"
    with open(log_path, "wb") as log:
        subprocess.Popen(
            ["./start_server.sh"], cwd=PROJECT_ROOT, stdout=log,
            stderr=subprocess.STDOUT, start_new_session=True,
        )
    deadline = time.time() + 120
    while time.time() < deadline:
        if _http("GET", f"http://localhost:{port}/health", None)[0] == 200:
            return
        time.sleep(1.0)
    raise RuntimeError(f"server did not become healthy on port {port}; see {log_path}")


# ── Server process discovery + sampling ───────────────────────────────────────

def find_server_pids() -> list[int]:
    """All PIDs whose cmdline references api.app (uv wrapper + python)."""
    pids = []
    for proc in psutil.process_iter(["pid", "cmdline"]):
        try:
            cmd = " ".join(proc.info["cmdline"] or [])
        except (psutil.NoSuchProcess, psutil.ZombieProcess):
            continue
        if "api.app" in cmd:
            pids.append(proc.info["pid"])
    return sorted(pids)


def sample(pid_cache: dict[int, psutil.Process]) -> dict:
    """One sample: per-pid RSS/CPU + total RSS across server processes."""
    now_pids = find_server_pids()
    per_pid = {}
    for pid in now_pids:
        try:
            if pid not in pid_cache:
                pid_cache[pid] = psutil.Process(pid)
            p = pid_cache[pid]
            per_pid[str(pid)] = {
                "rss_mb": round(p.memory_info().rss / MB, 2),
                "cpu_pct": round(p.cpu_percent(interval=None), 2),
                "cmdline": " ".join(p.cmdline())[:120],
            }
        except (psutil.NoSuchProcess, psutil.ZombieProcess):
            continue
    total_rss = round(sum(v["rss_mb"] for v in per_pid.values()), 2)
    return {"t": round(time.time(), 2), "pids": per_pid, "total_rss_mb": total_rss}


def median(values: list[float]) -> float:
    s = sorted(values)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


# ── HTTP probe ────────────────────────────────────────────────────────────────

def _http(method: str, url: str, body: dict | None) -> tuple[int, bytes, float]:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            raw, status = resp.read(), resp.status
    except urllib.error.HTTPError as e:
        raw, status = e.read(), e.code
    except Exception as e:  # server down / connection refused
        return -1, str(e).encode(), time.perf_counter() - t0
    return status, raw, time.perf_counter() - t0


def fire_probe_set(port: int) -> list[dict]:
    out = []
    for probe in PROBE_SET:
        status, raw, dur = _http(probe["method"],
                                 f"http://localhost:{port}{probe['path']}", probe["body"])
        out.append({
            "name": probe["name"],
            "status": status,
            "body_sha256": hashlib.sha256(raw).hexdigest(),
            "body_bytes": len(raw),
            "latency_s": round(dur, 3),
        })
    return out


# ── serve mode ────────────────────────────────────────────────────────────────

def run_serve(label: str, steady_seconds: int) -> dict:
    port = _server_port()
    DATA_DIR.mkdir(exist_ok=True)
    stop_server(port)  # deterministic: always a fresh, clean server
    print(f"[probe] starting server on port {port} ...")
    start_server(port, label)

    pid_cache: dict[int, psutil.Process] = {}

    # Prime CPU counters so the first real sample is not 0.0.
    for pid in find_server_pids():
        try:
            psutil.Process(pid).cpu_percent(interval=None)
        except psutil.NoSuchProcess:
            pass

    # ── Warm-up: repeat probe rounds until /embed succeeds (lazy loads), ──
    # then keep sampling 20 s more so loads settle.
    print("[probe] warm-up: firing probe rounds until /embed succeeds ...")
    warmup_samples: list[dict] = []
    warmup_probe_rounds: list[list[dict]] = []
    embed_ok_at = None
    t_start = time.time()
    while True:
        warmup_samples.append(sample(pid_cache))
        round_results = fire_probe_set(port)
        warmup_probe_rounds.append(round_results)
        if any(p["name"] == "embed" and p["status"] == 200 for p in round_results):
            if embed_ok_at is None:
                embed_ok_at = time.time()
                print(f"[probe] /embed OK after {embed_ok_at - t_start:.1f}s "
                      f"(torch + model + FAISS + parquet now resident)")
            if time.time() - embed_ok_at >= 20:
                break
        else:
            if time.time() - t_start > 600:
                raise RuntimeError("warm-up failed: /embed never returned 200")
        time.sleep(5.0)
    warmup_duration = time.time() - t_start

    # ── Steady state: fixed-length window, 1 s sampling, probe set every 5 s ──
    print(f"[probe] steady-state: {steady_seconds}s @1s sampling, probes every 5s ...")
    steady_samples: list[dict] = []
    steady_probe_rounds: list[list[dict]] = []
    t_steady = time.time()
    next_probe = time.time()
    while time.time() - t_steady < steady_seconds:
        now = time.time()
        if now >= next_probe:
            steady_probe_rounds.append(fire_probe_set(port))
            next_probe += 5.0
        steady_samples.append(sample(pid_cache))
        time.sleep(1.0)

    # Keep final /embed body for numeric equivalence checks.
    final_status, final_raw, _ = _http("POST", f"http://localhost:{port}/api/v1/embed",
                                       {"text": EMBED_QUERY, "top_k": EMBED_TOP_K})
    final_embed = None
    if final_status == 200:
        try:
            final_embed = json.loads(final_raw)
        except ValueError:
            final_embed = None

    stop_server(port)

    def phase_stats(samples: list[dict]) -> dict:
        totals = [s["total_rss_mb"] for s in samples]
        per_pid = {}
        for s in samples:
            for pid, v in s["pids"].items():
                per_pid.setdefault(pid, []).append(v["rss_mb"])
        return {
            "n_samples": len(samples),
            "total_rss_mb": {
                "median": round(median(totals), 2),
                "peak": round(max(totals), 2),
                "min": round(min(totals), 2),
            },
            "per_pid_median_rss_mb": {pid: round(median(v), 2) for pid, v in per_pid.items()},
        }

    all_samples = warmup_samples + steady_samples
    report = {
        "label": label,
        "meta": {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "port": port,
            "git_commit": subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT,
                capture_output=True, text=True).stdout.strip(),
            "git_dirty": subprocess.run(
                ["git", "status", "--porcelain"], cwd=PROJECT_ROOT,
                capture_output=True, text=True).stdout.strip().splitlines(),
            "probe_set": PROBE_SET,
            "sample_interval_s": 1.0,
            "steady_seconds": steady_seconds,
            "warmup_duration_s": round(warmup_duration, 1),
        },
        "phases": {
            "warmup": {"samples": warmup_samples,
                       "probe_rounds": warmup_probe_rounds},
            "steady": {"samples": steady_samples,
                       "probe_rounds": steady_probe_rounds},
        },
        "computed": {
            "warmup": phase_stats(warmup_samples),
            "steady": phase_stats(steady_samples),
            "overall": phase_stats(all_samples),
        },
        "final_embed_response": final_embed,
        "final_embed_status": final_status,
    }

    out_path = DATA_DIR / f"{label}.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"[probe] wrote {out_path}")
    print(f"[probe] steady-state TOTAL RSS: median="
          f"{report['computed']['steady']['total_rss_mb']['median']} MB  "
          f"peak={report['computed']['steady']['total_rss_mb']['peak']} MB")
    return report


# ── profile mode (import-time / load-cost evidence) ───────────────────────────

HEAVY_MODULES = [
    "numpy", "pandas", "pyarrow", "faiss", "torch", "transformers",
    "sentence_transformers", "fastapi", "uvicorn", "docling", "gliner", "PIL",
]

_CHILD_RSS = (
    "import sys; from pathlib import Path; "
    "rss = int([l for l in open('/proc/self/status') if l.startswith('VmRSS:')][0].split()[1]); "
    "print(rss)"
)


def _child_rss_mb(extra_import: str) -> tuple[float, float]:
    """Wall time + post-import RSS of `python -c extra_import` in a fresh process."""
    code = extra_import + "; " + _CHILD_RSS
    t0 = time.perf_counter()
    r = subprocess.run([str(Path(".venv/bin/python")), "-c", code],
                       cwd=PROJECT_ROOT, capture_output=True, text=True)
    wall = time.perf_counter() - t0
    if r.returncode != 0:
        return wall, -1.0
    return wall, int(r.stdout.strip().splitlines()[-1]) / 1024.0


def run_profile(label: str) -> dict:
    DATA_DIR.mkdir(exist_ok=True)
    venv_python = str(PROJECT_ROOT / ".venv/bin/python")

    # 1. Baseline interpreter RSS (import nothing).
    base_wall, base_rss = _child_rss_mb("pass")

    # 2. Eager import cost per heavy module (fresh process each).
    imports = {}
    for mod in HEAVY_MODULES:
        wall, rss = _child_rss_mb(f"import {mod}")
        imports[mod] = {
            "wall_s": round(wall, 3),
            "rss_mb": round(rss, 2),
            "delta_mb": round(rss - base_rss, 2),
            "ok": rss >= 0,
        }
        print(f"[profile] import {mod:<22s} rss={rss:8.1f} MB  "
              f"delta={rss - base_rss:+8.1f} MB  wall={wall:6.2f}s")

    # 3. Which heavy modules land in sys.modules from `import api.app` alone?
    child = (
        "import sys, json; import api.app; "
        f"heavy = {HEAVY_MODULES!r}; "
        "print(json.dumps([m for m in heavy if m in sys.modules]))"
    )
    r = subprocess.run([venv_python, "-c", child], cwd=PROJECT_ROOT,
                       capture_output=True, text=True)
    eager_in_api = json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 else None

    # 4. api.app import RSS cost itself.
    api_wall, api_rss = _child_rss_mb("import api.app")

    # 5. Embedding stack load cost (torch + sentence_transformers + model).
    stack_model = (
        "from memory.embedding import EmbeddingModule; "
        "m = EmbeddingModule.get_instance(); _ = m.model; "
        "v = m.embed_text('calcestruzzo armato'); assert v.shape[0] == 1024"
    )
    model_wall, model_rss = _child_rss_mb(stack_model)

    # 6. FAISS + parquet index load cost (no torch).
    stack_faiss = (
        "import faiss, numpy as np, pandas as pd; "
        "df = pd.read_parquet('Prezzario-Articoli-2026_ocr.parquet'); "
        "vecs = np.array(df['text_vector'].tolist(), dtype=np.float32); "
        "faiss.normalize_L2(vecs); idx = faiss.IndexFlatIP(vecs.shape[1]); "
        "idx.add(vecs); assert idx.ntotal > 0"
    )
    faiss_wall, faiss_rss = _child_rss_mb(stack_faiss)

    profile = {
        "label": label,
        "meta": {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                 "baseline_interpreter_rss_mb": round(base_rss, 2),
                 "eager_heavy_modules_in_api_app_import": eager_in_api},
        "import_costs": imports,
        "api_app_import": {"wall_s": round(api_wall, 3),
                           "rss_mb": round(api_rss, 2),
                           "delta_mb": round(api_rss - base_rss, 2)},
        "embedding_stack_load": {
            "description": "torch + sentence_transformers + Qwen3-Embedding-0.6B + one embed",
            "wall_s": round(model_wall, 3), "rss_mb": round(model_rss, 2),
            "delta_mb": round(model_rss - base_rss, 2)},
        "faiss_parquet_load": {
            "description": "pandas.read_parquet(132MB) + vectors + IndexFlatIP",
            "wall_s": round(faiss_wall, 3), "rss_mb": round(faiss_rss, 2),
            "delta_mb": round(faiss_rss - base_rss, 2)},
    }
    out_path = DATA_DIR / f"profile_{label}.json"
    out_path.write_text(json.dumps(profile, indent=2))
    print(f"[profile] wrote {out_path}")
    return profile


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Agemem server RAM probe")
    parser.add_argument("--mode", choices=["serve", "profile"], default="serve")
    parser.add_argument("--label", default="baseline", help="baseline | after (output file name)")
    parser.add_argument("--steady-seconds", type=int, default=60)
    args = parser.parse_args()

    if args.mode == "serve":
        run_serve(args.label, args.steady_seconds)
    else:
        run_profile(args.label)


if __name__ == "__main__":
    main()
