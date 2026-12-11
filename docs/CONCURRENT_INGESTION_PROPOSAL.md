---
name: Concurrent Ingestion Architecture
description: Proposal for handling concurrent document ingestion requests safely
type: project
---

# Enhanced Concurrent Ingestion Pipeline

**Status:** Design Proposal
**Date:** 2026-04-02

## Current Architecture Analysis

### Critical Limitations

1. **Single uvicorn worker** (`app.py:88`)
   - No `workers` parameter → only one process handles requests
   - One slow PDF ingestion blocks all other API requests

2. **Blocking subprocess calls** (`tools/corpus.py:429-435`)
   - `subprocess.run()` with 600s timeout fully blocks the thread
   - No async handling, no cancellation support
   - API completely unresponsive during ingestion

3. **Unsafe singleton models** (`ingest/ingest.py`)
   - GLiNER `_ner` initialized at module import (lines 266-280)
   - Docling `_CONVERTER` module-level singleton (lines 79-81)
   - No lock protection, not thread-safe for concurrent inference
   - `torch.cuda` operations are especially unsafe across threads

4. **Global state mutation**
   - `_current_label_config` global variable (line 354)
   - `_CONVERTER_PARAMS` dict tracking (line 81)
   - Concurrent requests corrupt these globals

5. **Filesystem races**
   - `write_document()` writes without atomicity or locks
   - `update_index()` reads/writes `_index.yaml` without protection
   - Two concurrent uploads to same user → corrupted index or lost files

### Result

Two simultaneous upload requests would corrupt state or crash. The system is designed for sequential, single-request ingestion only.

---

## Proposed Architecture

### Strategy: Task Queue with Process Isolation

The core insight: PDF ingestion is inherently CPU/GPU-heavy and slow. We cannot make it fast, but we can make it non-blocking and safe.

**Key decisions:**

1. **Background task queue** — Ingestion moves to async background tasks
2. **Process isolation** — Each ingestion runs in its own process
3. **Per-user locks** — Serialize ingestion per-user, allow parallel across users
4. **Thread-safe read paths** — Search/read operations remain synchronous but safe

---

## Layer 1: API → Non-Blocking Endpoints

### Current Flow (Blocking)

```
POST /upload → read file → subprocess.run(ingest.py) [BLOCKS 5-10min] → return result
```

### Proposed Flow (Async)

```
POST /upload → read file → enqueue job → return job_id immediately (202 Accepted)
GET /jobs/{job_id} → check status → return progress/result
```

**Implementation:**

```python
# api/v1/documents.py

from ingest.job_queue import IngestionJobQueue

job_queue = IngestionJobQueue()

@router.post("/upload")
async def upload_document(...) -> UploadResponse:
    """Enqueue ingestion job, return job_id immediately."""
    validated_user_id = _validate_user_id(user_id)
    
    # Save uploaded file to temp location
    tmp_path = await _save_upload(file)
    
    # Enqueue background job
    job_id = job_queue.enqueue(
        user_id=validated_user_id,
        file_path=tmp_path,
        doc_type=doc_type,
        labels=labels,
        original_filename=filename,
    )
    
    return UploadResponse(
        success=True,
        job_id=job_id,
        status="queued",
        message=f"Ingestion queued. Poll /jobs/{job_id} for status.",
    )


@router.get("/jobs/{job_id}")
def get_job_status(job_id: str) -> JobStatusResponse:
    """Check ingestion job status."""
    status = job_queue.get_status(job_id)
    return JobStatusResponse(**status)
```

---

## Layer 2: Task Queue Implementation

### Option A: Custom asyncio Queue (Recommended for simplicity)

```python
# ingest/job_queue.py

import asyncio
from dataclasses import dataclass
from typing import Dict, Any
from pathlib import Path
import uuid
import logging

logger = logging.getLogger("agemem")


@dataclass
class IngestionJob:
    job_id: str
    user_id: str
    file_path: Path
    doc_type: str
    labels: str
    original_filename: str | None
    status: str  # queued, running, completed, failed
    progress: float  # 0.0 - 1.0
    result: Dict[str, Any] | None
    error: str | None
    created_at: float
    started_at: float | None
    completed_at: float | None


class IngestionJobQueue:
    """
    Async task queue for document ingestion.
    
    Uses asyncio workers to process jobs in background.
    Each job runs in its own subprocess to isolate model state.
    """
    
    def __init__(self, max_workers: int = 2):
        self.max_workers = max_workers
        self._queue: asyncio.Queue[IngestionJob] = asyncio.Queue()
        self._jobs: Dict[str, IngestionJob] = {}
        self._user_locks: Dict[str, asyncio.Lock] = {}  # Per-user serialization
        self._workers: list[asyncio.Task] = []
        self._running = False
    
    async def start(self):
        """Start background workers."""
        if self._running:
            return
        self._running = True
        for i in range(self.max_workers):
            worker = asyncio.create_task(self._worker_loop(i))
            self._workers.append(worker)
        logger.info(f"[JobQueue] Started {self.max_workers} workers")
    
    async def stop(self):
        """Stop workers gracefully."""
        self._running = False
        for worker in self._workers:
            worker.cancel()
        await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers.clear()
    
    def enqueue(
        self,
        user_id: str,
        file_path: Path,
        doc_type: str,
        labels: str,
        original_filename: str | None,
    ) -> str:
        """Enqueue a new ingestion job."""
        job_id = f"ing_{uuid.uuid4().hex[:8]}"
        
        job = IngestionJob(
            job_id=job_id,
            user_id=user_id,
            file_path=file_path,
            doc_type=doc_type,
            labels=labels,
            original_filename=original_filename,
            status="queued",
            progress=0.0,
            result=None,
            error=None,
            created_at=time.time(),
            started_at=None,
            completed_at=None,
        )
        
        self._jobs[job_id] = job
        self._queue.put_nowait(job)
        
        logger.info(f"[JobQueue] Enqueued job {job_id} for user {user_id}")
        return job_id
    
    def get_status(self, job_id: str) -> Dict[str, Any]:
        """Get job status."""
        job = self._jobs.get(job_id)
        if not job:
            return {"error": f"Job {job_id} not found"}
        
        return {
            "job_id": job.job_id,
            "status": job.status,
            "progress": job.progress,
            "result": job.result,
            "error": job.error,
            "created_at": job.created_at,
            "started_at": job.started_at,
            "completed_at": job.completed_at,
        }
    
    async def _worker_loop(self, worker_id: int):
        """Worker process loop."""
        logger.info(f"[Worker {worker_id}] Started")
        
        while self._running:
            try:
                job = await asyncio.wait_for(self._queue.get(), timeout=1.0)
            except asyncio.TimeoutError:
                continue
            
            # Get per-user lock (serialize ingestion per user)
            if job.user_id not in self._user_locks:
                self._user_locks[job.user_id] = asyncio.Lock()
            
            user_lock = self._user_locks[job.user_id]
            
            async with user_lock:
                await self._process_job(job)
    
    async def _process_job(self, job: IngestionJob):
        """Process a single ingestion job."""
        import time
        
        job.status = "running"
        job.started_at = time.time()
        job.progress = 0.1
        
        try:
            # Run ingestion in subprocess (isolates model state)
            result = await self._run_ingestion_subprocess(job)
            
            job.status = "completed"
            job.progress = 1.0
            job.result = result
            job.completed_at = time.time()
            
            logger.info(f"[JobQueue] Job {job.job_id} completed")
            
        except Exception as e:
            job.status = "failed"
            job.error = str(e)
            job.completed_at = time.time()
            
            logger.error(f"[JobQueue] Job {job.job_id} failed: {e}")
        
        finally:
            # Clean up temp file
            try:
                job.file_path.unlink()
            except FileNotFoundError:
                pass
    
    async def _run_ingestion_subprocess(self, job: IngestionJob) -> Dict[str, Any]:
        """Run ingestion in subprocess for isolation."""
        import asyncio
        
        cmd = [
            "uv", "run", "ingest/ingest_worker.py",  # New worker script
            str(job.file_path),
            job.doc_type,
            "--labels", job.labels,
            "--corpus", str(USER_CORPUS_BASE / job.user_id),
        ]
        
        if job.original_filename:
            cmd.extend(["--original-filename", job.original_filename])
        
        # Async subprocess execution
        process = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=str(Path(__file__).parent.parent),
        )
        
        stdout, stderr = await process.communicate()
        
        if process.returncode != 0:
            raise RuntimeError(stderr.decode() or "Unknown error")
        
        # Parse output for doc_id
        output = stdout.decode()
        import re
        doc_id_match = re.search(r'doc_id\s*[:=]\s*(\S+)', output)
        doc_id = doc_id_match.group(1) if doc_id_match else "unknown"
        
        return {"doc_id": doc_id, "output": output}
```

**Why subprocess isolation:**

- Each ingestion gets fresh process with fresh model state
- No thread-safety concerns for torch/GLiNER/Docling
- Crash in one ingestion doesn't affect others
- GPU memory released when process exits
- Natural sandboxing

---

## Layer 3: Per-User File Locking

For additional safety on filesystem operations:

```python
# ingest/file_lock.py

import fcntl
import os
from pathlib import Path
from contextlib import contextmanager


@contextmanager
def file_lock(lock_path: Path):
    """
    POSIX file lock for coordinating writes.
    
    Usage:
        with file_lock(corpus / "_index.lock"):
            update_index(...)
    """
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)  # Exclusive lock
        yield
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


# Modified update_index with locking
def update_index_safe(doc_id: str, title: str, doc_type: str,
                      doc_date: str | None, filepath: Path,
                      corpus: Path):
    """Update index with file locking."""
    lock_path = corpus / "_index.lock"
    
    with file_lock(lock_path):
        idx_path = corpus / "_index.yaml"
        index: Dict = {}
        
        if idx_path.exists():
            with open(idx_path) as f:
                index = yaml.safe_load(f) or {}
        
        index[doc_id] = {
            "title": title,
            "type": doc_type,
            "date": doc_date,
            "file": str(filepath),
            "added_at": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%S"),
        }
        
        # Atomic write: write to temp, then rename
        tmp_path = idx_path.with_suffix(".tmp")
        with open(tmp_path, "w") as f:
            yaml.dump(index, f, allow_unicode=True, sort_keys=False)
        
        tmp_path.replace(idx_path)  # Atomic on POSIX
```

---

## Layer 4: Read Path Thread Safety

Search and read operations remain synchronous but need thread-safe model access:

```python
# ingest/model_pool.py

import threading
from pathlib import Path

class ModelPool:
    """
    Thread-safe model access pool.
    
    For read-only operations (search, entity extraction on existing docs),
    we can share models with proper locking.
    """
    
    _instance = None
    _lock = threading.Lock()
    
    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._models = {}
                    cls._instance._model_locks = {}
        return cls._instance
    
    def get_gliner(self):
        """Get GLiNER model with thread-safe access."""
        if "gliner" not in self._models:
            with self._lock:
                if "gliner" not in self._models:
                    from gliner import GLiNER
                    self._models["gliner"] = GLiNER.from_pretrained(
                        "urchade/gliner_medium-v2.1",
                        max_length=384
                    )
                    self._model_locks["gliner"] = threading.Lock()
        
        return self._models["gliner"], self._model_locks["gliner"]
    
    def infer_gliner(self, text: str, labels: list, threshold: float = 0.4):
        """Run GLiNER inference with lock protection."""
        model, lock = self.get_gliner()
        
        with lock:
            return model.predict_entities(text, labels, threshold=threshold)
```

**Note:** For ingestion we use subprocess isolation (no need for this pool). This is only for search/read operations that might do entity extraction on existing documents.

---

## Layer 5: Uvicorn Configuration

```python
# api/app.py - Modified run()

def run():
    """Entry point for the `agemem-api` console script."""
    import uvicorn
    
    cfg = get_yaml_config()
    host = cfg.server.host
    port = cfg.server.port
    
    # Start job queue workers before uvicorn
    from ingest.job_queue import job_queue
    import asyncio
    
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    loop.run_until_complete(job_queue.start())
    
    # Run with multiple workers for read throughput
    # Ingestion still goes through job queue (single-threaded per user)
    uvicorn.run(
        "api.app:app",
        host=host,
        port=port,
        workers=2,  # Multiple workers for concurrent reads
        reload=cfg.server.reload,
    )
```

**Alternative: Separate ingestion worker process**

If we want true parallel ingestion (not just non-blocking):

```yaml
# config.yaml additions

ingestion:
  max_concurrent_jobs: 2  # Max parallel ingestion jobs
  worker_processes: 1     # Dedicated worker process (0 = in-app)
```

---

## Worker Script: `ingest/ingest_worker.py`

New script for subprocess-isolated ingestion:

```python
#!/usr/bin/env python3
"""
ingest/ingest_worker.py
───────────────────────
Isolated ingestion worker — runs in subprocess for safety.

Called by job queue with:
    uv run ingest/ingest_worker.py <file> <doc_type> --labels <labels> --corpus <path>
"""

import argparse
import sys
from pathlib import Path

# Import core functions (not module-level singletons)
from ingest.ingest_core import (
    parse_pdf,
    extract_entities,
    write_document,
    load_labels,
)
from ingest.file_lock import update_index_safe


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("file_path")
    parser.add_argument("doc_type")
    parser.add_argument("--labels", default="edilizia")
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--original-filename", default=None)
    
    args = parser.parse_args()
    
    corpus = Path(args.corpus)
    corpus.mkdir(parents=True, exist_ok=True)
    
    file_path = Path(args.file_path)
    label_config = load_labels(args.labels)
    
    # Parse
    if file_path.suffix.lower() == ".pdf":
        markdown, sections = parse_pdf(file_path)
    else:
        markdown = file_path.read_text()
        sections = []
    
    # Extract entities
    entities = extract_entities(markdown, label_config)
    
    # Write with locking
    out_path = write_document(
        file_path, markdown, sections, entities,
        args.doc_type, label_config,
        display_name=args.original_filename,
        corpus=corpus,  # Write to target corpus
    )
    
    doc_id = out_path.stem
    title = out_path.stem  # Simplified
    doc_date = None
    
    update_index_safe(doc_id, title, args.doc_type, doc_date, out_path, corpus)
    
    print(f"doc_id: {doc_id}")
    sys.exit(0)


if __name__ == "__main__":
    main()
```

---

## Summary of Changes

| Layer | Current | Proposed |
|-------|---------|----------|
| API endpoint | Blocking `subprocess.run()` | Async enqueue → return job_id |
| Task execution | Inline, blocks API | Background queue with subprocess workers |
| Model state | Unsafe globals | Per-process fresh load |
| User isolation | Global corpus, no locking | Per-user corpus + asyncio lock |
| Index updates | No locking, race conditions | POSIX file lock + atomic rename |
| Uvicorn | Single worker | 2 workers (reads concurrent, writes queued) |

---

## Migration Path

1. **Phase 1:** Add job queue infrastructure (no API changes)
   - Create `ingest/job_queue.py`
   - Create `ingest/ingest_worker.py`
   - Create `ingest/file_lock.py`

2. **Phase 2:** Modify API endpoints
   - `/upload` → enqueue + return job_id
   - Add `/jobs/{job_id}` status endpoint
   - Keep `/ingest` as-is for backward compatibility

3. **Phase 3:** Refactor ingest.py
   - Move core functions to `ingest_core.py`
   - Remove module-level singletons
   - Add corpus parameter to write functions

4. **Phase 4:** Add multi-worker support
   - Configure uvicorn workers
   - Start job queue on app startup

---

## Trade-offs

**Pros:**
- API stays responsive during ingestion
- Safe concurrent uploads across users
- Clean isolation, easy to debug
- GPU memory managed per-process
- No thread-safety complexity for models

**Cons:**
- Slightly higher latency (subprocess spawn)
- More complexity in job tracking
- Clients must poll for status
- No true parallel ingestion per-user (serialized for safety)

**Why per-user serialization:**
- Avoid index corruption
- Prevent duplicate doc_id collisions
- Simple mental model for users (one upload at a time per user)
- Cross-user parallelism gives most of the benefit anyway

---

## Alternative Approaches Considered

### Celery + Redis

- Pros: Battle-tested, persistent queue, monitoring
- Cons: External dependency (Redis), more infrastructure
- Decision: Overkill for single-server deployment

### Thread-safe model wrappers

- Pros: No subprocess overhead
- Cons: Complex, torch.cuda is not thread-safe, memory leaks
- Decision: Subprocess isolation is simpler and safer

### Multiprocessing Pool

- Pros: Python-native, no asyncio needed
- Cons: Models loaded per-process startup, GPU memory multiplied
- Decision: Async subprocess gives better control

---

## API Contract

### POST /upload (New)

```json
// Request
{
  "file": <multipart>,
  "doc_type": "document",
  "labels": "generic"
}
// Headers: X-Agemem-User-ID: user123

// Response (202 Accepted)
{
  "success": true,
  "job_id": "ing_a1b2c3d4",
  "status": "queued",
  "message": "Ingestion queued. Poll /jobs/ing_a1b2c3d4 for status."
}
```

### GET /jobs/{job_id} (New)

```json
// Response (while running)
{
  "job_id": "ing_a1b2c3d4",
  "status": "running",
  "progress": 0.35,
  "result": null,
  "error": null,
  "created_at": 1712345678.0,
  "started_at": 1712345679.5,
  "completed_at": null
}

// Response (completed)
{
  "job_id": "ing_a1b2c3d4",
  "status": "completed",
  "progress": 1.0,
  "result": {
    "doc_id": "contract_abc123",
    "output": "..."
  },
  "error": null,
  "created_at": 1712345678.0,
  "started_at": 1712345679.5,
  "completed_at": 1712345700.0
}

// Response (failed)
{
  "job_id": "ing_a1b2c3d4",
  "status": "failed",
  "progress": 0.1,
  "result": null,
  "error": "PDF parsing failed: corrupted file",
  ...
}
```

---

## How to Apply

This proposal should guide the refactoring:

1. Search operations remain synchronous (they're fast and read-only)
2. Ingestion becomes async with job tracking
3. Each ingestion subprocess has fresh model state
4. Per-user locks prevent concurrent writes to same corpus
5. File locking prevents index corruption