#!/usr/bin/env python3
"""
LightOnOCR PDF Extraction Pipeline
===================================

Takes a PDF, renders its pages to PNG at 200 DPI, sends each page to a
LightOnOCR-2-1B-ocr-soup vLLM server, and writes the extracted text as a
structured JSON file.

The model is served externally via vLLM; this script is an HTTP client to it.
Follows the same standalone-script pattern as scripts/embed_document.py — no
orchestrator wiring, no new tool registration.

Primary path: vLLM server (OpenAI-compatible /v1/chat/completions)
Fallback:   local transformers inference (when vLLM URL is not set)

Usage:
    python scripts/ocr_document.py document.pdf
    python scripts/ocr_document.py contract.pdf --dpi 300 --start-page 3 --end-page 5
    python scripts/ocr_document.py book.pdf --vllm-url http://gpu-node:8011/v1/chat/completions --jsonl
    python scripts/ocr_document.py scanned.pdf --max-tokens 8192 --temperature 0.1 --verbose
    python scripts/ocr_document.py big.pdf --batch-size 16
"""


from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import logging
import os
import signal
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Defaults (all overridable via env vars, matching RFC spec)
# ─────────────────────────────────────────────────────────────────────────────

DEFAULT_VLLM_URL = os.getenv(
    "LIGHTONOCR_VLLM_URL", "http://localhost:8011/v1/chat/completions"
)
DEFAULT_MODEL_NAME = os.getenv(
    "LIGHTONOCR_MODEL_NAME", "lightonai/LightOnOCR-2-1B-ocr-soup"
)
DEFAULT_TIMEOUT = int(os.getenv("LIGHTONOCR_TIMEOUT", "120"))
DEFAULT_MAX_RETRIES = int(os.getenv("LIGHTONOCR_MAX_RETRIES", "3"))
DEFAULT_MAX_TOKENS = int(os.getenv("LIGHTONOCR_MAX_TOKENS", "4096"))
DEFAULT_TEMPERATURE = float(os.getenv("LIGHTONOCR_TEMPERATURE", "0.2"))
DEFAULT_TOP_P = float(os.getenv("LIGHTONOCR_TOP_P", "0.9"))
DEFAULT_DPI = 200
DEFAULT_BATCH_SIZE = int(os.getenv("LIGHTONOCR_BATCH_SIZE", "16"))
# 200 DPI / 72 DPI (PDF native) = 2.77
PDF_SCALE_FACTOR = 200 / 72  # 2.777...

# ─────────────────────────────────────────────────────────────────────────────
# PDF rendering
# ─────────────────────────────────────────────────────────────────────────────

import threading as _threading

_thread_local = _threading.local()


def _get_thread_pdf(pdf_bytes: bytes):
    """Return a thread-local PdfDocument, creating it once per thread.

    PDFium is NOT thread-safe.  Creating a fresh PdfDocument per page call
    from multiple threads concurrently corrupts PDFium's internal state,
    eventually causing "Data format error" on every subsequent call after
    enough pages have been processed (issue observed at ~2600 pages with
    batch_size=16).

    Caching one PdfDocument per thread via threading.local() caps the total
    number of PdfDocument instances at the thread-pool worker count instead
    of the total page count, and keeps each instance confined to its own
    thread — satisfying PDFium's single-thread requirement.
    """
    import pypdfium2 as pdfium

    doc = getattr(_thread_local, "doc", None)
    if doc is None:
        doc = pdfium.PdfDocument(pdf_bytes)
        _thread_local.doc = doc
    return doc


def render_page_to_png(pdf_bytes: bytes, page_index: int, scale: float) -> bytes:
    """Render a single PDF page to PNG bytes at the given scale factor.

    Uses a thread-local PdfDocument so each worker thread creates at most
    one instance, avoiding PDFium thread-safety corruption.

    This is CPU-bound and must NOT be called directly from an async context;
    always dispatch via loop.run_in_executor(thread_pool, ...).
    """
    doc = _get_thread_pdf(pdf_bytes)
    page = doc[page_index]
    pil_image = page.render(scale=scale).to_pil()
    buffer = io.BytesIO()
    pil_image.save(buffer, format="PNG")
    return buffer.getvalue()


def open_pdf(file_path: Path) -> "pdfium.PdfDocument":
    """Open a PDF file. Returns PdfDocument or exits with code 3/4."""
    import pypdfium2 as pdfium

    try:
        pdf_bytes = file_path.read_bytes()
        pdf = pdfium.PdfDocument(pdf_bytes)
    except pdfium.PdfiumError as e:
        msg = str(e).lower()
        if "password" in msg or "encrypt" in msg:
            print(f"[error] PDF is encrypted or password-protected: {e}")
            sys.exit(3)
        print(f"[error] Failed to open PDF: {e}")
        sys.exit(3)

    if len(pdf) == 0:
        print(f"[error] PDF has no pages: {file_path}")
        sys.exit(4)

    return pdf


# ─────────────────────────────────────────────────────────────────────────────
# vLLM client (primary path) — async
# ─────────────────────────────────────────────────────────────────────────────


def check_vllm_health(vllm_url: str, timeout: int) -> bool:
    """Test connectivity to the vLLM server. Returns True if reachable."""
    import httpx

    # Derive base URL from the completions endpoint
    base_url = vllm_url.rsplit("/v1/chat/completions", 1)[0]
    health_url = f"{base_url}/health"

    try:
        response = httpx.get(health_url, timeout=min(timeout, 10))
        return response.is_success
    except Exception:
        # Try the models endpoint as fallback
        try:
            models_url = f"{base_url}/v1/models"
            response = httpx.get(models_url, timeout=min(timeout, 10))
            return response.is_success
        except Exception:
            return False


async def ocr_page_vllm_async(
    image_bytes: bytes,
    *,
    client: "httpx.AsyncClient",
    semaphore: asyncio.Semaphore,
    vllm_url: str,
    model_name: str,
    timeout: int,
    max_retries: int,
    max_tokens: int,
    temperature: float,
    top_p: float,
) -> dict:
    """
    Send a single page image to the vLLM server for OCR (async).

    The semaphore limits the number of in-flight requests to batch_size,
    preventing GPU memory pressure from too many concurrent KV caches.

    Returns a dict with keys: text, tokens_input, tokens_output, duration_ms, error.
    """
    import httpx

    image_base64 = base64.b64encode(image_bytes).decode("utf-8")

    payload = {
        "model": model_name,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{image_base64}"},
                    }
                ],
            }
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
    }

    last_error = None
    for attempt in range(max_retries + 1):
        try:
            async with semaphore:
                t0 = time.monotonic()
                response = await client.post(
                    vllm_url,
                    json=payload,
                    timeout=timeout,
                    headers={"Content-Type": "application/json"},
                )
                duration_ms = int((time.monotonic() - t0) * 1000)

            if response.is_success:
                data = response.json()
                choice = data["choices"][0]
                text = choice["message"]["content"]
                usage = data.get("usage", {})
                return {
                    "text": text,
                    "tokens_input": usage.get("prompt_tokens", 0),
                    "tokens_output": usage.get("completion_tokens", 0),
                    "duration_ms": duration_ms,
                    "error": None,
                }
            elif 400 <= response.status_code < 500:
                # Client error — don't retry
                return {
                    "text": None,
                    "tokens_input": 0,
                    "tokens_output": 0,
                    "duration_ms": duration_ms,
                    "error": f"HTTP {response.status_code}: {response.text[:300]}",
                }
            else:
                last_error = f"HTTP {response.status_code}: {response.text[:300]}"

        except httpx.TimeoutException:
            last_error = f"vLLM timeout after {timeout}s"
        except httpx.ConnectError:
            last_error = f"vLLM server at {vllm_url} not reachable"
        except Exception as exc:
            last_error = f"Request failed: {exc}"

        if attempt < max_retries:
            wait = 2 ** attempt  # 1s, 2s, 4s exponential backoff
            logger.warning(
                "Retry %d/%d after %.1fs: %s", attempt + 1, max_retries, wait, last_error
            )
            await asyncio.sleep(wait)

    return {
        "text": None,
        "tokens_input": 0,
        "tokens_output": 0,
        "duration_ms": 0,
        "error": last_error,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Transformers fallback (local inference, no server) — synchronous
# ─────────────────────────────────────────────────────────────────────────────


def ocr_page_transformers(
    image_bytes: bytes,
    *,
    max_tokens: int,
) -> dict:
    """
    Run LightOnOCR locally via transformers (no vLLM server).

    This path is used when LIGHTONOCR_VLLM_URL is unset and
    LIGHTONOCR_USE_TRANSFORMERS is set to 1.

    Local inference cannot benefit from async concurrency — the GPU is
    saturated by a single forward pass. This function remains synchronous and
    is called sequentially from the async loop via run_in_executor.
    """
    import torch
    from PIL import Image

    t0 = time.monotonic()

    image = Image.open(io.BytesIO(image_bytes))

    # Load model and processor once, cache on the function
    if not hasattr(ocr_page_transformers, "_model"):
        logger.info("Loading LightOnOCR model (one-time)...")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if device == "cuda" else torch.float32

        from transformers import (
            LightOnOcrForConditionalGeneration,
            LightOnOcrProcessor,
        )

        ocr_page_transformers._model = LightOnOcrForConditionalGeneration.from_pretrained(
            DEFAULT_MODEL_NAME,
            torch_dtype=dtype,
        ).to(device)
        ocr_page_transformers._processor = LightOnOcrProcessor.from_pretrained(
            DEFAULT_MODEL_NAME
        )
        ocr_page_transformers._device = device
        ocr_page_transformers._dtype = dtype

    model = ocr_page_transformers._model
    processor = ocr_page_transformers._processor
    device = ocr_page_transformers._device
    dtype = ocr_page_transformers._dtype

    # The model expects conversation format with image path
    conversation = [{"role": "user", "content": [{"type": "image", "url": image}]}]

    inputs = processor.apply_chat_template(
        conversation,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    inputs = {
        k: v.to(device=device, dtype=dtype) if v.is_floating_point() else v.to(device)
        for k, v in inputs.items()
    }

    output_ids = model.generate(**inputs, max_new_tokens=max_tokens)
    generated_ids = output_ids[0, inputs["input_ids"].shape[1] :]
    text = processor.decode(generated_ids, skip_special_tokens=True)

    duration_ms = int((time.monotonic() - t0) * 1000)
    return {
        "text": text,
        "tokens_input": inputs["input_ids"].shape[1],
        "tokens_output": len(generated_ids),
        "duration_ms": duration_ms,
        "error": None,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Output
# ─────────────────────────────────────────────────────────────────────────────


def atomic_write_json(path: Path, data) -> None:
    """Write JSON to a temp file then rename (atomic)."""
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_path.rename(path)


def write_jsonl_line(path: Path, record: dict, *, first: bool = False) -> None:
    """Append a single JSON line to a JSONL file."""
    mode = "w" if first else "a"
    with open(path, mode, encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# Async batch orchestrator
# ─────────────────────────────────────────────────────────────────────────────


async def process_pages_async(
    *,
    pdf_bytes: bytes,
    start_page: int,
    end_page: int,
    scale: float,
    batch_size: int,
    use_vllm: bool,
    vllm_url: str,
    timeout: int,
    max_tokens: int,
    temperature: float,
    image_dir: Optional[Path],
    output_path: Path,
    file_path: Path,
    jsonl: bool,
    verbose: bool,
    # shared mutable state (updated in place so SIGINT handler can read them)
    pages: list,
    stats: dict,
) -> None:
    """
    Core async loop: render pages in a ThreadPoolExecutor, fire vLLM requests
    concurrently within each batch, then write results incrementally to disk.

    Memory bound: at most `batch_size` PNG images live in memory at once.
    Concurrency bound: the semaphore ensures at most `batch_size` in-flight
    HTTP requests, keeping GPU KV-cache usage predictable.
    """
    import httpx

    semaphore = asyncio.Semaphore(batch_size)
    loop = asyncio.get_running_loop()

    # One shared thread pool for CPU-bound PNG rendering.
    # max_workers=batch_size so all pages in a batch can render in parallel
    # while waiting for previous-batch HTTP responses to drain.
    thread_pool = ThreadPoolExecutor(max_workers=batch_size)

    # One shared async HTTP client with connection pooling across all batches.
    async with httpx.AsyncClient() as http_client:
        for batch_start in range(start_page, end_page + 1, batch_size):
            batch_end = min(batch_start + batch_size - 1, end_page)
            batch_page_nums = list(range(batch_start, batch_end + 1))

            if verbose:
                print(
                    f"[batch {batch_start}–{batch_end}] "
                    f"Rendering {len(batch_page_nums)} pages..."
                )

            # ── Step 1: render all pages in the batch concurrently (CPU) ──
            # run_in_executor dispatches each render to the thread pool so
            # PNG encoding never blocks the event loop between HTTP responses.
            render_tasks = [
                loop.run_in_executor(
                    thread_pool,
                    render_page_to_png,
                    pdf_bytes,
                    page_num - 1,  # 0-indexed
                    scale,
                )
                for page_num in batch_page_nums
            ]

            # Gather renders; propagate individual exceptions without aborting
            # the whole batch — a single corrupt page shouldn't kill the run.
            render_results = await asyncio.gather(*render_tasks, return_exceptions=True)

            # ── Step 2: fire OCR requests concurrently for rendered pages ──
            ocr_tasks = []
            for page_num, render_result in zip(batch_page_nums, render_results):
                if isinstance(render_result, Exception):
                    # Wrap render failure as a coroutine that immediately
                    # returns an error record so gather stays uniform.
                    async def _render_error(pn=page_num, exc=render_result):
                        return {"page": pn, "png": None, "error": str(exc)}
                    ocr_tasks.append(_render_error())
                else:
                    png_bytes = render_result

                    # Optionally persist the PNG to disk
                    if image_dir:
                        img_path = image_dir / f"page_{page_num:04d}.png"
                        # Write in thread pool to avoid blocking event loop
                        await loop.run_in_executor(
                            thread_pool, img_path.write_bytes, png_bytes
                        )

                    if verbose:
                        print(
                            f"  [{page_num}/{end_page}] OCR "
                            f"({len(png_bytes) / 1024:.0f} KB)..."
                        )

                    if use_vllm:
                        ocr_tasks.append(
                            ocr_page_vllm_async(
                                png_bytes,
                                client=http_client,
                                semaphore=semaphore,
                                vllm_url=vllm_url,
                                model_name=DEFAULT_MODEL_NAME,
                                timeout=timeout,
                                max_retries=DEFAULT_MAX_RETRIES,
                                max_tokens=max_tokens,
                                temperature=temperature,
                                top_p=DEFAULT_TOP_P,
                            )
                        )
                    else:
                        # Transformers: serialise through thread pool so the
                        # GPU isn't double-booked; concurrency = 1 in practice.
                        async def _transformers(png=png_bytes):
                            return await loop.run_in_executor(
                                thread_pool,
                                lambda: ocr_page_transformers(png, max_tokens=max_tokens),
                            )
                        ocr_tasks.append(_transformers())

            # return_exceptions=True: one timeout won't cancel sibling requests
            ocr_results = await asyncio.gather(*ocr_tasks, return_exceptions=True)

            # ── Step 3: collect results, write to disk ──
            for page_num, ocr_result in zip(batch_page_nums, ocr_results):
                # Render had already failed — ocr_result is the error sentinel
                if isinstance(ocr_result, dict) and "png" in ocr_result:
                    page_record = {
                        "page": page_num,
                        "text": None,
                        "tokens_input": 0,
                        "tokens_output": 0,
                        "duration_ms": 0,
                        "error": f"Render failed: {ocr_result['error']}",
                    }
                elif isinstance(ocr_result, Exception):
                    # Unhandled exception from the OCR coroutine itself
                    page_record = {
                        "page": page_num,
                        "text": None,
                        "tokens_input": 0,
                        "tokens_output": 0,
                        "duration_ms": 0,
                        "error": f"OCR failed: {ocr_result}",
                    }
                else:
                    page_record = {"page": page_num, **ocr_result}

                if page_record["error"]:
                    logger.warning(
                        "[%d/%d] Error: %s", page_num, end_page, page_record["error"]
                    )
                elif verbose:
                    print(
                        f"  [{page_num}/{end_page}] Done — "
                        f"in:{page_record['tokens_input']} "
                        f"out:{page_record['tokens_output']} "
                        f"{page_record['duration_ms']}ms"
                    )

                pages.append(page_record)
                stats["pages_processed"] += 1
                stats["total_output_tokens"] += page_record["tokens_output"]
                stats["total_duration_ms"] += page_record["duration_ms"]

                # Incremental disk write after every page (sorted by arrival
                # order which matches page order within a batch)
                if jsonl:
                    record = {"source": str(file_path), **page_record}
                    write_jsonl_line(
                        output_path,
                        record,
                        first=(stats["pages_processed"] == 1),
                    )
                else:
                    _write_json_snapshot(
                        output_path, file_path, stats, pages
                    )

            # Explicitly release PNG bytes for this batch before moving on
            del render_results

    thread_pool.shutdown(wait=False)


def _write_json_snapshot(
    output_path: Path,
    file_path: Path,
    stats: dict,
    pages: list,
) -> None:
    """Write the current state of the output JSON atomically."""
    output = {
        "source": str(file_path),
        "model": DEFAULT_MODEL_NAME,
        "render_dpi": stats["render_dpi"],
        "total_pages": stats["total_pages"],
        "pages_processed": stats["pages_processed"],
        "total_output_tokens": stats["total_output_tokens"],
        "total_duration_ms": stats["total_duration_ms"],
        "pages": list(pages),
    }
    atomic_write_json(output_path, output)


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="OCR a PDF document using LightOnOCR-2-1B-ocr-soup.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s document.pdf
  %(prog)s contract.pdf --dpi 300 --start-page 3 --end-page 5
  %(prog)s book.pdf --vllm-url http://gpu-node:8011/v1/chat/completions --jsonl
  %(prog)s scanned.pdf --max-tokens 8192 --temperature 0.1 --verbose
  %(prog)s big.pdf --batch-size 16
        """,
    )
    parser.add_argument("file", help="Path to PDF file")
    parser.add_argument(
        "--output", "-o",
        help="Output JSON file path (default: <file_stem>_ocr.json)",
    )
    parser.add_argument(
        "--dpi", type=int, default=DEFAULT_DPI,
        help=f"Render DPI for PDF to PNG conversion (default: {DEFAULT_DPI})",
    )
    parser.add_argument(
        "--start-page", type=int, default=1,
        help="First page to process (1-indexed, default: 1)",
    )
    parser.add_argument(
        "--end-page", type=int, default=None,
        help="Last page to process (default: last page)",
    )
    parser.add_argument(
        "--vllm-url",
        default=DEFAULT_VLLM_URL,
        help=f"vLLM endpoint URL (default: $LIGHTONOCR_VLLM_URL or {DEFAULT_VLLM_URL})",
    )
    parser.add_argument(
        "--timeout", type=int, default=DEFAULT_TIMEOUT,
        help=f"Per-page HTTP timeout in seconds (default: {DEFAULT_TIMEOUT})",
    )
    parser.add_argument(
        "--max-tokens", type=int, default=DEFAULT_MAX_TOKENS,
        help=f"Max output tokens per page (default: {DEFAULT_MAX_TOKENS})",
    )
    parser.add_argument(
        "--temperature", type=float, default=DEFAULT_TEMPERATURE,
        help=f"Generation temperature (default: {DEFAULT_TEMPERATURE})",
    )
    parser.add_argument(
        "--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
        metavar="N",
        help=(
            f"Number of pages to render and send concurrently per batch "
            f"(default: $LIGHTONOCR_BATCH_SIZE or {DEFAULT_BATCH_SIZE}). "
            "Use 1 to reproduce the old sequential behaviour."
        ),
    )
    parser.add_argument(
        "--jsonl", action="store_true",
        help="Write one JSON object per line instead of a single JSON document",
    )
    parser.add_argument(
        "--keep-images", action="store_true",
        help="Keep page PNG images on disk after extraction (saved to <file_stem>_pages/)",
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Show per-page timing and token counts",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s" if args.verbose else "%(message)s",
    )

    file_path = Path(args.file).resolve()
    if not file_path.exists():
        print(f"[error] File not found: {args.file}")
        sys.exit(1)

    if args.batch_size < 1:
        print(f"[error] --batch-size must be >= 1, got {args.batch_size}")
        sys.exit(1)

    # Decide vLLM vs transformers
    use_vllm = os.getenv("LIGHTONOCR_USE_TRANSFORMERS", "").strip() != "1"
    if not use_vllm:
        logger.info("Using local transformers inference (no vLLM)")

    # Preflight: check vLLM reachability
    if use_vllm:
        if not check_vllm_health(args.vllm_url, args.timeout):
            print(f"[error] vLLM server at {args.vllm_url} not reachable.")
            print("Start it with:")
            print("  ./scripts/start_ocr_server.sh")
            print("  or: vllm serve lightonai/LightOnOCR-2-1B-ocr-soup \\")
            print("        --host 0.0.0.0 --port 8011 --gpu-memory-utilization 0.85 \\")
            print("        --max-model-len 10000 --dtype bfloat16 \\")
            print("        --limit-mm-per-prompt '{\"image\": 1}' \\")
            print("        --mm-processor-cache-gb 0 --no-enable-prefix-caching")
            sys.exit(2)

    # Open PDF
    # Read the PDF bytes once here in the main thread.  open_pdf validates the
    # file and gives us the page count; the PdfDocument it returns is only used
    # here and is never shared with worker threads.  Each render worker opens
    # its own PdfDocument from the same bytes — PDFium is not thread-safe.
    pdf_bytes = file_path.read_bytes()
    pdf = open_pdf(file_path)   # validation + page count only
    total_pages = len(pdf)
    start_page = max(1, args.start_page)
    end_page = min(args.end_page or total_pages, total_pages)

    if start_page > total_pages:
        print(f"[error] Start page {start_page} exceeds PDF length ({total_pages} pages)")
        sys.exit(1)
    if start_page > end_page:
        print(f"[error] Start page {start_page} > end page {end_page}")
        sys.exit(1)

    # Determine output path
    output_path = Path(args.output or f"{file_path.stem}_ocr.json").resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Image output directory (only if --keep-images)
    image_dir = None
    if args.keep_images:
        image_dir = Path(f"{file_path.stem}_pages")
        image_dir.mkdir(parents=True, exist_ok=True)

    # Scale factor: DPI / 72 (PDF native DPI)
    scale = args.dpi / 72.0

    print("=" * 60)
    print("LightOnOCR PDF Extraction")
    print("=" * 60)
    print(f"  PDF:        {file_path.name}")
    print(f"  Pages:      {start_page}–{end_page} of {total_pages}")
    print(f"  DPI:        {args.dpi} (scale={scale:.2f})")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Model:      {DEFAULT_MODEL_NAME}")
    if use_vllm:
        print(f"  vLLM URL:   {args.vllm_url}")
    else:
        print(f"  Inference:  local transformers")
    print(f"  Output:     {output_path}")
    if args.jsonl:
        print(f"  Format:     JSONL")
    print()

    # Shared mutable state — read by SIGINT handler
    pages: list = []
    stats: dict = {
        "render_dpi": args.dpi,
        "total_pages": total_pages,
        "pages_processed": 0,
        "total_output_tokens": 0,
        "total_duration_ms": 0,
    }

    # Handle Ctrl+C — write partial output then exit
    def on_sigint(signum, frame):
        print(f"\nInterrupted — writing partial output to {output_path}...")
        if args.jsonl:
            write_jsonl_line(
                output_path,
                {"__interrupted__": True},
                first=not output_path.exists(),
            )
            for p in list(pages):
                write_jsonl_line(output_path, {"source": str(file_path), **p})
        else:
            partial = {
                **{
                    "source": str(file_path),
                    "model": DEFAULT_MODEL_NAME,
                },
                **stats,
                "pages": list(pages),
                "interrupted": True,
            }
            atomic_write_json(output_path, partial)
        print(f"Partial output written to {output_path}")
        sys.exit(130)

    signal.signal(signal.SIGINT, on_sigint)

    # Run the async event loop
    asyncio.run(
        process_pages_async(
            pdf_bytes=pdf_bytes,
            start_page=start_page,
            end_page=end_page,
            scale=scale,
            batch_size=args.batch_size,
            use_vllm=use_vllm,
            vllm_url=args.vllm_url,
            timeout=args.timeout,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            image_dir=image_dir,
            output_path=output_path,
            file_path=file_path,
            jsonl=args.jsonl,
            verbose=args.verbose,
            pages=pages,
            stats=stats,
        )
    )

    # Final JSON snapshot (idempotent — incremental writes already done)
    if not args.jsonl:
        _write_json_snapshot(output_path, file_path, stats, pages)

    # Summary
    error_pages = [p["page"] for p in pages if p["error"]]
    print()
    print("=" * 60)
    print(f"Done. {stats['pages_processed']} pages processed.")
    if stats["total_output_tokens"]:
        print(f"  Total output tokens: {stats['total_output_tokens']:,}")
    if stats["total_duration_ms"]:
        print(f"  Total duration:       {stats['total_duration_ms'] / 1000:.1f}s")
    if error_pages:
        print(f"  Errors on pages:      {error_pages}")
    print(f"  Output:               {output_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()