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
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import logging
import os
import signal
import sys
import time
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
# 200 DPI / 72 DPI (PDF native) = 2.77
PDF_SCALE_FACTOR = 200 / 72  # 2.777...

# ─────────────────────────────────────────────────────────────────────────────
# PDF rendering
# ─────────────────────────────────────────────────────────────────────────────


def render_page_to_png(pdf: "pdfium.PdfDocument", page_index: int, scale: float) -> bytes:
    """Render a single PDF page to PNG bytes at the given scale factor."""
    page = pdf[page_index]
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
# vLLM client (primary path)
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


def ocr_page_vllm(
    image_bytes: bytes,
    *,
    vllm_url: str,
    model_name: str,
    timeout: int,
    max_retries: int,
    max_tokens: int,
    temperature: float,
    top_p: float,
) -> dict:
    """
    Send a single page image to the vLLM server for OCR.

    Returns a dict with keys: text, tokens_input, tokens_output, duration_ms, error.
    The model expects a single user message with an image_url content block.
    No system prompt — LightOnOCR directly OCRs whatever image is provided.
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
            t0 = time.monotonic()
            response = httpx.post(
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
            logger.warning("Retry %d/%d after %.1fs: %s", attempt + 1, max_retries, wait, last_error)
            time.sleep(wait)

    return {
        "text": None,
        "tokens_input": 0,
        "tokens_output": 0,
        "duration_ms": 0,
        "error": last_error,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Transformers fallback (local inference, no server)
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

    # Decide vLLM vs transformers
    use_vllm = os.getenv("LIGHTONOCR_USE_TRANSFORMERS", "").strip() != "1"
    if use_vllm:
        ocr_func = lambda img: ocr_page_vllm(
            img,
            vllm_url=args.vllm_url,
            model_name=DEFAULT_MODEL_NAME,
            timeout=args.timeout,
            max_retries=DEFAULT_MAX_RETRIES,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=DEFAULT_TOP_P,
        )
    else:
        logger.info("Using local transformers inference (no vLLM)")
        ocr_func = lambda img: ocr_page_transformers(img, max_tokens=args.max_tokens)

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
    import pypdfium2 as pdfium

    pdf = open_pdf(file_path)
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
    print(f"  Model:      {DEFAULT_MODEL_NAME}")
    if use_vllm:
        print(f"  vLLM URL:   {args.vllm_url}")
    else:
        print(f"  Inference:  local transformers")
    print(f"  Output:     {output_path}")
    if args.jsonl:
        print(f"  Format:     JSONL")
    print()

    pages = []
    total_output_tokens = 0
    total_duration_ms = 0
    pages_processed = 0

    # Handle Ctrl+C — write partial output
    partial_output = None

    def on_sigint(signum, frame):
        nonlocal partial_output
        pages_to_save = list(pages)
        partial_output = {
            "source": str(file_path),
            "model": DEFAULT_MODEL_NAME,
            "render_dpi": args.dpi,
            "total_pages": total_pages,
            "pages_processed": pages_processed,
            "total_output_tokens": total_output_tokens,
            "total_duration_ms": total_duration_ms,
            "pages": pages_to_save,
            "interrupted": True,
        }
        if args.jsonl:
            write_jsonl_line(output_path, {"__interrupted__": True}, first=not output_path.exists())
            for p in pages_to_save:
                record = {"source": str(file_path), **p}
                write_jsonl_line(output_path, record)
        else:
            atomic_write_json(output_path, partial_output)
        print(f"\nInterrupted — partial output written to {output_path}")
        sys.exit(130)

    signal.signal(signal.SIGINT, on_sigint)

    # Process pages
    for page_num in range(start_page, end_page + 1):
        page_idx = page_num - 1  # 0-indexed
        label = f"[{page_num}/{end_page}]"

        if args.verbose:
            print(f"{label} Rendering page {page_num}...")

        try:
            png_bytes = render_page_to_png(pdf, page_idx, scale)
        except Exception as exc:
            logger.error("%s Render failed: %s", label, exc)
            pages.append({
                "page": page_num,
                "text": None,
                "tokens_input": 0,
                "tokens_output": 0,
                "duration_ms": 0,
                "error": f"Render failed: {exc}",
            })
            continue

        if image_dir:
            img_path = image_dir / f"page_{page_num:04d}.png"
            img_path.write_bytes(png_bytes)

        if args.verbose:
            print(f"{label} OCR in progress ({len(png_bytes) / 1024:.0f} KB)...")

        result = ocr_func(png_bytes)

        if result["error"]:
            logger.warning("%s Error: %s", label, result["error"])
        elif args.verbose:
            print(
                f"{label} Done — "
                f"in:{result['tokens_input']} out:{result['tokens_output']} "
                f"{result['duration_ms']}ms"
            )

        page_record = {
            "page": page_num,
            "text": result["text"],
            "tokens_input": result["tokens_input"],
            "tokens_output": result["tokens_output"],
            "duration_ms": result["duration_ms"],
            "error": result["error"],
        }
        pages.append(page_record)
        pages_processed += 1
        total_output_tokens += result["tokens_output"]
        total_duration_ms += result["duration_ms"]

        # Atomic incremental write
        if args.jsonl:
            record = {"source": str(file_path), **page_record}
            write_jsonl_line(output_path, record, first=(page_num == start_page))
        else:
            output = {
                "source": str(file_path),
                "model": DEFAULT_MODEL_NAME,
                "render_dpi": args.dpi,
                "total_pages": total_pages,
                "pages_processed": pages_processed,
                "total_output_tokens": total_output_tokens,
                "total_duration_ms": total_duration_ms,
                "pages": list(pages),
            }
            atomic_write_json(output_path, output)

    # Final write (idempotent — already written incrementally, but ensures
    # final state is correct when the last page was an error)
    if args.jsonl:
        # JSONL already written line-by-line; nothing extra needed
        pass
    else:
        output = {
            "source": str(file_path),
            "model": DEFAULT_MODEL_NAME,
            "render_dpi": args.dpi,
            "total_pages": total_pages,
            "pages_processed": pages_processed,
            "total_output_tokens": total_output_tokens,
            "total_duration_ms": total_duration_ms,
            "pages": list(pages),
        }
        atomic_write_json(output_path, output)

    # Summary
    error_pages = [p["page"] for p in pages if p["error"]]
    print()
    print("=" * 60)
    print(f"Done. {pages_processed} pages processed.")
    if total_output_tokens:
        print(f"  Total output tokens: {total_output_tokens:,}")
    if total_duration_ms:
        print(f"  Total duration:       {total_duration_ms / 1000:.1f}s")
    if error_pages:
        print(f"  Errors on pages:      {error_pages}")
    print(f"  Output:               {output_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
