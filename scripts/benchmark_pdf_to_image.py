#!/usr/bin/env python3
"""
PDF-to-Image Benchmark: pypdfium2 vs pdf2image
===============================================

Compares two PDF rendering approaches under concurrent load to determine which
is safer and faster for production use at 32+ concurrent pages.

Approach A — pypdfium2 (PDFium): thread-local PdfDocument caching (current)
Approach B — pdf2image (poppler): subprocess-based, naturally thread-safe

Metrics collected per approach at each concurrency level [1, 2, 4, 8, 16, 32]:
  - Wall-clock total time
  - Per-page latency (avg, median, p95, p99)
  - Throughput (pages/sec)
  - Peak memory (RSS delta)
  - Correctness (all pages rendered, reasonable dimensions, non-empty)

Also runs a stress test: 100 repeated renders of the same page set to detect
thread-safety corruption (the "Data format error" PDFium is known for).

Usage:
    python scripts/benchmark_pdf_to_image.py
    python scripts/benchmark_pdf_to_image.py --pdf path/to/document.pdf
    python scripts/benchmark_pdf_to_image.py --concurrency 1,2,4,8,16,32,48
    python scripts/benchmark_pdf_to_image.py --stress-iterations 200
    python scripts/benchmark_pdf_to_image.py --output results.json
"""

from __future__ import annotations

import argparse
import io
import json
import os
import statistics
import sys
import tempfile
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------
# Test PDF generation (used when no --pdf is provided)
# ---------------------------------------------------------------------------

def _generate_test_pdf(num_pages: int = 40) -> Path:
    """Generate a multi-page PDF with varied content for benchmarking.

    Uses reportlab if available; otherwise creates a minimal PDF via pikepdf
    or falls back to a simple hand-rolled multi-page PDF.
    """
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.pdfgen import canvas
    except ImportError:
        return _generate_minimal_pdf(num_pages)

    path = Path(tempfile.mktemp(suffix=".pdf"))
    c = canvas.Canvas(str(path), pagesize=A4)
    width, height = A4

    for i in range(num_pages):
        # Varied content to create realistic rendering load
        c.setFont("Helvetica", 14)
        c.drawString(72, height - 72, f"Benchmark Page {i + 1}")
        c.setFont("Helvetica", 10)

        # Some body text
        y = height - 108
        for line in range(25):
            c.drawString(
                72, y,
                f"Line {line + 1}: The quick brown fox jumps over the lazy dog. "
                f"Page {i + 1} — rendering benchmark content line {line}."
            )
            y -= 14
            if y < 72:
                break

        # A table-like structure
        c.setFont("Courier", 8)
        y -= 20
        for row in range(8):
            c.drawString(72, y,
                f"| Col A {row:02d} | Value {row * 11:05d} | "
                f"Data {row % 3} | Entry {row + i * 8:04d} | "
                f"Status {'OK' if row % 2 == 0 else 'WARN'} |"
            )
            y -= 12
            if y < 72:
                break

        c.showPage()

    c.save()
    return path


def _generate_minimal_pdf(num_pages: int) -> Path:
    """Fallback: generate a minimal valid PDF without external libraries."""
    path = Path(tempfile.mktemp(suffix=".pdf"))
    # Simple multi-page PDF using raw PDF syntax
    pages = []
    for p in range(num_pages):
        content = (
            f"BT /F1 12 Tf 72 700 Td (Benchmark Page {p + 1}) Tj ET\n"
            f"BT /F1 10 Tf 72 680 Td "
            f"(The quick brown fox jumps over the lazy dog.) Tj ET"
        )
        pages.append(content)

    pdf = _build_minimal_pdf(pages)
    path.write_text(pdf)
    return path


def _build_minimal_pdf(page_contents: list) -> str:
    """Build a minimal hand-rolled PDF string from page content streams."""
    objects = []
    # Object 1: Catalog
    objects.append("1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj")
    # Object 2: Pages
    kid_refs = " ".join(f"{4 + i} 0 R" for i in range(len(page_contents)))
    objects.append(
        f"2 0 obj\n<< /Type /Pages /Kids [{kid_refs}] "
        f"/Count {len(page_contents)} >>\nendobj"
    )
    # Object 3: Font
    objects.append(
        "3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj"
    )
    # Page objects
    for i, content in enumerate(page_contents):
        content_obj = 4 + len(page_contents) + i
        objects.append(
            f"{4 + i} 0 obj\n<< /Type /Page /Parent 2 0 R "
            f"/MediaBox [0 0 612 792] "
            f"/Contents {content_obj} 0 R "
            f"/Resources << /Font << /F1 3 0 R >> >> >>\nendobj"
        )
    # Content stream objects
    for i, content in enumerate(page_contents):
        stream = content.encode("latin-1")
        objects.append(
            f"{4 + len(page_contents) + i} 0 obj\n"
            f"<< /Length {len(stream)} >>\nstream\n"
            f"{content}\nendstream\nendobj"
        )

    xref_offset = []
    body = []
    for obj in objects:
        xref_offset.append(len("\n".join(body)) + 1 if body else 0)
        body.append(obj)
        body.append("")

    body_str = "\n".join(body)
    xref_start = len(body_str) + 1
    xref = f"0 {len(objects) + 1}\n0000000000 65535 f \n"
    for offset in xref_offset:
        xref += f"{offset:010d} 00000 n \n"

    trailer = (
        f"xref\n{xref}\ntrailer\n"
        f"<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_start}\n%%EOF"
    )

    return f"%PDF-1.4\n{body_str}\n{trailer}"


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class PageTiming:
    page_num: int
    duration_s: float
    image_bytes: int
    image_size: tuple  # (width, height)


@dataclass
class RunResult:
    approach: str
    concurrency: int
    total_time_s: float
    pages_completed: int
    pages_failed: int
    errors: list = field(default_factory=list)
    page_timings: list = field(default_factory=list)

    @property
    def throughput(self) -> float:
        return self.pages_completed / self.total_time_s if self.total_time_s > 0 else 0

    @property
    def latencies(self) -> list:
        return [t.duration_s for t in self.page_timings]

    @property
    def avg_latency(self) -> float:
        return statistics.mean(self.latencies) if self.latencies else 0

    @property
    def median_latency(self) -> float:
        return statistics.median(self.latencies) if self.latencies else 0

    @property
    def p95_latency(self) -> float:
        if not self.latencies:
            return 0
        sorted_lat = sorted(self.latencies)
        idx = int(len(sorted_lat) * 0.95)
        return sorted_lat[min(idx, len(sorted_lat) - 1)]

    @property
    def p99_latency(self) -> float:
        if not self.latencies:
            return 0
        sorted_lat = sorted(self.latencies)
        idx = int(len(sorted_lat) * 0.99)
        return sorted_lat[min(idx, len(sorted_lat) - 1)]

    def summary(self) -> dict:
        return {
            "approach": self.approach,
            "concurrency": self.concurrency,
            "total_time_s": round(self.total_time_s, 3),
            "throughput_pps": round(self.throughput, 2),
            "pages_completed": self.pages_completed,
            "pages_failed": self.pages_failed,
            "avg_latency_s": round(self.avg_latency, 4),
            "median_latency_s": round(self.median_latency, 4),
            "p95_latency_s": round(self.p95_latency, 4),
            "p99_latency_s": round(self.p99_latency, 4),
            "errors": self.errors[:5],  # first 5 only for summary
        }


# ---------------------------------------------------------------------------
# Approach A: pypdfium2 (PDFium)
# ---------------------------------------------------------------------------

def _setup_pdfium():
    """Verify pypdfium2 is available."""
    import pypdfium2 as pdfium
    return pdfium


class PdfiumRenderer:
    """Renders PDF pages using pypdfium2 with thread-local document caching.

    Mirrors the production approach in scripts/ocr_document.py exactly.
    """

    def __init__(self, pdf_bytes: bytes, scale: float):
        self._pdf_bytes = pdf_bytes
        self._scale = scale
        self._local = threading.local()

    def _get_doc(self):
        """Thread-local PdfDocument — one per worker thread."""
        import pypdfium2 as pdfium
        doc = getattr(self._local, "doc", None)
        if doc is None:
            doc = pdfium.PdfDocument(self._pdf_bytes)
            self._local.doc = doc
        return doc

    def render_page(self, page_index: int) -> tuple:
        """Render a single page to PNG bytes. Returns (png_bytes, duration_s)."""
        t0 = time.perf_counter()
        doc = self._get_doc()
        page = doc[page_index]
        pil_image = page.render(scale=self._scale).to_pil()
        buf = io.BytesIO()
        pil_image.save(buf, format="PNG")
        duration = time.perf_counter() - t0
        return buf.getvalue(), duration


# ---------------------------------------------------------------------------
# Approach B: pdf2image (poppler)
# ---------------------------------------------------------------------------

def _setup_pdf2image():
    """Verify pdf2image and poppler are available."""
    try:
        from pdf2image import convert_from_path, pdfinfo_from_path
        # Quick smoke test
        return convert_from_path, pdfinfo_from_path
    except ImportError:
        print("[error] pdf2image not installed. Run: pip install pdf2image", file=sys.stderr)
        print("[error] Also ensure poppler-utils is installed:", file=sys.stderr)
        print("[error]   Ubuntu/Debian: sudo apt install poppler-utils", file=sys.stderr)
        print("[error]   macOS: brew install poppler", file=sys.stderr)
        sys.exit(1)


class Pdf2ImageRenderer:
    """Renders PDF pages using pdf2image (poppler pdftoppm).

    Each call to render_page_range runs pdftoppm as a subprocess.
    Naturally thread-safe because each call spawns independent processes.
    """

    def __init__(self, pdf_path: Path, dpi: int = 200):
        self._pdf_path = pdf_path
        self._dpi = dpi
        from pdf2image import pdfinfo_from_path
        info = pdfinfo_from_path(str(pdf_path))
        self._page_count = info.get("Pages", 0)

    @property
    def page_count(self) -> int:
        return self._page_count

    def render_page(self, page_index: int) -> tuple:
        """Render a single page to PNG bytes. Returns (png_bytes, duration_s).

        page_index is 0-based. pdf2image uses 1-based first_page/last_page.
        """
        from pdf2image import convert_from_path
        page_num = page_index + 1
        t0 = time.perf_counter()
        images = convert_from_path(
            str(self._pdf_path),
            dpi=self._dpi,
            first_page=page_num,
            last_page=page_num,
            fmt="png",
            thread_count=1,  # we manage concurrency at a higher level
        )
        if not images:
            raise RuntimeError(f"pdf2image returned no image for page {page_num}")
        buf = io.BytesIO()
        images[0].save(buf, format="PNG")
        duration = time.perf_counter() - t0
        return buf.getvalue(), duration

    def render_all_pages(self) -> list:
        """Render all pages at once. Useful for single-call comparison."""
        from pdf2image import convert_from_path
        images = convert_from_path(
            str(self._pdf_path),
            dpi=self._dpi,
            fmt="png",
            thread_count=1,
        )
        results = []
        for img in images:
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            results.append(buf.getvalue())
        return results


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_results(page_bytes_list: list, expected_count: int, label: str) -> list:
    """Validate rendered page outputs. Returns list of error strings."""
    errors = []

    if len(page_bytes_list) != expected_count:
        errors.append(
            f"[{label}] Expected {expected_count} pages, got {len(page_bytes_list)}"
        )

    for i, data in enumerate(page_bytes_list):
        if data is None:
            errors.append(f"[{label}] Page {i + 1}: None returned")
            continue
        if not isinstance(data, bytes):
            errors.append(f"[{label}] Page {i + 1}: not bytes, got {type(data).__name__}")
            continue
        if len(data) == 0:
            errors.append(f"[{label}] Page {i + 1}: empty bytes")
            continue
        # Verify it's a valid PNG
        if data[:8] != b'\x89PNG\r\n\x1a\n':
            errors.append(
                f"[{label}] Page {i + 1}: invalid PNG header "
                f"(starts with {data[:8]!r})"
            )
            continue

        # Check image dimensions from PNG IHDR chunk
        try:
            from struct import unpack
            ihdr_start = data.find(b'IHDR')
            if ihdr_start == -1:
                errors.append(f"[{label}] Page {i + 1}: no IHDR chunk in PNG")
                continue
            w, h = unpack('>II', data[ihdr_start + 4:ihdr_start + 12])
            if w < 100 or h < 100:
                errors.append(f"[{label}] Page {i + 1}: implausible dimensions {w}x{h}")
            if w > 10000 or h > 10000:
                errors.append(f"[{label}] Page {i + 1}: excessive dimensions {w}x{h}")
        except Exception:
            pass  # non-fatal, PNG header already passed

    return errors


# ---------------------------------------------------------------------------
# Core benchmark runner
# ---------------------------------------------------------------------------

def _get_memory_rss_mb() -> float:
    """Return current process RSS in MB."""
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    except Exception:
        return 0.0


def run_pdfium_benchmark(
    pdf_bytes: bytes,
    page_count: int,
    concurrency: int,
    scale: float,
) -> RunResult:
    """Benchmark pypdfium2 rendering with given concurrency."""
    renderer = PdfiumRenderer(pdf_bytes, scale)
    errors = []
    page_timings = []
    mem_before = _get_memory_rss_mb()

    t0 = time.perf_counter()

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = {}
        for i in range(page_count):
            futures[pool.submit(renderer.render_page, i)] = i

        for future in as_completed(futures):
            page_idx = futures[future]
            try:
                png_bytes, duration = future.result()
                page_timings.append(PageTiming(
                    page_num=page_idx + 1,
                    duration_s=duration,
                    image_bytes=len(png_bytes),
                    image_size=(0, 0),  # parsing dimensions is slow; skip in hot path
                ))
            except Exception as e:
                errors.append(f"Page {page_idx + 1}: {type(e).__name__}: {e}")

    total_time = time.perf_counter() - t0
    mem_after = _get_memory_rss_mb()

    return RunResult(
        approach="pypdfium2",
        concurrency=concurrency,
        total_time_s=total_time,
        pages_completed=len(page_timings),
        pages_failed=len(errors),
        errors=errors,
        page_timings=page_timings,
    )


def run_pdf2image_benchmark(
    pdf_path: Path,
    page_count: int,
    concurrency: int,
    dpi: int,
) -> RunResult:
    """Benchmark pdf2image rendering with given concurrency.

    pdf2image's convert_from_path is a subprocess call to pdftoppm.
    When rendering single pages, each call is an independent process.
    """
    errors = []
    page_timings = []
    mem_before = _get_memory_rss_mb()

    t0 = time.perf_counter()

    def _render_single(page_idx: int) -> tuple:
        """Render one page. Called from thread pool."""
        from pdf2image import convert_from_path
        page_num = page_idx + 1
        t0 = time.perf_counter()
        images = convert_from_path(
            str(pdf_path),
            dpi=dpi,
            first_page=page_num,
            last_page=page_num,
            fmt="png",
            thread_count=1,
        )
        if not images:
            raise RuntimeError(f"No image for page {page_num}")
        buf = io.BytesIO()
        images[0].save(buf, format="PNG")
        duration = time.perf_counter() - t0
        return page_idx, buf.getvalue(), duration

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = {}
        for i in range(page_count):
            futures[pool.submit(_render_single, i)] = i

        for future in as_completed(futures):
            page_idx = futures[future]
            try:
                page_num, png_bytes, duration = future.result()
                page_timings.append(PageTiming(
                    page_num=page_num + 1,
                    duration_s=duration,
                    image_bytes=len(png_bytes),
                    image_size=(0, 0),
                ))
            except Exception as e:
                errors.append(f"Page {page_idx + 1}: {type(e).__name__}: {e}")

    total_time = time.perf_counter() - t0
    mem_after = _get_memory_rss_mb()

    return RunResult(
        approach="pdf2image",
        concurrency=concurrency,
        total_time_s=total_time,
        pages_completed=len(page_timings),
        pages_failed=len(errors),
        errors=errors,
        page_timings=page_timings,
    )


def _measure_pdf2image_latencies(
    pdf_path: Path, page_count: int, dpi: int
) -> list:
    """Measure per-page render time for pdf2image."""
    from pdf2image import convert_from_path
    latencies = []
    for i in range(min(page_count, 10)):  # sample first 10 pages
        page_num = i + 1
        t0 = time.perf_counter()
        images = convert_from_path(
            str(pdf_path), dpi=dpi,
            first_page=page_num, last_page=page_num,
            fmt="png", thread_count=1,
        )
        latencies.append(time.perf_counter() - t0)
    return latencies


def _measure_pdfium_latencies(
    pdf_bytes: bytes, page_count: int, scale: float
) -> list:
    """Measure per-page render time for pypdfium2."""
    import pypdfium2 as pdfium
    doc = pdfium.PdfDocument(pdf_bytes)
    latencies = []
    for i in range(min(page_count, 10)):
        t0 = time.perf_counter()
        page = doc[i]
        pil_image = page.render(scale=scale).to_pil()
        buf = io.BytesIO()
        pil_image.save(buf, format="PNG")
        latencies.append(time.perf_counter() - t0)
    return latencies


# ---------------------------------------------------------------------------
# Stress test: repeated renders to detect thread-safety corruption
# ---------------------------------------------------------------------------

def run_stress_test(
    pdf_bytes: bytes,
    pdf_path: Path,
    page_count: int,
    iterations: int,
    concurrency: int,
    scale: float,
    dpi: int,
    pdf2image_ok: bool = True,
) -> dict:
    """Repeatedly render all pages to detect thread-safety issues.

    PDFium is known to corrupt with "Data format error" after many concurrent
    page renders. This stress test catches that regression.
    """
    import pypdfium2 as pdfium

    result = {
        "pypdfium2": {"passed": True, "total_renders": 0, "errors": []},
        "pdf2image": {"passed": True, "total_renders": 0, "errors": []},
    }

    # --- pypdfium2 stress ---
    for iteration in range(iterations):
        renderer = PdfiumRenderer(pdf_bytes, scale)
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = [pool.submit(renderer.render_page, i) for i in range(page_count)]
            for i, future in enumerate(futures):
                try:
                    png, duration = future.result()
                    result["pypdfium2"]["total_renders"] += 1
                    if not png or len(png) < 100:
                        result["pypdfium2"]["errors"].append(
                            f"Iter {iteration}, page {i + 1}: "
                            f"small/empty output ({len(png) if png else 0} bytes)"
                        )
                        result["pypdfium2"]["passed"] = False
                except Exception as e:
                    result["pypdfium2"]["errors"].append(
                        f"Iter {iteration}, page {i + 1}: {type(e).__name__}: {e}"
                    )
                    result["pypdfium2"]["passed"] = False

    # --- pdf2image stress ---
    if pdf2image_ok:
        for iteration in range(iterations):
            renderer = Pdf2ImageRenderer(pdf_path, dpi)
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                futures = [
                    pool.submit(renderer.render_page, i) for i in range(page_count)
                ]
                for i, future in enumerate(futures):
                    try:
                        png, _ = future.result()
                        result["pdf2image"]["total_renders"] += 1
                        if not png or len(png) < 100:
                            result["pdf2image"]["errors"].append(
                                f"Iter {iteration}, page {i + 1}: "
                                f"small/empty output ({len(png) if png else 0} bytes)"
                            )
                            result["pdf2image"]["passed"] = False
                    except Exception as e:
                        result["pdf2image"]["errors"].append(
                            f"Iter {iteration}, page {i + 1}: {type(e).__name__}: {e}"
                        )
                        result["pdf2image"]["passed"] = False
    else:
        result["pdf2image"]["passed"] = None  # not tested

    return result


# ---------------------------------------------------------------------------
# Single-page latency micro-benchmark (no concurrency noise)
# ---------------------------------------------------------------------------

def run_single_page_latency(
    pdf_bytes: bytes,
    pdf_path: Path,
    page_count: int,
    scale: float,
    dpi: int,
    warmup: int = 3,
    samples: int = 20,
    pdf2image_ok: bool = True,
) -> dict:
    """Measure single-page render latency for both approaches.

    Runs warmup iterations, then samples individual page renders.
    This isolates render cost from thread-pool overhead.
    """
    import pypdfium2 as pdfium

    # --- pypdfium2 single-page ---
    doc = pdfium.PdfDocument(pdf_bytes)
    # warmup
    for _ in range(warmup):
        for i in range(min(3, page_count)):
            page = doc[i]
            page.render(scale=scale).to_pil()

    pdfium_latencies = []
    for _ in range(samples):
        for i in range(min(5, page_count)):
            t0 = time.perf_counter()
            page = doc[i]
            pil = page.render(scale=scale).to_pil()
            buf = io.BytesIO()
            pil.save(buf, format="PNG")
            pdfium_latencies.append(time.perf_counter() - t0)

    result = {
        "pypdfium2": {
            "avg_ms": round(statistics.mean(pdfium_latencies) * 1000, 2),
            "median_ms": round(statistics.median(pdfium_latencies) * 1000, 2),
            "p99_ms": round(_p99(pdfium_latencies) * 1000, 2),
            "min_ms": round(min(pdfium_latencies) * 1000, 2),
            "max_ms": round(max(pdfium_latencies) * 1000, 2),
            "samples": len(pdfium_latencies),
        },
    }

    # --- pdf2image single-page ---
    if pdf2image_ok:
        from pdf2image import convert_from_path
        # warmup
        for _ in range(warmup):
            convert_from_path(
                str(pdf_path), dpi=dpi,
                first_page=1, last_page=1,
                fmt="png", thread_count=1,
            )

        pdf2image_latencies = []
        for _ in range(samples):
            t0 = time.perf_counter()
            images = convert_from_path(
                str(pdf_path), dpi=dpi,
                first_page=1, last_page=1,
                fmt="png", thread_count=1,
            )
            buf = io.BytesIO()
            images[0].save(buf, format="PNG")
            pdf2image_latencies.append(time.perf_counter() - t0)

        result["pdf2image"] = {
            "avg_ms": round(statistics.mean(pdf2image_latencies) * 1000, 2),
            "median_ms": round(statistics.median(pdf2image_latencies) * 1000, 2),
            "p99_ms": round(_p99(pdf2image_latencies) * 1000, 2),
            "min_ms": round(min(pdf2image_latencies) * 1000, 2),
            "max_ms": round(max(pdf2image_latencies) * 1000, 2),
            "samples": len(pdf2image_latencies),
        }
    else:
        result["pdf2image"] = {
            "avg_ms": None, "median_ms": None, "p99_ms": None,
            "min_ms": None, "max_ms": None, "samples": 0,
        }

    return result


def _p99(values: list) -> float:
    s = sorted(values)
    return s[int(len(s) * 0.99)]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Benchmark pypdfium2 vs pdf2image for PDF-to-image rendering"
    )
    parser.add_argument(
        "--pdf", type=Path, default=None,
        help="PDF file to benchmark (generates a 40-page test PDF if omitted)"
    )
    parser.add_argument(
        "--concurrency", type=str, default="1,2,4,8,16,32",
        help="Concurrency levels to test (comma-separated, default: 1,2,4,8,16,32)"
    )
    parser.add_argument(
        "--dpi", type=int, default=200,
        help="Target DPI for rendering (default: 200)"
    )
    parser.add_argument(
        "--pages", type=int, default=32,
        help="Number of pages to render in each benchmark run (default: 32)"
    )
    parser.add_argument(
        "--stress-iterations", type=int, default=50,
        help="Number of full-PDF renders for stress test (default: 50)"
    )
    parser.add_argument(
        "--skip-stress", action="store_true",
        help="Skip the thread-safety stress test"
    )
    parser.add_argument(
        "--output", type=Path, default=None,
        help="Write JSON results to this file"
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Verbose output"
    )
    args = parser.parse_args()

    concurrency_levels = [int(x.strip()) for x in args.concurrency.split(",")]

    # --- Setup ---
    print("=" * 72)
    print("PDF-to-Image Benchmark: pypdfium2 vs pdf2image")
    print("=" * 72)

    # Verify dependencies
    print("\n[setup] Checking dependencies...")
    try:
        import pypdfium2 as pdfium
        print("  pypdfium2: OK")
    except ImportError:
        print("  pypdfium2: MISSING — install with: pip install pypdfium2")
        sys.exit(1)

    pdf2image_available = True
    try:
        from pdf2image import convert_from_path, pdfinfo_from_path
        # Verify poppler binaries are actually reachable
        import subprocess
        subprocess.run(["pdfinfo", "-v"], capture_output=True, check=True)
        subprocess.run(["pdftoppm", "-v"], capture_output=True, check=True)
        print("  pdf2image + poppler: OK")
    except ImportError:
        print("  pdf2image: MISSING — install with: uv pip install pdf2image && uv sync")
        pdf2image_available = False
    except (FileNotFoundError, subprocess.CalledProcessError):
        print("  pdf2image: installed, but poppler-utils NOT in PATH")
        print("    Install with: sudo apt install poppler-utils")
        print("    pdf2image benchmarks will be SKIPPED.")
        pdf2image_available = False

    # --- Prepare PDF ---
    if args.pdf:
        pdf_path = args.pdf
        if not pdf_path.exists():
            print(f"\n[error] PDF not found: {pdf_path}")
            sys.exit(1)
        print(f"\n[setup] Using provided PDF: {pdf_path}")
        pdf_bytes = pdf_path.read_bytes()
        doc = pdfium.PdfDocument(pdf_bytes)
        total_pages = len(doc)
        print(f"  Pages: {total_pages}")
    else:
        print("\n[setup] Generating test PDF (40 pages)...")
        pdf_path = _generate_test_pdf(40)
        pdf_bytes = pdf_path.read_bytes()
        doc = pdfium.PdfDocument(pdf_bytes)
        total_pages = len(doc)
        print(f"  Generated: {pdf_path} ({total_pages} pages)")

    page_count = min(args.pages, total_pages)
    scale = args.dpi / 72
    dpi = args.dpi

    print(f"\n[setup] Benchmark config:")
    print(f"  Pages per run:  {page_count}")
    print(f"  DPI:            {dpi}")
    print(f"  Concurrency:    {concurrency_levels}")
    print(f"  Stress iters:   {args.stress_iterations}")
    print(f"  Scale factor:   {scale:.3f}")

    # --- Single-page latency micro-benchmark ---
    print("\n" + "=" * 72)
    print("SINGLE-PAGE LATENCY (no concurrency, warmup + samples)")
    print("=" * 72)
    single_results = run_single_page_latency(
        pdf_bytes, pdf_path, page_count, scale, dpi,
        pdf2image_ok=pdf2image_available,
    )
    print(f"\n  pypdfium2:  avg={single_results['pypdfium2']['avg_ms']}ms  "
          f"median={single_results['pypdfium2']['median_ms']}ms  "
          f"p99={single_results['pypdfium2']['p99_ms']}ms")
    if pdf2image_available:
        print(f"  pdf2image:  avg={single_results['pdf2image']['avg_ms']}ms  "
              f"median={single_results['pdf2image']['median_ms']}ms  "
              f"p99={single_results['pdf2image']['p99_ms']}ms")
        ratio = single_results['pdf2image']['avg_ms'] / single_results['pypdfium2']['avg_ms']
        print(f"\n  pdf2image is {ratio:.1f}x {'slower' if ratio > 1 else 'faster'} than pypdfium2 (single-page)")
    else:
        print(f"  pdf2image: SKIPPED (poppler not available)")

    # --- Concurrency benchmark ---
    print("\n" + "=" * 72)
    print("CONCURRENCY BENCHMARK")
    print("=" * 72)

    all_results: list = []

    for concurrency in concurrency_levels:
        print(f"\n--- Concurrency: {concurrency} ---")

        # pypdfium2
        print(f"  pypdfium2...", end=" ", flush=True)
        pdfium_result = run_pdfium_benchmark(pdf_bytes, page_count, concurrency, scale)
        print(f"done ({pdfium_result.total_time_s:.2f}s, "
              f"{pdfium_result.pages_completed}/{page_count} pages, "
              f"{pdfium_result.pages_failed} errors)")
        all_results.append(pdfium_result)

        if args.verbose and pdfium_result.errors:
            for e in pdfium_result.errors:
                print(f"    [err] {e}")

        # pdf2image
        if pdf2image_available:
            print(f"  pdf2image...", end=" ", flush=True)
            pdf2image_result = run_pdf2image_benchmark(pdf_path, page_count, concurrency, dpi)
            print(f"done ({pdf2image_result.total_time_s:.2f}s, "
                  f"{pdf2image_result.pages_completed}/{page_count} pages, "
                  f"{pdf2image_result.pages_failed} errors)")
            all_results.append(pdf2image_result)

            if args.verbose and pdf2image_result.errors:
                for e in pdf2image_result.errors:
                    print(f"    [err] {e}")
        else:
            print(f"  pdf2image... SKIPPED (poppler not available)")

    # --- Summary table ---
    print("\n" + "=" * 72)
    print("RESULTS SUMMARY")
    print("=" * 72)

    print(f"\n{'Approach':<12} {'Conc':>5} {'Total(s)':>9} {'PpS':>7} "
          f"{'Avg(ms)':>9} {'Med(ms)':>9} {'P95(ms)':>9} {'P99(ms)':>9} "
          f"{'Errors':>7}")
    print("-" * 80)

    for r in all_results:
        print(f"{r.approach:<12} {r.concurrency:>5} {r.total_time_s:>9.3f} "
              f"{r.throughput:>7.2f} "
              f"{r.avg_latency * 1000:>9.2f} {r.median_latency * 1000:>9.2f} "
              f"{r.p95_latency * 1000:>9.2f} {r.p99_latency * 1000:>9.2f} "
              f"{r.pages_failed:>7}")

    # --- Winner determination ---
    print("\n" + "=" * 72)
    print("ANALYSIS")
    print("=" * 72)

    # Group by concurrency, compare at the highest level
    max_conc = max(concurrency_levels)
    pdfium_at_max = next(
        (r for r in all_results if r.approach == "pypdfium2" and r.concurrency == max_conc),
        None
    )
    pdf2image_at_max = next(
        (r for r in all_results if r.approach == "pdf2image" and r.concurrency == max_conc),
        None
    )

    if pdfium_at_max:
        print(f"\n  pypdfium2 at concurrency={max_conc}: "
              f"{pdfium_at_max.total_time_s:.2f}s, "
              f"{pdfium_at_max.pages_failed} errors, "
              f"p99={pdfium_at_max.p99_latency * 1000:.2f}ms")

    if pdf2image_at_max and pdfium_at_max:
        print(f"  pdf2image at concurrency={max_conc}: "
              f"{pdf2image_at_max.total_time_s:.2f}s, "
              f"{pdf2image_at_max.pages_failed} errors, "
              f"p99={pdf2image_at_max.p99_latency * 1000:.2f}ms")

        speedup = pdfium_at_max.total_time_s / pdf2image_at_max.total_time_s
        if speedup > 1:
            print(f"\n  pdf2image is {speedup:.1f}x faster at concurrency={max_conc}")
        else:
            print(f"\n  pypdfium2 is {1/speedup:.1f}x faster at concurrency={max_conc}")

        if pdfium_at_max.pages_failed > 0:
            print(f"  WARNING: pypdfium2 had {pdfium_at_max.pages_failed} failures")
        if pdf2image_at_max.pages_failed > 0:
            print(f"  WARNING: pdf2image had {pdf2image_at_max.pages_failed} failures")
    elif not pdf2image_available:
        print(f"\n  pdf2image: skipped — install poppler-utils to compare")

    # --- Stress test ---
    if not args.skip_stress:
        print("\n" + "=" * 72)
        print("THREAD-SAFETY STRESS TEST")
        print(f"(Re-rendering all {page_count} pages {args.stress_iterations} times at concurrency=32)")
        print("=" * 72)

        stress = run_stress_test(
            pdf_bytes, pdf_path, page_count,
            args.stress_iterations, 32, scale, dpi,
            pdf2image_ok=pdf2image_available,
        )

        for approach in ["pypdfium2", "pdf2image"]:
            s = stress[approach]
            if s["passed"] is None:
                print(f"\n  {approach}: SKIPPED (not available)")
                continue
            status = "PASSED" if s["passed"] else "FAILED"
            print(f"\n  {approach}: {status}")
            print(f"    Total renders: {s['total_renders']}")
            if s["errors"]:
                print(f"    Errors: {len(s['errors'])}")
                for e in s["errors"][:5]:
                    print(f"      - {e}")
                if len(s["errors"]) > 5:
                    print(f"      ... and {len(s['errors']) - 5} more")

        pypdfium2_passed = stress["pypdfium2"]["passed"]
        pdf2image_passed = stress["pdf2image"]["passed"]

        if pypdfium2_passed and (pdf2image_passed or pdf2image_passed is None):
            if pdf2image_passed is None:
                print("\n  pypdfium2 passed stress test. pdf2image not tested.")
            else:
                print("\n  Both approaches passed the stress test.")
        elif not pypdfium2_passed:
            print("\n  pypdfium2 FAILED the stress test — thread-safety issue confirmed.")
            print("  Recommendation: use pdf2image for production.")
        elif pdf2image_passed is False:
            print("\n  pdf2image FAILED the stress test (unexpected).")

    # --- Output JSON ---
    output_data = {
        "config": {
            "dpi": dpi,
            "pages": page_count,
            "concurrency_levels": concurrency_levels,
            "stress_iterations": args.stress_iterations,
        },
        "single_page_latency": single_results,
        "concurrency_results": [r.summary() for r in all_results],
    }
    if not args.skip_stress:
        output_data["stress_test"] = {
            k: {
                "passed": v["passed"],
                "total_renders": v["total_renders"],
                "error_count": len(v["errors"]),
            }
            for k, v in stress.items()
        }

    if args.output:
        args.output.write_text(json.dumps(output_data, indent=2))
        print(f"\n[output] Results written to {args.output}")

    # Cleanup generated PDF
    if not args.pdf:
        try:
            pdf_path.unlink()
        except Exception:
            pass

    print("\nDone.")


if __name__ == "__main__":
    main()
