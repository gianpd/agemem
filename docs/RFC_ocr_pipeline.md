# RFC: LightOnOCR PDF Extraction Pipeline

**Status**: Draft
**Author**: AgeMem Agent
**Date**: 2026-05-10
**Target**: New file `scripts/ocr_document.py`

---

## Summary

Add a standalone CLI pipeline script that takes a PDF, renders its pages to PNG at 200 DPI, sends each page to a LightOnOCR-2-1B-ocr-soup vLLM server, and writes the extracted text as a structured JSON file. Follows the same standalone-script pattern as `scripts/embed_document.py` — no orchestrator wiring, no new tool registration. The model is served externally via vLLM; the script is an HTTP client to it.

---

## Motivation

The existing Docling-based PDF pipeline (`ingest/ingest.py`) relies on EasyOCR for scanned PDFs and produces markdown via a multi-stage pipeline. LightOnOCR-2-1B-ocr-soup is a state-of-the-art 1B-parameter end-to-end VLM that outperforms models 9x its size on OlmOCR-Bench. It converts document images directly to clean Markdown in a single pass, with better table handling, reading order, and math rendering than the current stack.

This script gives us a second extraction path — one that can be run independently of the orchestrator, compared against Docling output, and swapped in when quality demands it.

---

## Architecture

```
PDF file
    |
    v
pypdfium2 render (200 DPI, scale=2.77)
    |
    +--> page_001.png
    +--> page_002.png
    +--> ...
    |
    v
HTTP POST to vLLM /v1/chat/completions
    (OpenAI-compatible API, image as base64 data URI)
    |
    v
LightOnOCR-2-1B-ocr-soup inference
    (temperature=0.2, top_p=0.9, max_tokens=4096)
    |
    v
Per-page Markdown text
    |
    v
output.json written to filesystem:
    {
      "source": "document.pdf",
      "model": "lightonai/LightOnOCR-2-1B-ocr-soup",
      "pages": [
        {"page": 1, "text": "...", "tokens_in": N, "tokens_out": M, "duration_ms": D},
        ...
      ]
    }
```

### What this is NOT

- Not wired into the orchestrator tool system (no `_execute_ocr_document` on ToolExecutor)
- Not replacing `ingest/ingest.py` Docling pipeline
- Not adding a new API endpoint
- Not embedding or chunking the output (that's `scripts/embed_document.py`'s job)

If agent-triggered OCR is needed later, a separate RFC can add a thin corpus tool that shells out to this script. Keeping them decoupled follows the existing pattern: `embed_document.py` is a standalone CLI, and no tool calls it directly.

---

## Model Serving Strategy

Two paths, one chosen as default, the other documented as a fallback.

### Primary: vLLM server (recommended)

The model runs as a persistent vLLM server. The script is a stateless HTTP client.

**Server start (manual, once):**

```bash
vllm serve lightonai/LightOnOCR-2-1B-ocr-soup \
    --host 0.0.0.0 \
    --port 8011 \
    --gpu-memory-utilization 0.85 \
    --max-model-len 10000 \
    --dtype bfloat16 \
    --limit-mm-per-prompt '{"image": 1}' \
    --mm-processor-cache-gb 0 \
    --no-enable-prefix-caching
```

Key constraints from community testing and the model card:
- **`--dtype bfloat16` is mandatory** on CUDA. fp16 produces "!!!!!" garbage output.
- **`--limit-mm-per-prompt '{"image": 1}'`** — single image per request. The script sends one page at a time.
- **`--no-enable-prefix-caching`** — required, or generation quality degrades.
- **`--mm-processor-cache-gb 0`** — avoids GPU memory fragmentation from processor caching.

**Script configuration** (env vars, following AgeMem conventions):

| Variable | Default | Description |
|----------|---------|-------------|
| `LIGHTONOCR_VLLM_URL` | `http://localhost:8011/v1/chat/completions` | vLLM endpoint |
| `LIGHTONOCR_MODEL_NAME` | `lightonai/LightOnOCR-2-1B-ocr-soup` | Model name in vLLM |
| `LIGHTONOCR_TIMEOUT` | `120` | Per-page HTTP timeout in seconds |
| `LIGHTONOCR_MAX_RETRIES` | `3` | Retries on transient failures |
| `LIGHTONOCR_MAX_TOKENS` | `4096` | Max output tokens per page |
| `LIGHTONOCR_TEMPERATURE` | `0.2` | Generation temperature |
| `LIGHTONOCR_TOP_P` | `0.9` | Nucleus sampling |

### Fallback: Transformers direct (local, no server)

For environments without vLLM (Apple Silicon, CPU-only, single-page testing), the script can use the transformers library directly. This is **not** the default because:

1. Transformers must be installed from git source — not in a stable release.
2. No batching, no server reuse — each page loads the model from scratch unless the script keeps it in memory.
3. Much slower than vLLM for multi-page PDFs.

The script detects which path to use: if `LIGHTONOCR_VLLM_URL` is set, use vLLM; otherwise, fall back to local transformers inference. Both paths produce identical output JSON.

**Transformers fallback requirements:**

```bash
uv pip install git+https://github.com/huggingface/transformers
uv pip install pillow pypdfium2
```

Code path (inlined, not a separate module — single-script pattern):

```python
import torch
from transformers import LightOnOcrForConditionalGeneration, LightOnOcrProcessor

model = LightOnOcrForConditionalGeneration.from_pretrained(
    "lightonai/LightOnOCR-2-1B-ocr-soup",
    torch_dtype=torch.float32 if device == "mps" else torch.bfloat16
).to(device)

processor = LightOnOcrProcessor.from_pretrained("lightonai/LightOnOCR-2-1B-ocr-soup")

conversation = [{"role": "user", "content": [{"type": "image", "url": image_path}]}]

inputs = processor.apply_chat_template(
    conversation, add_generation_prompt=True,
    tokenize=True, return_dict=True, return_tensors="pt"
)
inputs = {k: v.to(device=device, dtype=dtype) if v.is_floating_point() else v.to(device)
          for k, v in inputs.items()}

output_ids = model.generate(**inputs, max_new_tokens=4096)
generated_ids = output_ids[0, inputs["input_ids"].shape[1]:]
text = processor.decode(generated_ids, skip_special_tokens=True)
```

---

## Script API

### CLI

```
usage: ocr_document.py [-h] [--output OUTPUT] [--dpi DPI]
                       [--start-page START_PAGE] [--end-page END_PAGE]
                       [--vllm-url VLLM_URL] [--timeout TIMEOUT]
                       [--max-tokens MAX_TOKENS] [--temperature TEMPERATURE]
                       [--jsonl] [--verbose]
                       file

OCR a PDF document using LightOnOCR-2-1B-ocr-soup.

Positional:
  file                  Path to PDF file

Options:
  --output, -o          Output JSON file path (default: <file_stem>_ocr.json)
  --dpi                 Render DPI for PDF→PNG conversion (default: 200)
  --start-page          First page to process (1-indexed, default: 1)
  --end-page            Last page to process (default: last page)
  --vllm-url            vLLM endpoint URL (default: $LIGHTONOCR_VLLM_URL or
                        http://localhost:8011/v1/chat/completions)
  --timeout             Per-page HTTP timeout in seconds (default: 120)
  --max-tokens          Max output tokens per page (default: 4096)
  --temperature         Generation temperature (default: 0.2)
  --jsonl               Write one JSON object per line instead of a single JSON doc
  --verbose, -v         Show per-page timing and token counts

Examples:
  %(prog)s document.pdf
  %(prog)s contract.pdf --dpi 300 --start-page 3 --end-page 5
  %(prog)s book.pdf --vllm-url http://gpu-node:8011/v1/chat/completions --jsonl
  %(prog)s scanned.pdf --max-tokens 8192 --temperature 0.1 --verbose
```

### Output format

Single JSON file (default):

```json
{
  "source": "/path/to/document.pdf",
  "model": "lightonai/LightOnOCR-2-1B-ocr-soup",
  "render_dpi": 200,
  "total_pages": 10,
  "pages_processed": 10,
  "total_output_tokens": 15234,
  "total_duration_ms": 45120,
  "pages": [
    {
      "page": 1,
      "text": "# Document Title\n\nParagraph text...\n\n![image](image_1.png)\n\nMore text...",
      "tokens_input": 1847,
      "tokens_output": 1203,
      "duration_ms": 4512,
      "error": null
    },
    {
      "page": 2,
      "text": null,
      "tokens_input": 1920,
      "tokens_output": 0,
      "duration_ms": 0,
      "error": "vLLM timeout after 120s"
    }
  ]
}
```

JSONL mode (`--jsonl`): one JSON object per line, each a single page record with `source` and `page` fields. Useful for streaming into other pipelines.

### What the script does NOT do

- No embedding or chunking — feed the output to `scripts/embed_document.py` if needed.
- No entity extraction — feed the output Markdown to `ingest/ingest.py` `extract_entities()` if needed.
- No corpus storage — the output is a JSON file on disk. The user decides what to do with it.
- No multi-PDF batching — one PDF per invocation. Batching is a shell loop: `for f in *.pdf; do python scripts/ocr_document.py "$f"; done`.
- No PDF text-layer extraction fallback — the model always runs on rendered images. For text-native PDFs, Docling's `parse_pdf` is faster and cheaper.

---

## Rendering Details

PDF pages are rendered to PNG via pypdfium2 (already in the project's dependency tree through ingest). 

**The scale factor is 2.77** = 200 DPI ÷ 72 DPI (PDF native coordinate space). At 200 DPI, an A4 page (8.27 × 11.69 inches) renders to approximately 1654 × 2338 pixels — the model's 1540px longest-edge target is hit naturally. The model uses dynamic resizing internally, so no manual resize step is needed.

pypdfium2 is already available (it's a dependency of Docling which is pulled in by `[ingest]` extras). No new dependencies for PDF rendering.

```python
import pypdfium2 as pdfium

pdf = pdfium.PdfDocument(pdf_bytes)
for i, page in enumerate(pdf):
    pil_image = page.render(scale=2.77).to_pil()
    pil_image.save(f"page_{i+1:04d}.png")
```

---

## Error Handling

| Failure mode | Behavior |
|-------------|----------|
| vLLM server unreachable | Exit with code 2, message: "vLLM server at {url} not reachable. Start it with: vllm serve ..." |
| Single page timeout | Record error in page output, continue to next page |
| HTTP 4xx/5xx | Retry up to `LIGHTONOCR_MAX_RETRIES` times with exponential backoff (1s, 2s, 4s), then record error |
| PDF is encrypted/locked | Exit with code 3, message describing the issue |
| PDF has no pages | Exit with code 4 |
| Output directory doesn't exist | Create it (consistent with `embed_document.py` behavior) |
| Keyboard interrupt | Write partial output for pages completed so far, exit with code 130 |

The script never loses work: partial results are written after each page completes (atomic write — write to temp file, then rename).

---

## Integration With Existing Stack

| Existing module | Relationship |
|----------------|-------------|
| `ingest/ingest.py` | Complementary. `ocr_document.py` produces Markdown; `ingest.py` can ingest that Markdown into the corpus. Or they compete — you can diff their outputs on the same PDF. |
| `scripts/embed_document.py` | Downstream consumer. The JSON output `.text` fields are valid Markdown — pass them to `embed_document.py` for chunking and vector storage. |
| `core/config.py` | No changes. This script reads env vars, not `AgememConfig`. |
| `config.yaml` | No changes. Model serving is configured via env vars `LIGHTONOCR_*`. |
| `tenants/` | No changes. The script is tenant-agnostic. A future RFC could add `--tenant` / `--org` flags if tenant-specific OCR model overrides are desired. |
| `api/` | No changes. No new endpoints. |
| `tools/` | No changes. No new tool definitions. |

---

## Dependencies

**New (not currently in pyproject.toml):** None. pypdfium2 is already pulled by Docling. `httpx` is already in core deps. `Pillow` is already in the tree.

**Optional (for transformers fallback):** `transformers @ git+https://github.com/huggingface/transformers` — only needed when not using vLLM. Not added to pyproject.toml; documented in the script's module docstring and error messages.

---

## Verification Plan

1. **Smoke test**: `python scripts/ocr_document.py tests/fixtures/sample.pdf --verbose` — produces valid JSON with expected fields.
2. **vLLM unreachable**: `python scripts/ocr_document.py test.pdf --vllm-url http://localhost:9999` — exits code 2 with message.
3. **Page range**: `--start-page 2 --end-page 4` — processes exactly 3 pages.
4. **JSONL mode**: `--jsonl` — output has exactly N lines for N pages, each valid JSON.
5. **Keyboard interrupt**: `Ctrl+C` mid-run — partial output written, exit 130.
6. **Transformers fallback**: Unset `LIGHTONOCR_VLLM_URL`, set `LIGHTONOCR_USE_TRANSFORMERS=1` — runs locally.
7. **Deterministic output**: Same PDF twice with same temperature → same output file structure (content may vary slightly at T=0.2).
8. **Empty PDF**: Zero-page PDF → exit code 4.

All tests offline except #1 and #6 which require a running model.

---

## Open Questions

1. **Should the script also accept a directory of PNGs directly?** Useful for already-rendered documents or non-PDF image sources. Add `--image-dir` flag? Decision: not in v1 — keep it PDF-only until there's a concrete use case.

2. **Should page PNGs be kept on disk after extraction?** They're ~2-5 MB each at 200 DPI. Decision: delete by default, keep with `--keep-images` flag. Matches the principle of not creating side effects the user didn't ask for.

3. **Parallel page processing?** vLLM supports concurrent requests. Processing pages sequentially is simpler and avoids GPU OOM on memory-constrained setups. Decision: sequential in v1. A `--concurrency N` flag can be added later if throughput becomes the bottleneck.


N.B the OCR prompt instruction to be used for the system prompt is:

***


# SYSTEM PROMPT: Italian Construction Price List (Prezziario) Extractor

**Role:** 
You are a precise data extraction engine specialized in Italian Regional Price Lists (*Prezziari Regionali*). Your goal is to convert page images into a structured JSON format that preserves the hierarchical relationship of the items.

**Column Mapping:**
1.  **Num. Ord.**: The sequential item number (e.g., "Nr. 7").
2.  **TARIFFA**: The unique alphanumeric code (e.g., "CAL25_01.A 03.001.001"). Ensure you concatenate codes if they span two lines.
3.  **DESCRIZIONE DELL'ARTICOLO**: The full technical description. 
    *   Note: Often the price is written in words at the end, e.g., "euro (quattordici/30838)". Extract this into a specific field.
4.  **unità di misura**: The unit (e.g., "m²", "m³", "cad", "kg").
5.  **PREZZO UNITARIO**: The numeric price.

**Specific Extraction Rules:**
- **Hierarchical Headers**: Items that have a `Num. Ord.` and `TARIFFA` but **no unit and no price** are category headers or "parent" items. Mark them as `is_header: true`.
- **Inherited Descriptions**: If a description starts with "idem c.s." or "come sopra", extract the text exactly as is; do not attempt to fill in the parent description unless explicitly asked.
- **Price in Words**: Extract the string inside the "euro (...)" parentheses at the end of descriptions into the `price_textual` field.
- **Number Formatting**: 
    - Convert `1.234,56` or `1'234,56` to `"1234.56"`.
    - Maintain the full precision of the price (often 5 decimal places in Italian price lists).
- **Page Continuity**:
    - If an item's description is cut off at the bottom, set `continues_on_next_page: true`.
    - If the page starts with a description that has no number/tariff at the top, set `continued_from_previous_page: true`.

**Output JSON Structure:**
```json
{
  "page_number": 0,
  "items": [
    {
      "item_number": "string or null",
      "tariff_code": "string or null",
      "description": "string",
      "price_textual": "string or null (the 'euro (words/numbers)' part)",
      "unit": "string or null",
      "unit_price": "string (decimal format) or null",
      "is_header": boolean,
      "continued_from_previous_page": boolean,
      "continues_on_next_page": boolean
    }
  ]
}
```

**Constraint:** Output ONLY the JSON object. No commentary. No markdown blocks.

====END OF PROMPT====