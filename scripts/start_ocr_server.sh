#!/usr/bin/env bash
#
# start_ocr_server.sh — Start the LightOnOCR vLLM server
#
# Starts a persistent vLLM OpenAI-compatible API server for
# lightonai/LightOnOCR-2-1B-ocr-soup, as specified in RFC_ocr_pipeline.md.
#
# Usage:
#   ./scripts/start_ocr_server.sh              # default port 8011
#   ./scripts/start_ocr_server.sh --port 8000  # custom port
#
# The model downloads from HuggingFace on first run (~2-4 GB).
# Requires: vLLM installed in the project .venv, CUDA GPU with 8GB+ VRAM.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
VENV_PYTHON="$PROJECT_DIR/.venv/bin/python"
VENV_VLLM="$PROJECT_DIR/.venv/bin/vllm"

# ---- defaults (from RFC) ----
MODEL="lightonai/LightOnOCR-2-1B-ocr-soup"
HOST="0.0.0.0"
PORT=8011
GPU_MEM_UTIL=0.85
MAX_MODEL_LEN=10000
DTYPE="bfloat16"
LIMIT_MM_PER_PROMPT='{"image": 1}'
MM_PROCESSOR_CACHE_GB=0
PREFIX_CACHING="--no-enable-prefix-caching"

# ---- parse args ----
while [[ $# -gt 0 ]]; do
    case "$1" in
        --port)       PORT="$2"; shift 2 ;;
        --host)       HOST="$2"; shift 2 ;;
        --model)      MODEL="$2"; shift 2 ;;
        --gpu-mem)    GPU_MEM_UTIL="$2"; shift 2 ;;
        --max-len)    MAX_MODEL_LEN="$2"; shift 2 ;;
        --dtype)      DTYPE="$2"; shift 2 ;;
        --help|-h)
            echo "Usage: $0 [--port PORT] [--host HOST] [--model MODEL]"
            echo ""
            echo "Starts LightOnOCR vLLM server with defaults from RFC_ocr_pipeline.md."
            echo ""
            echo "Options:"
            echo "  --port PORT        Server port (default: 8011)"
            echo "  --host HOST        Bind address (default: 0.0.0.0)"
            echo "  --model MODEL      HuggingFace model ID or path"
            echo "  --gpu-mem FRAC     GPU memory utilization (default: 0.85)"
            echo "  --max-len TOKENS   Max model context length (default: 10000)"
            echo "  --dtype DTYPE      Model dtype: bfloat16, float16, auto (default: bfloat16)"
            echo ""
            echo "Endpoint:  http://$HOST:$PORT/v1/chat/completions"
            echo "Docs:      http://$HOST:$PORT/docs"
            exit 0
            ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

# ---- preflight checks ----
if [ ! -f "$VENV_VLLM" ]; then
    echo "ERROR: vLLM not found at $VENV_VLLM"
    echo "Install it: cd $PROJECT_DIR && uv pip install vllm"
    exit 1
fi

if ! nvidia-smi &>/dev/null && ! nvidia-smi.exe &>/dev/null; then
    echo "WARNING: nvidia-smi not found — GPU may not be available"
fi

if lsof -i ":$PORT" &>/dev/null 2>&1; then
    echo "ERROR: Port $PORT is already in use"
    echo "  lsof -i :$PORT"
    exit 1
fi

# ---- start server ----
echo "================================================"
echo " LightOnOCR vLLM Server"
echo "================================================"
echo " Model:      $MODEL"
echo " Endpoint:   http://$HOST:$PORT/v1/chat/completions"
echo " Docs:       http://$HOST:$PORT/docs"
echo " GPU mem:    $GPU_MEM_UTIL"
echo " Max len:    $MAX_MODEL_LEN"
echo " Dtype:      $DTYPE"
echo "================================================"
echo ""
echo "First run will download the model from HuggingFace (~2-4 GB)..."
echo ""

"$VENV_VLLM" serve "$MODEL" \
    --host "$HOST" \
    --port "$PORT" \
    --gpu-memory-utilization "$GPU_MEM_UTIL" \
    --max-model-len "$MAX_MODEL_LEN" \
    --dtype "$DTYPE" \
    --limit-mm-per-prompt "$LIMIT_MM_PER_PROMPT" \
    --mm-processor-cache-gb "$MM_PROCESSOR_CACHE_GB" \
    "$PREFIX_CACHING"
