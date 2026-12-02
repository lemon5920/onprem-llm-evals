#!/usr/bin/env bash
# Start the reranker server (POST /v1/rerank) with Infinity on an NVIDIA GPU in
# the foreground, after downloading the weights at a pinned revision and
# writing a server manifest. The CUDA counterpart of scripts/serve-reranker.sh.
#
# Usage: scripts/serve-reranker-cuda.sh [--model ID] [--revision SHA] [--host HOST]
#                                       [--port N] [--dtype float16|float32]
#                                       [--batch-size N] [--memory-fraction F]
#                                       [--manifest PATH]
set -euo pipefail

MODEL="BAAI/bge-reranker-v2-m3"
# The revision scripts/serve-reranker.sh pins: main of BAAI/bge-reranker-v2-m3 on 2026-12-02.
REVISION="953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
HOST="127.0.0.1"
PORT="8002"
# float16 and batch size 32, as on the Mac.
DTYPE="float16"
BATCH_SIZE="32"
# Share of the GPU's memory Torch may allocate in this server. Infinity has no
# flag for it; scripts/torch-memory-fraction/sitecustomize.py sets the cap.
MEMORY_FRACTION="0.10"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIFEST="$REPO_ROOT/.server/reranker-manifest.json"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --revision) REVISION="$2"; shift 2 ;;
    --host) HOST="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --dtype) DTYPE="$2"; shift 2 ;;
    --batch-size) BATCH_SIZE="$2"; shift 2 ;;
    --memory-fraction) MEMORY_FRACTION="$2"; shift 2 ;;
    --manifest) MANIFEST="$2"; shift 2 ;;
    -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
    *) echo "error: unknown argument: $1" >&2; exit 2 ;;
  esac
done

ENGINE_BIN="$REPO_ROOT/.engines/infinity-cuda/bin"
if [[ ! -x "$ENGINE_BIN/infinity_emb" ]]; then
  echo "error: $ENGINE_BIN/infinity_emb not found; run scripts/install-infinity-cuda.sh first" >&2
  exit 1
fi
if (exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null; then
  echo "error: port $PORT is already in use" >&2
  exit 1
fi

# Infinity reports anonymous usage statistics unless told not to.
export DO_NOT_TRACK=1
export INFINITY_ANONYMOUS_USAGE_STATS=0
export HF_HUB_DISABLE_TELEMETRY=1

# Download before writing the manifest, so the manifest records the revision
# the server then loads.
"$ENGINE_BIN/python" -c '
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], revision=sys.argv[2], allow_patterns=[
    "*.json", "*.safetensors", "*.model", "README.md",
])
' "$MODEL" "$REVISION"

# The same flags as on the Mac except the device.
args=(v2 --model-id "$MODEL" --revision "$REVISION" --engine torch --device cuda
  --dtype "$DTYPE" --batch-size "$BATCH_SIZE" --no-bettertransformer --no-compile
  --url-prefix /v1 --host "$HOST" --port "$PORT")

# Set before the manifest is written, so the manifest records the cap.
export TORCH_CUDA_MEMORY_FRACTION="$MEMORY_FRACTION"
PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" "$ENGINE_BIN/python" -m onprem_llm_evals.server_manifest \
  --engine infinity-cuda --model "$MODEL" --out "$MANIFEST" -- infinity_emb "${args[@]}"

export PYTHONPATH="$REPO_ROOT/scripts/torch-memory-fraction${PYTHONPATH:+:$PYTHONPATH}"
echo "+ $ENGINE_BIN/infinity_emb ${args[*]}" >&2
exec "$ENGINE_BIN/infinity_emb" "${args[@]}"
