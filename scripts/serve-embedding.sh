#!/usr/bin/env bash
# Start a vLLM-Metal embedding server (/v1/embeddings) in the foreground, after
# downloading the weights at a pinned revision and writing a server manifest.
#
# Usage: scripts/serve-embedding.sh [--model ID] [--revision SHA] [--host HOST]
#                                   [--port N] [--max-model-len N] [--cache-limit-mb N]
#                                   [--manifest PATH] [-- extra vllm args]
set -euo pipefail

MODEL="BAAI/bge-m3"
# main of BAAI/bge-m3 on 2026-11-30.
REVISION="5617a9f61b028005a4858fdac845db406aefb181"
HOST="127.0.0.1"
PORT="8001"
# bge-m3's maximum input length (sentence_bert_config.json max_seq_length).
MAX_MODEL_LEN="8192"
# Cap on MLX's buffer cache. vLLM-Metal sets no cap for encoder models, and
# without one the engine grew from 2 GB to 18 GB over 242 embeddings.
CACHE_LIMIT_MB="1024"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIFEST="$REPO_ROOT/.server/embedding-manifest.json"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --revision) REVISION="$2"; shift 2 ;;
    --host) HOST="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --max-model-len) MAX_MODEL_LEN="$2"; shift 2 ;;
    --cache-limit-mb) CACHE_LIMIT_MB="$2"; shift 2 ;;
    --manifest) MANIFEST="$2"; shift 2 ;;
    --) shift; break ;;
    -h|--help) sed -n '2,7p' "$0"; exit 0 ;;
    *) echo "error: unknown argument: $1" >&2; exit 2 ;;
  esac
done

ENGINE_BIN="$REPO_ROOT/.engines/vllm-metal/bin"
if [[ ! -x "$ENGINE_BIN/vllm" ]]; then
  echo "error: $ENGINE_BIN/vllm not found; run scripts/install-vllm-metal.sh first" >&2
  exit 1
fi

# Download before writing the manifest, so the manifest records the revision
# the engine then loads. The patterns skip the repo's ONNX export (2.3 GB).
"$ENGINE_BIN/python" -c '
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], revision=sys.argv[2], allow_patterns=[
    "*.json", "*.bin", "*.safetensors", "*.pt", "*.model", "README.md",
], ignore_patterns=["onnx/*"])
' "$MODEL" "$REVISION"

# float16 is what vLLM picks for this float32 checkpoint anyway; naming it
# puts the dtype in the manifest's argv.
args=(serve "$MODEL" --revision "$REVISION" --host "$HOST" --port "$PORT"
  --max-model-len "$MAX_MODEL_LEN" --runner pooling --dtype float16 "$@")

# scripts/mlx-cache-limit/sitecustomize.py reads MLX_CACHE_LIMIT_MB in every
# engine process; the manifest records the variable with the launch env.
export MLX_CACHE_LIMIT_MB="$CACHE_LIMIT_MB"
export PYTHONPATH="$REPO_ROOT/scripts/mlx-cache-limit${PYTHONPATH:+:$PYTHONPATH}"

# The manifest records the command as `vllm ...` so it holds no local paths.
PYTHONPATH="$REPO_ROOT/src:$PYTHONPATH" "$ENGINE_BIN/python" -m onprem_llm_evals.server_manifest \
  --engine vllm-metal --model "$MODEL" --out "$MANIFEST" -- vllm "${args[@]}"

echo "+ $ENGINE_BIN/vllm ${args[*]}" >&2
exec "$ENGINE_BIN/vllm" "${args[@]}"
