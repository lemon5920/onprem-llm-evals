#!/usr/bin/env bash
# Start a vLLM embedding server (/v1/embeddings) on an NVIDIA GPU in the
# foreground, after downloading the weights at a pinned revision and writing a
# server manifest. The CUDA counterpart of scripts/serve-embedding.sh.
#
# Usage: scripts/serve-embedding-cuda.sh [--model ID] [--revision SHA] [--host HOST]
#                                        [--port N] [--max-model-len N]
#                                        [--gpu-memory-utilization F]
#                                        [--manifest PATH] [-- extra vllm args]
set -euo pipefail

MODEL="BAAI/bge-m3"
# The revision scripts/serve-embedding.sh pins: main of BAAI/bge-m3 on 2026-11-30.
REVISION="5617a9f61b028005a4858fdac845db406aefb181"
HOST="127.0.0.1"
PORT="8001"
# bge-m3's maximum input length (sentence_bert_config.json max_seq_length).
MAX_MODEL_LEN="8192"
# Share of the GPU's memory this server may use. On the G2 VM it shares one
# 24 GB L4 with the chat server and the reranker (scripts/rag-stack-cuda.sh).
GPU_MEMORY_UTILIZATION="0.10"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIFEST="$REPO_ROOT/.server/embedding-manifest.json"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --revision) REVISION="$2"; shift 2 ;;
    --host) HOST="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --max-model-len) MAX_MODEL_LEN="$2"; shift 2 ;;
    --gpu-memory-utilization) GPU_MEMORY_UTILIZATION="$2"; shift 2 ;;
    --manifest) MANIFEST="$2"; shift 2 ;;
    --) shift; break ;;
    -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
    *) echo "error: unknown argument: $1" >&2; exit 2 ;;
  esac
done

ENGINE_BIN="$REPO_ROOT/.engines/vllm-cuda/bin"
if [[ ! -x "$ENGINE_BIN/vllm" ]]; then
  echo "error: $ENGINE_BIN/vllm not found; run scripts/install-vllm-cuda.sh first" >&2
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

# float16, as on the Mac (scripts/serve-embedding.sh).
args=(serve "$MODEL" --revision "$REVISION" --host "$HOST" --port "$PORT"
  --max-model-len "$MAX_MODEL_LEN" --runner pooling --dtype float16
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" "$@")

# The manifest records the command as `vllm ...` so it holds no local paths.
PYTHONPATH="$REPO_ROOT/src" "$ENGINE_BIN/python" -m onprem_llm_evals.server_manifest \
  --engine vllm-cuda --model "$MODEL" --out "$MANIFEST" -- vllm "${args[@]}"

echo "+ $ENGINE_BIN/vllm ${args[*]}" >&2
exec "$ENGINE_BIN/vllm" "${args[@]}"
