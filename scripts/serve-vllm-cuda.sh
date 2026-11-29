#!/usr/bin/env bash
# Start the vLLM OpenAI-compatible server on an NVIDIA GPU in the foreground,
# after downloading the weights and writing the server manifest.
#
# Usage: scripts/serve-vllm-cuda.sh [--model ID] [--host HOST] [--port N]
#                                   [--max-model-len N] [--manifest PATH]
#                                   [-- extra vllm args]
set -euo pipefail

MODEL="Qwen/Qwen2.5-7B-Instruct"
HOST="127.0.0.1"
PORT="8000"
MAX_MODEL_LEN="8192"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIFEST="$REPO_ROOT/.server/manifest.json"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --host) HOST="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --max-model-len) MAX_MODEL_LEN="$2"; shift 2 ;;
    --manifest) MANIFEST="$2"; shift 2 ;;
    --) shift; break ;;
    -h|--help) sed -n '2,8p' "$0"; exit 0 ;;
    *) echo "error: unknown argument: $1" >&2; exit 2 ;;
  esac
done

ENGINE_BIN="$REPO_ROOT/.engines/vllm-cuda/bin"
if [[ ! -x "$ENGINE_BIN/vllm" ]]; then
  echo "error: $ENGINE_BIN/vllm not found; run scripts/install-vllm-cuda.sh first" >&2
  exit 1
fi

# Download before writing the manifest, so the manifest records the revision
# and quantization of the weights the engine then loads from the cache.
"$ENGINE_BIN/python" -c 'import sys; from huggingface_hub import snapshot_download; snapshot_download(sys.argv[1])' "$MODEL"

args=(serve "$MODEL" --host "$HOST" --port "$PORT" --max-model-len "$MAX_MODEL_LEN" "$@")

# The manifest records the command as `vllm ...` so it holds no local paths.
PYTHONPATH="$REPO_ROOT/src" "$ENGINE_BIN/python" -m onprem_llm_evals.server_manifest \
  --engine vllm-cuda --model "$MODEL" --out "$MANIFEST" -- vllm "${args[@]}"

echo "+ $ENGINE_BIN/vllm ${args[*]}" >&2
exec "$ENGINE_BIN/vllm" "${args[@]}"
