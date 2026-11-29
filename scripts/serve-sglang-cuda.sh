#!/usr/bin/env bash
# Start the SGLang OpenAI-compatible server on an NVIDIA GPU in the
# foreground, after downloading the weights and writing the server manifest.
#
# Usage: scripts/serve-sglang-cuda.sh [--model ID] [--host HOST] [--port N]
#                                     [--context-length N] [--manifest PATH]
#                                     [-- extra sglang.launch_server args]
set -euo pipefail

MODEL="Qwen/Qwen2.5-7B-Instruct"
HOST="127.0.0.1"
PORT="8000"
# Same limit as scripts/serve-vllm-cuda.sh --max-model-len.
CONTEXT_LENGTH="8192"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIFEST="$REPO_ROOT/.server/manifest.json"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --host) HOST="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --context-length) CONTEXT_LENGTH="$2"; shift 2 ;;
    --manifest) MANIFEST="$2"; shift 2 ;;
    --) shift; break ;;
    -h|--help) sed -n '2,8p' "$0"; exit 0 ;;
    *) echo "error: unknown argument: $1" >&2; exit 2 ;;
  esac
done

PY="$REPO_ROOT/.engines/sglang-cuda/bin/python"
if [[ ! -x "$PY" ]]; then
  echo "error: $PY not found; run scripts/install-sglang-cuda.sh first" >&2
  exit 1
fi

# Download before writing the manifest, so the manifest records the revision
# and quantization of the weights the engine then loads from the cache.
"$PY" -c 'import sys; from huggingface_hub import snapshot_download; snapshot_download(sys.argv[1])' "$MODEL"

args=(-m sglang.launch_server --model-path "$MODEL" --host "$HOST" --port "$PORT"
  --context-length "$CONTEXT_LENGTH" "$@")

# The manifest records the command as `python ...` so it holds no local paths.
PYTHONPATH="$REPO_ROOT/src" "$PY" -m onprem_llm_evals.server_manifest \
  --engine sglang-cuda --model "$MODEL" --out "$MANIFEST" -- python "${args[@]}"

# SGLang compiles some kernels (e.g. RoPE) at startup with ninja, which comes
# with the environment, and the nvcc of the system CUDA toolkit (CUDA_HOME,
# else nvcc on PATH, else /usr/local/cuda).
export PATH="$REPO_ROOT/.engines/sglang-cuda/bin:$PATH"

echo "+ $PY ${args[*]}" >&2
exec "$PY" "${args[@]}"
