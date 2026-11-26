#!/usr/bin/env bash
# Start the SGLang OpenAI-compatible server on its MLX runtime in the
# foreground, after writing a server manifest that clients embed in their run
# records.
#
# Usage: scripts/serve-sglang.sh [--model ID] [--host HOST] [--port N]
#                                [--context-length N] [--manifest PATH]
#                                [-- extra sglang.launch_server args]
set -euo pipefail

MODEL="mlx-community/Qwen2.5-7B-Instruct-4bit"
HOST="127.0.0.1"
PORT="8000"
# Same limit as scripts/serve-vllm-metal.sh --max-model-len, so /v1/models
# reports the same max_model_len for both engines.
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
    -h|--help) sed -n '2,9p' "$0"; exit 0 ;;
    *) echo "error: unknown argument: $1" >&2; exit 2 ;;
  esac
done

PY="$REPO_ROOT/.engines/sglang/bin/python"
if [[ ! -x "$PY" ]]; then
  echo "error: $PY not found; run scripts/install-sglang.sh first" >&2
  exit 1
fi

# MLX runtime instead of the torch.mps fallback. The manifest records every
# SGLANG_USE_MLX and SGLANG_MLX_* variable, since argv does not show them.
export SGLANG_USE_MLX=1

# CUDA graphs do not apply on Metal; SGLang's Apple Metal docs pass both flags.
args=(-m sglang.launch_server --model-path "$MODEL" --host "$HOST" --port "$PORT"
  --context-length "$CONTEXT_LENGTH"
  --disable-decode-cuda-graph --disable-prefill-cuda-graph "$@")

# The manifest records the command as `python ...` so it holds no local paths.
PYTHONPATH="$REPO_ROOT/src" "$PY" -m onprem_llm_evals.server_manifest \
  --engine sglang --model "$MODEL" --out "$MANIFEST" -- python "${args[@]}"

echo "+ SGLANG_USE_MLX=$SGLANG_USE_MLX $PY ${args[*]}" >&2
exec "$PY" "${args[@]}"
