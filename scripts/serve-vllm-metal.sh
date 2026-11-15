#!/usr/bin/env bash
# Start the vLLM-Metal OpenAI-compatible server in the foreground, after
# writing a server manifest that clients embed in their run records.
#
# Usage: scripts/serve-vllm-metal.sh [--model ID] [--host HOST] [--port N]
#                                    [--max-model-len N] [--manifest PATH]
#                                    [-- extra vllm args]
set -euo pipefail

MODEL="mlx-community/Qwen2.5-7B-Instruct-4bit"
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

VLLM="$REPO_ROOT/.engines/vllm-metal/bin/vllm"
if [[ ! -x "$VLLM" ]]; then
  echo "error: $VLLM not found; run scripts/install-vllm-metal.sh first" >&2
  exit 1
fi

args=(serve "$MODEL" --host "$HOST" --port "$PORT" --max-model-len "$MAX_MODEL_LEN" "$@")

# The manifest records the command as `vllm ...` so it holds no local paths.
PYTHONPATH="$REPO_ROOT/src" "$(dirname "$VLLM")/python" -m onprem_llm_evals.server_manifest \
  --engine vllm-metal --model "$MODEL" --out "$MANIFEST" -- vllm "${args[@]}"

echo "+ $VLLM ${args[*]}" >&2
exec "$VLLM" "${args[@]}"
