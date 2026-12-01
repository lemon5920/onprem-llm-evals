#!/usr/bin/env bash
# Install the Infinity server (infinity-emb) into .engines/infinity, for the
# reranker served by scripts/serve-reranker.sh.
#
# vLLM-Metal 0.33.0 cannot serve BAAI/bge-reranker-v2-m3: its encoder pooling
# backends cover XLMRobertaModel and bge-m3 but not
# XLMRobertaForSequenceClassification. Infinity runs the cross-encoder with
# Torch on the Apple GPU (MPS). Every run recreates the environment, so a
# rerun converges to the same state.
set -euo pipefail

INFINITY_VERSION="0.0.80"
# Resolve unpinned transitive dependencies as they were on this date.
EXCLUDE_NEWER="2026-11-15T00:00:00Z"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENGINE_ENV="$REPO_ROOT/.engines/infinity"
PY="$ENGINE_ENV/bin/python"

if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
  echo "error: this script targets macOS on Apple Silicon, got $(uname -s) $(uname -m)" >&2
  exit 1
fi

echo "=== Creating $ENGINE_ENV (Python 3.12)"
uv venv "$ENGINE_ENV" --clear --python 3.12 --seed

echo "=== Installing infinity-emb $INFINITY_VERSION"
uv pip install --python "$PY" --exclude-newer "$EXCLUDE_NEWER" "infinity-emb[server,torch]==$INFINITY_VERSION"

"$PY" -c '
import importlib.metadata as m, torch
for name in ("infinity-emb", "torch", "transformers", "sentence-transformers"):
    print(f"{name} {m.version(name)}")
print(f"mps available: {torch.backends.mps.is_available()}")
'
