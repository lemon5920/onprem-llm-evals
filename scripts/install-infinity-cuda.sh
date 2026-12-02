#!/usr/bin/env bash
# Install the Infinity server (infinity-emb) into .engines/infinity-cuda, for
# the reranker served by scripts/serve-reranker-cuda.sh on an NVIDIA GPU.
#
# The same infinity-emb release and resolution date as
# scripts/install-infinity.sh (the Mac's reranker), so both machines run the
# same server code; only Torch's backend differs (CUDA instead of MPS). Every
# run recreates the environment, so a rerun converges to the same state.
set -euo pipefail

INFINITY_VERSION="0.0.80"
# Resolve unpinned transitive dependencies as they were on this date.
EXCLUDE_NEWER="2026-11-15T00:00:00Z"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENGINE_ENV="$REPO_ROOT/.engines/infinity-cuda"
PY="$ENGINE_ENV/bin/python"

if [[ "$(uname -s)" != "Linux" || "$(uname -m)" != "x86_64" ]]; then
  echo "error: this script installs Infinity for Linux x86_64 with an NVIDIA GPU, got $(uname -s) $(uname -m)" >&2
  exit 1
fi
if ! nvidia-smi >/dev/null; then
  echo "error: nvidia-smi failed; the NVIDIA driver is not working" >&2
  exit 1
fi

echo "=== Creating $ENGINE_ENV (Python 3.12)"
uv venv "$ENGINE_ENV" --clear --python 3.12 --seed

echo "=== Installing infinity-emb $INFINITY_VERSION"
uv pip install --python "$PY" --exclude-newer "$EXCLUDE_NEWER" "infinity-emb[server,torch]==$INFINITY_VERSION"

"$PY" -I -c '
import importlib.metadata as m, torch
for name in ("infinity-emb", "torch", "transformers", "sentence-transformers"):
    print(f"{name} {m.version(name)}")
print(f"torch.version.cuda={torch.version.cuda}  cuda_available={torch.cuda.is_available()}")
'
