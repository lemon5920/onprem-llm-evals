#!/usr/bin/env bash
# Install vLLM for NVIDIA GPUs into .engines/vllm-cuda.
#
# Installs the PyPI wheel, which pins torch 2.14.0 built for CUDA 13.0, so
# the NVIDIA driver must support CUDA 13.0 (580.65.06 or later). Every run
# recreates the environment, so a rerun converges to the same state.
set -euo pipefail

# Same vLLM release as scripts/install-vllm-metal.sh.
VLLM_VERSION="0.33.0"
# Resolve unpinned transitive dependencies as they were on this date, the
# same date as scripts/install-vllm-metal.sh.
EXCLUDE_NEWER="2026-11-15T00:00:00Z"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENGINE_ENV="$REPO_ROOT/.engines/vllm-cuda"
PY="$ENGINE_ENV/bin/python"

if [[ "$(uname -s)" != "Linux" || "$(uname -m)" != "x86_64" ]]; then
  echo "error: this script installs vLLM for Linux x86_64 with an NVIDIA GPU, got $(uname -s) $(uname -m)" >&2
  exit 1
fi
if ! nvidia-smi >/dev/null; then
  echo "error: nvidia-smi failed; the NVIDIA driver is not working" >&2
  exit 1
fi

echo "=== Creating $ENGINE_ENV (Python 3.12)"
uv venv "$ENGINE_ENV" --clear --python 3.12 --seed

echo "=== Installing vLLM $VLLM_VERSION"
uv pip install --python "$PY" --exclude-newer "$EXCLUDE_NEWER" "vllm==$VLLM_VERSION"

"$REPO_ROOT/scripts/install-flashinfer-kernels.sh" "$ENGINE_ENV"

echo "=== Installed"
"$PY" -I -c '
from importlib.metadata import version
import torch
for name in ("vllm", "torch", "flashinfer-python", "flashinfer-cubin", "flashinfer-jit-cache", "transformers"):
    print(f"{name}=={version(name)}")
print(f"torch.version.cuda={torch.version.cuda}  cuda_available={torch.cuda.is_available()}")
'
