#!/usr/bin/env bash
# Install what the RAG stack needs on a fresh G2 VM, skipping what is already
# there. Run on the VM in ~/onprem-llm-evals after scripts/gcp/push.sh (which
# installs uv). Assumes nothing beyond the Deep Learning VM image.
#
# Usage: scripts/setup-rag-cuda.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
export PATH="$HOME/.local/bin:$PATH"

# SGLang's kernels need a C++ compiler; the image has gcc but not g++.
if ! command -v g++ >/dev/null; then
  echo "=== Installing g++"
  sudo apt-get install -y "g++-$(gcc -dumpversion | cut -d. -f1)"
fi

echo "=== uv sync"
uv sync

# An engine environment counts as installed when its interpreter can import
# the engine; a half-finished install is redone from scratch.
if ! .engines/vllm-cuda/bin/python -I -c 'import vllm' 2>/dev/null; then
  scripts/install-vllm-cuda.sh
fi
if ! .engines/infinity-cuda/bin/python -I -c 'import infinity_emb' 2>/dev/null; then
  scripts/install-infinity-cuda.sh
fi

echo "=== Qdrant (scripts/qdrant.sh)"
if command -v docker >/dev/null; then
  if docker info --format '{{.ServerVersion}}' 2>/dev/null; then
    echo "docker: usable without sudo"
  elif sudo -n docker info --format '{{.ServerVersion}}' 2>/dev/null; then
    echo "docker: usable through sudo"
  else
    echo "error: Docker is installed but not usable; scripts/qdrant.sh needs it" >&2
    exit 1
  fi
else
  echo "no Docker: scripts/qdrant.sh runs the pinned release binary"
fi

echo "=== Installed"
.engines/vllm-cuda/bin/python -I -c 'from importlib.metadata import version; print("vllm", version("vllm"), "torch", version("torch"))'
.engines/infinity-cuda/bin/python -I -c 'from importlib.metadata import version; print("infinity-emb", version("infinity-emb"), "torch", version("torch"))'
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
