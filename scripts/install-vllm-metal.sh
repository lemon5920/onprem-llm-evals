#!/usr/bin/env bash
# Install vLLM-Metal into .engines/vllm-metal.
#
# Mirrors the release path of upstream install.sh
# (github.com/vllm-project/vllm-metal/blob/v0.33.0/install.sh), pinned to one
# release and kept inside the repo instead of ~/.venv-vllm-metal. Every run
# recreates the environment, so a rerun converges to the same state.
set -euo pipefail

VLLM_METAL_VERSION="0.33.0"
# From .github/vllm-release-tag.commit at the vllm-metal tag above.
VLLM_VERSION="0.33.0"
# Upstream published the vLLM 0.33.0 wheel under the v0.33.0rc3 tag.
VLLM_WHEEL_TAG="v0.33.0rc3"
# Resolve unpinned transitive dependencies as they were on this date.
EXCLUDE_NEWER="2026-11-15T00:00:00Z"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENGINE_ENV="$REPO_ROOT/.engines/vllm-metal"
PY="$ENGINE_ENV/bin/python"

VLLM_WHEEL_URL="https://github.com/vllm-project/vllm/releases/download/${VLLM_WHEEL_TAG}/vllm-${VLLM_VERSION}%2Bcpu-cp38-abi3-macosx_11_0_arm64.whl"
VLLM_METAL_WHEEL_URL="https://github.com/vllm-project/vllm-metal/releases/download/v${VLLM_METAL_VERSION}/vllm_metal-${VLLM_METAL_VERSION}-cp312-cp312-macosx_15_0_arm64.whl"

if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
  echo "error: vLLM-Metal needs macOS on Apple Silicon, got $(uname -s) $(uname -m)" >&2
  exit 1
fi
macos_major="$(sw_vers -productVersion | cut -d. -f1)"
if (( macos_major < 15 )); then
  echo "error: vLLM-Metal needs macOS 15 or later, got $(sw_vers -productVersion)" >&2
  exit 1
fi

echo "=== Creating $ENGINE_ENV (Python 3.12)"
uv venv "$ENGINE_ENV" --clear --python 3.12 --seed

if [[ "$("$PY" -c 'import platform; print(platform.machine())')" != "arm64" ]]; then
  echo "error: the engine Python is not native arm64" >&2
  exit 1
fi

echo "=== Installing vLLM $VLLM_VERSION"
uv pip install --python "$PY" --exclude-newer "$EXCLUDE_NEWER" "$VLLM_WHEEL_URL"

echo "=== Installing vLLM-Metal $VLLM_METAL_VERSION"
uv pip install --python "$PY" --exclude-newer "$EXCLUDE_NEWER" "$VLLM_METAL_WHEEL_URL"

echo "=== Installing the Torch build vLLM-Metal pins"
torch_requirements="$("$PY" -I -c 'from importlib.metadata import distribution; print(distribution("vllm-metal").locate_file("vllm_metal/requirements-torch.txt"))')"
uv pip install --python "$PY" --exclude-newer "$EXCLUDE_NEWER" -r "$torch_requirements"

echo "=== Installed"
"$PY" -I -c '
from importlib.metadata import version
for name in ("vllm", "vllm-metal", "torch", "mlx", "mlx-lm", "transformers"):
    print(f"{name}=={version(name)}")
'
