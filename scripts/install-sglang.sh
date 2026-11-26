#!/usr/bin/env bash
# Install SGLang with its MLX runtime into .engines/sglang.
#
# Follows the from-source install in SGLang's Apple Metal docs
# (docs.sglang.io/docs/hardware-platforms/apple_metal): clone, Python 3.12,
# swap in python/pyproject_other.toml, install the `all_mps` extra in editable
# mode. The source clone lives in .engines/sglang-src and is reset to one
# pinned commit; the environment is recreated on every run, so a rerun
# converges to the same state. The optional sgl-kernel Metal kernels are not
# built, so neither Xcode nor the Metal compiler is needed.
set -euo pipefail

SGLANG_REPO="https://github.com/sgl-project/sglang.git"
# Tip of the default branch (main) on 2026-11-26.
SGLANG_COMMIT="870375452ae12db9c3db0b1de5a38be2327a54f7"
# Same MLX and mlx-lm as .engines/vllm-metal (vllm-metal 0.33.0 pins these),
# so the MLX runtime is not a second difference between the two engines.
# SGLang's srt_mps extra accepts both: mlx>=0.32.4 and an unpinned mlx-lm.
MLX_VERSION="0.32.4"
MLX_LM_REQUIREMENT="mlx-lm @ git+https://github.com/ml-explore/mlx-lm@4cfc6478473b0668ede3eb0cc93f2a9181a15052"
# Resolve unpinned transitive dependencies as they were at the commit above.
EXCLUDE_NEWER="2026-11-26T10:18:28Z"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SOURCE_DIR="$REPO_ROOT/.engines/sglang-src"
ENGINE_ENV="$REPO_ROOT/.engines/sglang"
PY="$ENGINE_ENV/bin/python"

if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
  echo "error: SGLang's MLX runtime needs macOS on Apple Silicon, got $(uname -s) $(uname -m)" >&2
  exit 1
fi
macos_major="$(sw_vers -productVersion | cut -d. -f1)"
if (( macos_major < 14 )); then
  echo "error: SGLang's MLX runtime needs macOS 14 or later, got $(sw_vers -productVersion)" >&2
  exit 1
fi

echo "=== Checking out SGLang $SGLANG_COMMIT in $SOURCE_DIR"
if [[ ! -d "$SOURCE_DIR/.git" ]]; then
  git clone --filter=blob:none "$SGLANG_REPO" "$SOURCE_DIR"
fi
if ! git -C "$SOURCE_DIR" cat-file -e "$SGLANG_COMMIT^{commit}" 2>/dev/null; then
  git -C "$SOURCE_DIR" fetch origin
fi
# Reset and clean so the pyproject swap below and old build output never
# carry over between runs.
git -C "$SOURCE_DIR" checkout --quiet --force --detach "$SGLANG_COMMIT"
git -C "$SOURCE_DIR" clean --quiet -fdx
rm -f "$SOURCE_DIR/python/pyproject.toml"
mv "$SOURCE_DIR/python/pyproject_other.toml" "$SOURCE_DIR/python/pyproject.toml"

echo "=== Creating $ENGINE_ENV (Python 3.12)"
uv venv "$ENGINE_ENV" --clear --python 3.12 --seed

if [[ "$("$PY" -c 'import platform; print(platform.machine())')" != "arm64" ]]; then
  echo "error: the engine Python is not native arm64" >&2
  exit 1
fi

echo "=== Installing SGLang [all_mps] with mlx==$MLX_VERSION"
# pyproject_other.toml builds a Rust extension used only by some multimodal
# processors; skipping it removes the need for a Rust toolchain.
SGLANG_BUILD_RUST_EXTS=none uv pip install --python "$PY" --exclude-newer "$EXCLUDE_NEWER" \
  -e "$SOURCE_DIR/python[all_mps]" "mlx==$MLX_VERSION" "$MLX_LM_REQUIREMENT"

echo "=== Installed"
"$PY" -I -c '
from importlib.metadata import version
for name in ("sglang", "torch", "mlx", "mlx-lm", "transformers"):
    print(f"{name}=={version(name)}")
'
