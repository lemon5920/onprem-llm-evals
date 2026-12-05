#!/usr/bin/env bash
# Install SGLang for NVIDIA GPUs into .engines/sglang-cuda.
#
# Installs from source at the same commit as scripts/install-sglang.sh, using
# python/pyproject.toml (the CUDA dependency set: torch 2.14.1 for CUDA 13.0,
# sglang-kernel, flashinfer). The NVIDIA driver must support CUDA 13.0. The
# source clone lives in .engines/sglang-src and is reset to the pinned commit;
# the environment is recreated on every run.
set -euo pipefail

SGLANG_REPO="https://github.com/sgl-project/sglang.git"
# Tip of the default branch (main) on 2026-11-26, same as scripts/install-sglang.sh.
SGLANG_COMMIT="870375452ae12db9c3db0b1de5a38be2327a54f7"
# Resolve unpinned transitive dependencies as they were at the commit above.
EXCLUDE_NEWER="2026-11-26T10:18:28Z"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SOURCE_DIR="$REPO_ROOT/.engines/sglang-src"
ENGINE_ENV="$REPO_ROOT/.engines/sglang-cuda"
PY="$ENGINE_ENV/bin/python"

if [[ "$(uname -s)" != "Linux" || "$(uname -m)" != "x86_64" ]]; then
  echo "error: this script installs SGLang for Linux x86_64 with an NVIDIA GPU, got $(uname -s) $(uname -m)" >&2
  exit 1
fi
if ! nvidia-smi >/dev/null; then
  echo "error: nvidia-smi failed; the NVIDIA driver is not working" >&2
  exit 1
fi
# SGLang links its JIT kernels with `c++` when the server starts.
"$REPO_ROOT/scripts/check-cxx.sh"
# SGLang compiles some kernels at startup with the system CUDA toolkit's nvcc,
# which hands host code to the C++ compiler matching gcc. Check that the pair
# works now rather than when the server starts.
# Same lookup order as SGLang: CUDA_HOME or CUDA_PATH, nvcc on PATH, /usr/local/cuda.
if [[ -n "${CUDA_HOME:-${CUDA_PATH:-}}" ]]; then
  NVCC="${CUDA_HOME:-$CUDA_PATH}/bin/nvcc"
elif command -v nvcc >/dev/null; then
  NVCC="$(command -v nvcc)"
else
  NVCC="/usr/local/cuda/bin/nvcc"
fi
probe_dir="$(mktemp -d)"
printf '#include <vector>\nint main() { return std::vector<int>{0}[0]; }\n' >"$probe_dir/probe.cu"
if ! "$NVCC" -std=c++20 "$probe_dir/probe.cu" -o "$probe_dir/probe" >"$probe_dir/log" 2>&1; then
  cat "$probe_dir/log" >&2
  gcc_major="$(gcc -dumpversion 2>/dev/null | cut -d. -f1)"
  echo "error: $NVCC cannot compile C++; install the CUDA toolkit and the g++ matching gcc (scripts/install-cxx.sh installs g++-${gcc_major:-<gcc version>})" >&2
  rm -rf "$probe_dir"; exit 1
fi
rm -rf "$probe_dir"

echo "=== Checking out SGLang $SGLANG_COMMIT in $SOURCE_DIR"
if [[ ! -d "$SOURCE_DIR/.git" ]]; then
  git clone --filter=blob:none "$SGLANG_REPO" "$SOURCE_DIR"
fi
if ! git -C "$SOURCE_DIR" cat-file -e "$SGLANG_COMMIT^{commit}" 2>/dev/null; then
  git -C "$SOURCE_DIR" fetch origin
fi
git -C "$SOURCE_DIR" checkout --quiet --force --detach "$SGLANG_COMMIT"
git -C "$SOURCE_DIR" clean --quiet -fdx

echo "=== Creating $ENGINE_ENV (Python 3.12)"
uv venv "$ENGINE_ENV" --clear --python 3.12 --seed

echo "=== Installing SGLang"
# The Rust extension serves only some multimodal processors; skipping it
# removes the need for a Rust toolchain, as in scripts/install-sglang.sh.
SGLANG_BUILD_RUST_EXTS=none uv pip install --python "$PY" --exclude-newer "$EXCLUDE_NEWER" \
  -e "$SOURCE_DIR/python"

"$REPO_ROOT/scripts/install-flashinfer-kernels.sh" "$ENGINE_ENV"

echo "=== Installed"
"$PY" -I -c '
from importlib.metadata import version
import torch
for name in ("sglang", "sglang-kernel", "torch", "flashinfer-python", "flashinfer-cubin", "flashinfer-jit-cache", "transformers"):
    print(f"{name}=={version(name)}")
print(f"torch.version.cuda={torch.version.cuda}  cuda_available={torch.cuda.is_available()}")
'
