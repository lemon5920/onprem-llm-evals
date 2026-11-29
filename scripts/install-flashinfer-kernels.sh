#!/usr/bin/env bash
# Install FlashInfer's precompiled kernels into an engine environment.
#
# Usage: scripts/install-flashinfer-kernels.sh <engine env dir>
#
# Without them FlashInfer compiles kernels at first use, which needs nvcc and
# ninja on PATH; vLLM 0.33.0's sampler then fails at startup with
# "No such file or directory: 'ninja'". This installs the same two wheels as
# `vllm download-kernels`, with uv because the environments have no pip:
# flashinfer-cubin, and flashinfer-jit-cache for the CUDA version Torch was
# built for, both at the version of the installed flashinfer-python. The
# flashinfer-jit-cache wheel is a shim that depends on one wheel per GPU
# architecture; only the one for this machine's GPU is installed. The
# versions are pinned exactly, so no date cutoff is applied.
set -euo pipefail

ENGINE_ENV="${1:?usage: $0 <engine env dir>}"
PY="$ENGINE_ENV/bin/python"
INDEX="https://flashinfer.ai/whl"

read -r FI_VERSION CUDA_LABEL GPU_ARCH < <("$PY" -I -c '
from importlib.metadata import version
import torch
major, minor = torch.cuda.get_device_capability()
print(version("flashinfer-python"), "cu" + torch.version.cuda.replace(".", ""), f"sm{major}{minor}")
')

echo "=== Installing FlashInfer $FI_VERSION precompiled kernels ($CUDA_LABEL, $GPU_ARCH)"
uv pip install --python "$PY" --no-deps --index-url "$INDEX" "flashinfer-cubin==$FI_VERSION"
uv pip install --python "$PY" --no-deps --index-url "$INDEX/$CUDA_LABEL" \
  "flashinfer-jit-cache==$FI_VERSION+$CUDA_LABEL"

# The shim's requirements name the architectures, e.g. sm89 or sm90a.
ARCH_WHEEL="$("$PY" -I -c '
import sys
from importlib.metadata import requires
names = [r.split("==")[0] for r in requires("flashinfer-jit-cache") or []]
match = [n for n in names if n.removeprefix("flashinfer-jit-cache-").rstrip("af") == sys.argv[1]]
print(match[0] if match else "")
' "$GPU_ARCH")"
if [[ -z "$ARCH_WHEEL" ]]; then
  echo "error: flashinfer-jit-cache $FI_VERSION has no wheel for $GPU_ARCH" >&2
  exit 1
fi
uv pip install --python "$PY" --no-deps --index-url "$INDEX/$CUDA_LABEL" \
  "$ARCH_WHEEL==$FI_VERSION+$CUDA_LABEL"
