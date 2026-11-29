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
# versions are pinned exactly, so no date cutoff is applied.
set -euo pipefail

ENGINE_ENV="${1:?usage: $0 <engine env dir>}"
PY="$ENGINE_ENV/bin/python"
INDEX="https://flashinfer.ai/whl"

read -r FI_VERSION CUDA_LABEL < <("$PY" -I -c '
from importlib.metadata import version
import torch
print(version("flashinfer-python"), "cu" + torch.version.cuda.replace(".", ""))
')

echo "=== Installing FlashInfer $FI_VERSION precompiled kernels ($CUDA_LABEL)"
uv pip install --python "$PY" --no-deps --index-url "$INDEX" "flashinfer-cubin==$FI_VERSION"
uv pip install --python "$PY" --no-deps --index-url "$INDEX/$CUDA_LABEL" \
  "flashinfer-jit-cache==$FI_VERSION+$CUDA_LABEL"
