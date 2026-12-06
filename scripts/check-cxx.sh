#!/usr/bin/env bash
# Check that the C++ compiler SGLang needs on the NVIDIA GPU is there and works
# the way SGLang's JIT kernels use it at startup: nvcc compiles them with
# -std=c++20, handing host code to `g++`, and ninja links the objects with
# `c++`. So:
#   1. `g++` and `c++` are both on PATH;
#   2. `c++ -std=c++20` compiles and links a small program;
#   3. when nvcc is found (SGLang's lookup: CUDA_HOME or CUDA_PATH, nvcc on
#      PATH, /usr/local/cuda), `nvcc -std=c++20 -c` compiles a .cu file and
#      `c++` links that object into a program.
# Exits 0 when they do, 1 with the reason otherwise.
#
# Usage: scripts/check-cxx.sh
set -uo pipefail

FIX="run scripts/install-cxx.sh (or scripts/setup-rag-cuda.sh)"

missing=()
for name in g++ c++; do
  command -v "$name" >/dev/null || missing+=("$name")
done
if [[ ${#missing[@]} -gt 0 ]]; then
  echo "error: no ${missing[*]} on PATH; SGLang compiles and links kernels with them; $FIX" >&2
  exit 1
fi

probe_dir="$(mktemp -d)"
trap 'rm -rf "$probe_dir"' EXIT
printf '#include <vector>\nint main() { return std::vector<int>{0}[0]; }\n' >"$probe_dir/probe.cpp"
if ! c++ -std=c++20 "$probe_dir/probe.cpp" -o "$probe_dir/probe" >"$probe_dir/log" 2>&1; then
  cat "$probe_dir/log" >&2
  echo "error: c++ ($(command -v c++)) cannot compile and link C++20; $FIX" >&2
  exit 1
fi

if [[ -n "${CUDA_HOME:-${CUDA_PATH:-}}" ]]; then
  nvcc="${CUDA_HOME:-$CUDA_PATH}/bin/nvcc"
elif command -v nvcc >/dev/null; then
  nvcc="$(command -v nvcc)"
else
  nvcc="/usr/local/cuda/bin/nvcc"
fi
[[ -x "$nvcc" ]] || exit 0
cp "$probe_dir/probe.cpp" "$probe_dir/kernel.cu"
if ! "$nvcc" -std=c++20 -c "$probe_dir/kernel.cu" -o "$probe_dir/kernel.o" >"$probe_dir/log" 2>&1; then
  cat "$probe_dir/log" >&2
  echo "error: $nvcc cannot compile C++20 with g++ ($(command -v g++)); $FIX" >&2
  exit 1
fi
if ! c++ "$probe_dir/kernel.o" -o "$probe_dir/kernel" >"$probe_dir/log" 2>&1; then
  cat "$probe_dir/log" >&2
  echo "error: c++ ($(command -v c++)) cannot link what $nvcc compiled; $FIX" >&2
  exit 1
fi
