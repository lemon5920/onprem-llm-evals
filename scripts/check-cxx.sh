#!/usr/bin/env bash
# Check that the C++ compiler SGLang needs on the NVIDIA GPU is there: `g++`
# (the host compiler nvcc calls) and `c++` (the compiler ninja calls to link
# SGLang's JIT kernels at startup) are both on PATH, and `c++` compiles and
# links a small program. Exits 0 when they do, 1 with the reason otherwise.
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
if ! c++ -std=c++17 "$probe_dir/probe.cpp" -o "$probe_dir/probe" >"$probe_dir/log" 2>&1; then
  cat "$probe_dir/log" >&2
  echo "error: c++ ($(command -v c++)) cannot compile and link C++; $FIX" >&2
  exit 1
fi
