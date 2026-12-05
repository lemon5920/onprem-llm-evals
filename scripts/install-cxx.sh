#!/usr/bin/env bash
# Install the C++ compiler SGLang needs on the NVIDIA GPU VM: g++ of the same
# version as gcc, reachable as `g++` and as `c++`.
#
# The Deep Learning VM image has gcc but no g++ and no c++. The package
# g++-<gcc major> installs only /usr/bin/g++-<major>, so the two names are
# linked to it in CXX_LINK_DIR (/usr/local/bin). The `g++` package is not
# used: on Ubuntu 22.04 it installs g++-11 and moves `gcc` itself to 11.
# Runs `apt-get update` once when the install fails, for a stale package list.
# Ends with scripts/check-cxx.sh.
#
# Usage: scripts/install-cxx.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LINK_DIR="${CXX_LINK_DIR:-/usr/local/bin}"

major="$(gcc -dumpversion | cut -d. -f1)"
gxx="g++-$major"
if ! command -v "$gxx" >/dev/null; then
  echo "=== Installing $gxx"
  if ! sudo apt-get install -y "$gxx"; then
    sudo apt-get update
    sudo apt-get install -y "$gxx"
  fi
fi
if ! command -v "$gxx" >/dev/null; then
  echo "error: $gxx is still not on PATH after apt-get install" >&2
  exit 1
fi

for name in g++ c++; do
  if ! command -v "$name" >/dev/null; then
    echo "=== Linking $LINK_DIR/$name to $gxx"
    sudo ln -sf "$(command -v "$gxx")" "$LINK_DIR/$name"
  fi
done

"$REPO_ROOT/scripts/check-cxx.sh"
echo "c++: $(c++ --version | head -n 1)"
