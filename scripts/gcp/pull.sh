#!/usr/bin/env bash
# Copy run records and the current server manifests from the VM.
#
# Usage: GCP_PROJECT=... GCP_ACCOUNT=... scripts/gcp/pull.sh
#
# Runs land in runs/ and keep their run ids; runs already here are not
# overwritten. Each run record already holds the manifests of the servers it
# used, so the runs are all that offline analysis here needs; the passages
# they point to are read from this machine's .rag/, which nothing here
# writes. The VM's .server/manifest.json is saved as
# .server/gcp-manifest.json, for `sweep --server-manifest` when measuring the
# VM's server from this machine through scripts/gcp/ssh.sh --tunnel, and its
# embedding and reranker manifests likewise as .server/gcp-<name>.json. The
# VM's .server/bench/ (scripts/bench-cuda.sh) lands in .server/gcp-bench/.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

zone="$(instance_zone)"
if [[ -z "$zone" ]]; then
  echo "error: $INSTANCE does not exist" >&2
  exit 1
fi

mkdir -p "$REPO_ROOT/runs" "$REPO_ROOT/.server"
before="$(ls "$REPO_ROOT/runs" | wc -l)"
# Unpacked inside runs/, so a runs/ that is a symlink stays one: unpacked
# beside it, the archive's runs/ entry replaced the link with a directory.
gc compute ssh "$INSTANCE" --zone="$zone" \
  --command="if [[ -d onprem-llm-evals/runs ]]; then tar -C onprem-llm-evals/runs -cf - .; fi" \
  | tar -C "$REPO_ROOT/runs" -xkf -
echo "runs: $(( $(ls "$REPO_ROOT/runs" | wc -l) - before )) new in $REPO_ROOT/runs"

# What scripts/bench-cuda.sh wrote on the VM, likewise without overwriting.
mkdir -p "$REPO_ROOT/.server/gcp-bench"
gc compute ssh "$INSTANCE" --zone="$zone" \
  --command="if [[ -d onprem-llm-evals/.server/bench ]]; then tar -C onprem-llm-evals/.server/bench -cf - .; fi" \
  | tar -C "$REPO_ROOT/.server/gcp-bench" -xkf -
echo "bench: $(ls "$REPO_ROOT/.server/gcp-bench" | wc -l | tr -d ' ') in $REPO_ROOT/.server/gcp-bench"

for name in manifest embedding-manifest reranker-manifest; do
  out="$REPO_ROOT/.server/gcp-$name.json"
  if gc compute ssh "$INSTANCE" --zone="$zone" --command="cat onprem-llm-evals/.server/$name.json 2>/dev/null" \
      >"$out.tmp"; then
    mv "$out.tmp" "$out"
    echo "$name: $out"
  else
    rm -f "$out.tmp"
    echo "$name: none on the VM" >&2
  fi
done
