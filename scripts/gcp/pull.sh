#!/usr/bin/env bash
# Copy run records and the current server manifest from the VM.
#
# Usage: GCP_PROJECT=... GCP_ACCOUNT=... scripts/gcp/pull.sh
#
# Runs land in runs/ and keep their run ids; runs already here are not
# overwritten. The VM's .server/manifest.json is saved as
# .server/gcp-manifest.json, for `sweep --server-manifest` when measuring the
# VM's server from this machine through scripts/gcp/ssh.sh --tunnel.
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
gc compute ssh "$INSTANCE" --zone="$zone" \
  --command="if [[ -d onprem-llm-evals/runs ]]; then tar -C onprem-llm-evals -cf - runs; fi" \
  | tar -C "$REPO_ROOT" -xkf -
echo "runs: $(( $(ls "$REPO_ROOT/runs" | wc -l) - before )) new in $REPO_ROOT/runs"

if gc compute ssh "$INSTANCE" --zone="$zone" --command="cat onprem-llm-evals/.server/manifest.json" \
    >"$REPO_ROOT/.server/gcp-manifest.json.tmp"; then
  mv "$REPO_ROOT/.server/gcp-manifest.json.tmp" "$REPO_ROOT/.server/gcp-manifest.json"
  echo "manifest: $REPO_ROOT/.server/gcp-manifest.json"
else
  rm -f "$REPO_ROOT/.server/gcp-manifest.json.tmp"
  echo "manifest: none on the VM" >&2
fi
