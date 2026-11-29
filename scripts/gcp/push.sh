#!/usr/bin/env bash
# Copy this repository's HEAD commit to the VM as ~/onprem-llm-evals, and
# install uv there if it is missing.
#
# Usage: GCP_PROJECT=... GCP_ACCOUNT=... scripts/gcp/push.sh
#
# Sends a git bundle over SSH, so the VM needs no GitHub credentials and run
# records on the VM name the same commit. Uncommitted changes are not sent.
# Ignored directories on the VM (.engines, runs, .server) are kept.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

UV_VERSION="0.13.8"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

zone="$(instance_zone)"
if [[ -z "$zone" ]]; then
  echo "error: $INSTANCE does not exist; run scripts/gcp/create.sh" >&2
  exit 1
fi
if [[ -n "$(git -C "$REPO_ROOT" status --porcelain)" ]]; then
  echo "warning: uncommitted changes are not sent; the VM gets $(git -C "$REPO_ROOT" rev-parse --short HEAD)" >&2
fi

bundle="$(mktemp -d)/repo.bundle"
git -C "$REPO_ROOT" bundle create "$bundle" HEAD
gc compute scp "$bundle" "$INSTANCE:repo.bundle" --zone="$zone"
rm -r "$(dirname "$bundle")"

gc compute ssh "$INSTANCE" --zone="$zone" --command="set -euo pipefail
if [[ ! -d onprem-llm-evals/.git ]]; then git init --quiet onprem-llm-evals; fi
git -C onprem-llm-evals fetch --quiet ~/repo.bundle HEAD
git -C onprem-llm-evals checkout --quiet --force --detach FETCH_HEAD
rm ~/repo.bundle
if [[ ! -x ~/.local/bin/uv ]]; then
  curl -LsSf https://astral.sh/uv/$UV_VERSION/install.sh | env UV_NO_MODIFY_PATH=1 sh
fi
echo \"VM checkout: \$(git -C onprem-llm-evals rev-parse HEAD)  uv: \$(~/.local/bin/uv --version)\""
