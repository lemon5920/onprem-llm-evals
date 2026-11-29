#!/usr/bin/env bash
# Open an SSH session to the G2 VM, or run a command on it.
#
# Usage: GCP_PROJECT=... GCP_ACCOUNT=... scripts/gcp/ssh.sh [--tunnel] [-- command ...]
#
# --tunnel forwards 127.0.0.1:8000 on this machine to 127.0.0.1:8000 on the
# VM, where the engine listens, and holds the connection open until Control-C.
# Port 8000 is never opened to the network.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

ssh_args=()
command=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --tunnel) ssh_args+=(-N -L 127.0.0.1:8000:127.0.0.1:8000 -o ExitOnForwardFailure=yes); shift ;;
    --) shift; command=("$@"); break ;;
    -h|--help) sed -n '2,8p' "$0"; exit 0 ;;
    *) echo "error: unknown argument: $1" >&2; exit 2 ;;
  esac
done

zone="$(instance_zone)"
if [[ -z "$zone" ]]; then
  echo "error: $INSTANCE does not exist; run scripts/gcp/create.sh" >&2
  exit 1
fi
args=(compute ssh "$INSTANCE" --zone="$zone" --quiet)
if (( ${#command[@]} )); then
  args+=(--command="${command[*]}")
fi
if (( ${#ssh_args[@]} )); then
  args+=(-- "${ssh_args[@]}")
fi
exec gcloud --project="$GCP_PROJECT" --account="$GCP_ACCOUNT" "${args[@]}"
