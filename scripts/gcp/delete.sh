#!/usr/bin/env bash
# Delete the G2 VM and its boot disk. Ends all billing for it, and removes the
# installed engines and downloaded weights.
#
# Usage: GCP_PROJECT=... GCP_ACCOUNT=... scripts/gcp/delete.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

zone="$(instance_zone)"
if [[ -z "$zone" ]]; then
  echo "$INSTANCE does not exist"
  exit 0
fi
log_pending_stop "$zone"
gc compute instances delete "$INSTANCE" --zone="$zone" --delete-disks=all
log_event delete "$zone" "$(date -u +%Y-%m-%dT%H:%M:%S+00:00)"
