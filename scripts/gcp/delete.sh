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
# Log the last stop first if the VM stopped on its own, then the deletion.
if [[ "$(instance_field "$zone" status)" == "TERMINATED" ]]; then
  stopped_at="$(instance_field "$zone" lastStopTimestamp)"
  [[ -n "$stopped_at" ]] && log_event stop "$zone" "$stopped_at"
fi
gc compute instances delete "$INSTANCE" --zone="$zone" --delete-disks=all
log_event delete "$zone" "$(date -u +%Y-%m-%dT%H:%M:%S+00:00)"
