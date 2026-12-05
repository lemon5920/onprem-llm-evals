#!/usr/bin/env bash
# Delete the G2 VM and its boot disk (each of them, after an interrupted move). Ends all billing for it, and removes the
# installed engines and downloaded weights.
#
# Usage: GCP_PROJECT=... GCP_ACCOUNT=... scripts/gcp/delete.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

listed="$(instance_zones)"
if [[ -z "$listed" ]]; then
  echo "$INSTANCE does not exist"
  exit 0
fi
# Every VM of the name: after an interrupted move there can be two.
while IFS=$'\t' read -r zone _; do
  log_pending_stop "$zone"
  gc compute instances delete "$INSTANCE" --zone="$zone" --delete-disks=all
  log_event delete "$zone" "$(now_utc)"
done <<<"$listed"
