#!/usr/bin/env bash
# Stop the G2 VM. Machine and GPU billing stop; the boot disk is still billed.
#
# Usage: GCP_PROJECT=... GCP_ACCOUNT=... scripts/gcp/stop.sh
#
# Safe to rerun. Also logs a stop that happened without this script (the
# max-run-duration limit), since it reads the stop time from GCP.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

zone="$(instance_zone)"
if [[ -z "$zone" ]]; then
  echo "$INSTANCE does not exist"
  exit 0
fi
gc compute instances stop "$INSTANCE" --zone="$zone"
stopped_at="$(instance_field "$zone" lastStopTimestamp)"
if [[ -n "$stopped_at" ]]; then
  log_event stop "$zone" "$stopped_at"
fi
gc compute instances list --filter="name=($INSTANCE)"
