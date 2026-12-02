#!/usr/bin/env bash
# Start the stopped G2 VM. Machine billing resumes until stop.sh.
#
# Usage: GCP_PROJECT=... GCP_ACCOUNT=... scripts/gcp/start.sh
#
# Then arms the dead-man switch: the VM shuts itself down in 120 minutes
# unless scripts/gcp/keepalive.sh is run again. Exits 1, with the VM running,
# when the switch could not be armed.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

zone="$(instance_zone)"
if [[ -z "$zone" ]]; then
  echo "error: $INSTANCE does not exist; run scripts/gcp/create.sh" >&2
  exit 1
fi
log_pending_stop "$zone"
gc compute instances start "$INSTANCE" --zone="$zone"
log_event start "$zone" "$(instance_field "$zone" lastStartTimestamp)"
gc compute instances list --filter="name=($INSTANCE)"
"$(dirname "${BASH_SOURCE[0]}")/keepalive.sh" 120
