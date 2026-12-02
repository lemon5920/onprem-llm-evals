#!/usr/bin/env bash
# Create the G2 VM (one NVIDIA L4) and leave it running.
#
# Usage: GCP_PROJECT=... GCP_ACCOUNT=... scripts/gcp/create.sh
#
# Does nothing when the instance already exists. Tries the zones in common.sh
# in order and moves on only when a zone has no capacity. The VM has no
# service account and no API scopes, and stops itself after MAX_RUN_DURATION.
# block-project-ssh-keys keeps `gcloud compute ssh` from adding keys to the
# project's metadata; it adds them to this instance's metadata instead.
# Once created, the VM is armed like start.sh does: it shuts itself down in
# 120 minutes unless scripts/gcp/keepalive.sh is run again.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

zone="$(instance_zone)"
if [[ -n "$zone" ]]; then
  echo "$INSTANCE already exists in $zone ($(instance_field "$zone" status))"
  exit 0
fi

for zone in "${ZONES[@]}"; do
  echo "=== Creating $INSTANCE in $zone" >&2
  if output="$(gc compute instances create "$INSTANCE" \
      --zone="$zone" \
      --machine-type="$MACHINE_TYPE" \
      --accelerator="$ACCELERATOR" \
      --maintenance-policy=TERMINATE \
      --provisioning-model=STANDARD \
      --max-run-duration="$MAX_RUN_DURATION" \
      --instance-termination-action=STOP \
      --image="$IMAGE" \
      --image-project="$IMAGE_PROJECT" \
      --boot-disk-size="$BOOT_DISK_SIZE" \
      --boot-disk-type="$BOOT_DISK_TYPE" \
      --no-service-account --no-scopes \
      --metadata=block-project-ssh-keys=TRUE 2>&1)"; then
    echo "$output"
    log_event start "$zone" "$(instance_field "$zone" lastStartTimestamp)"
    exec "$(dirname "${BASH_SOURCE[0]}")/keepalive.sh" 120
  fi
  echo "$output" >&2
  if ! grep -qE "ZONE_RESOURCE_POOL_EXHAUSTED|does not have enough resources|stockout" <<<"$output"; then
    exit 1
  fi
done
echo "error: no L4 capacity in ${ZONES[*]}" >&2
exit 1
