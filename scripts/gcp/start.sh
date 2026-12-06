#!/usr/bin/env bash
# Start the stopped G2 VM; when its zone has no capacity, move it to a zone that has.
#
# Usage: GCP_PROJECT=... GCP_ACCOUNT=... scripts/gcp/start.sh [--here] [--max-minutes N]
#
# 1. Start the VM in its zone.
# 2. No capacity there: snapshot its boot disk (once) and create the VM from the
#    snapshot in each other zone of common.sh's ZONES, lowest price first.
# 3. Once a new VM is RUNNING, delete the old VM, then its boot disk, then the
#    snapshot, reading each back to confirm it is gone. Nothing is deleted
#    before the new VM runs; a failed deletion is reported with what is left,
#    and the new VM is kept.
# 4. No zone had capacity: wait GCP_STOCKOUT_WAIT_SECONDS (600), try the VM's
#    zone again, and go on from step 2, until a start works or --max-minutes
#    have passed (no limit by default; 0 tries each zone once).
#
# A zone that answers that it does not offer this machine and accelerator
# (reason configuration_availability) is skipped for the rest of the run and
# listed at the end. Any other failure that is not a stockout (quota, policy,
# permission) stops at once.
# --here only ever starts the VM in its own zone, with the same waits.
#
# Rerunning converges after an interruption: with two VMs of the name, one
# RUNNING and one TERMINATED, it keeps the running one and deletes the other;
# an existing snapshot of the disk is reused while the VM has not booted since.
#
# Then arms the dead-man switch: the VM shuts itself down in 120 minutes
# unless scripts/gcp/keepalive.sh is run again. Exits 1, with the VM running,
# when the switch could not be armed or an old resource could not be deleted.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

SCRIPTS="$(dirname "${BASH_SOURCE[0]}")"
WAIT_SECONDS="${GCP_STOCKOUT_WAIT_SECONDS:-600}"
# How often and how many times to read a new VM's status until it is RUNNING.
POLL_SECONDS="${GCP_POLL_SECONDS:-10}"
POLLS=30

here=false
max_minutes=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --here) here=true; shift ;;
    --max-minutes)
      [[ "${2:-}" =~ ^[0-9]+$ ]] || { echo "error: --max-minutes takes a whole number" >&2; exit 2; }
      max_minutes="$2"; shift 2 ;;
    -h|--help) sed -n '2,29p' "$0"; exit 0 ;;
    *) echo "error: unknown argument: $1" >&2; exit 2 ;;
  esac
done
began="$(date +%s)"
snapshot=""
disk=""
disk_gb=""

# Whether waiting once more would pass --max-minutes.
out_of_time() {
  [[ -n "$max_minutes" ]] && (( $(date +%s) + WAIT_SECONDS >= began + max_minutes * 60 ))
}

snapshot_exists() {
  [[ -n "$(gc compute snapshots list --filter="name=($1)" --format="value(name)")" ]]
}

# Unattached disks of the VM's name in zones other than $1, as `<zone>\t<name>`:
# the old boot disks a move leaves behind.
stray_disks() {
  gc compute disks list --filter="name=($INSTANCE)" --format="value(zone.basename(),name,users.len())" |
    awk -F'\t' -v keep="$1" '$1 != keep && ($3 == "" || $3 == 0) {print $1 "\t" $2}'
}

# Delete every other VM of the name, then the disks a move left behind, then
# the snapshot (of this script's) the running VM's disk came from, reading each back. Only called
# once the VM in $1 is RUNNING. Stops at the first failure and says what is left.
clean_up() {
  local zone="$1" other status name source
  while IFS=$'\t' read -r other status; do
    [[ -n "$other" && "$other" != "$zone" ]] || continue
    if [[ "$status" != TERMINATED ]]; then
      echo "error: $INSTANCE in $other is $status, not TERMINATED; left as it is" >&2
      return 1
    fi
    log_pending_stop "$other"
    echo "=== Deleting the old $INSTANCE in $other, keeping its disk until the VM is gone" >&2
    if ! gc compute instances delete "$INSTANCE" --zone="$other" --keep-disks=boot ||
        [[ -n "$(gc compute instances list --filter="name=($INSTANCE) AND zone:($other)" --format="value(name)")" ]]; then
      echo "error: could not delete $INSTANCE in $other; left: that VM and its boot disk" >&2
      return 1
    fi
  done <<<"$(instance_zones)"
  while IFS=$'\t' read -r other name; do
    [[ -n "$other" ]] || continue
    echo "=== Deleting the old boot disk $name in $other" >&2
    if ! gc compute disks delete "$name" --zone="$other" ||
        [[ -n "$(gc compute disks list --filter="name=($name) AND zone:($other)" --format="value(name)")" ]]; then
      echo "error: could not delete disk $name in $other; left: that disk${snapshot:+ and snapshot $snapshot}" >&2
      return 1
    fi
    log_event delete "$other" "$(now_utc)"
  done <<<"$(stray_disks "$zone")"
  name="$(instance_field "$zone" "disks[0].source.basename()")"
  source="$(gc compute disks describe "$name" --zone="$zone" --format="value(sourceSnapshot.basename())")"
  # Only snapshots this script takes: one restored by hand stays.
  for name in $(printf '%s\n' "$source" "$snapshot" | sort -u); do
    [[ "$name" == "$INSTANCE-move-"* ]] && snapshot_exists "$name" || continue
    echo "=== Deleting snapshot $name" >&2
    if ! gc compute snapshots delete "$name" || snapshot_exists "$name"; then
      echo "error: could not delete snapshot $name; left: that snapshot" >&2
      return 1
    fi
  done
}

# The VM in $1 runs: log the start, arm the dead-man switch, then delete what a
# move left behind. Exits.
finish() {
  local zone="$1" status armed=0 cleaned=0
  report_skipped
  log_event start "$zone" "$(instance_field "$zone" lastStartTimestamp)"
  gc compute instances list --filter="name=($INSTANCE)"
  "$SCRIPTS/keepalive.sh" 120 || armed=$?
  status="$(instance_field "$zone" status)"
  if [[ "$status" == RUNNING ]]; then
    clean_up "$zone" || cleaned=1
  else
    echo "warning: $INSTANCE in $zone is $status; nothing old was deleted" >&2
  fi
  if (( armed || cleaned )); then
    exit 1
  fi
  exit 0
}

# A failed start or create in zone $1 (gcloud's output in $2): a stockout goes
# on, a zone that does not offer the VM is skipped from now on, anything else
# ends the script.
on_failure() {
  echo "$2" >&2
  case "$(zone_failure "$2")" in
    stockout) ;;
    unsupported) skip_zone "$1" "$2" ;;
    *)
      report_skipped
      echo "error: not a stockout; stopping.${snapshot:+ Snapshot $snapshot is kept.}" >&2
      exit 1 ;;
  esac
}

try_start() {
  local output
  echo "=== Starting $INSTANCE in $1" >&2
  if output="$(gc compute instances start "$INSTANCE" --zone="$1" 2>&1)"; then
    echo "$output"
    return 0
  fi
  on_failure "$1" "$output"
  return 1
}

# Snapshot the boot disk of the VM in $1 once. The name carries the VM's last
# start, so a rerun after an interruption finds and reuses it, and a VM that
# has booted since (its disk may have changed) gets a new one.
take_snapshot() {
  local home="$1" booted
  [[ -z "$snapshot" ]] || return 0
  disk="$(instance_field "$home" "disks[0].source.basename()")"
  disk_gb="$(gc compute disks describe "$disk" --zone="$home" --format="value(sizeGb)")"
  booted="$(instance_field "$home" lastStartTimestamp)"
  snapshot="$INSTANCE-move-$(python3 -c 'import sys; from datetime import datetime, timezone
print(datetime.fromisoformat(sys.argv[1]).astimezone(timezone.utc).strftime("%Y%m%dt%H%M%S"))' "$booted")"
  if snapshot_exists "$snapshot"; then
    echo "=== Reusing snapshot $snapshot of $disk: the VM has not booted since it was taken" >&2
    return 0
  fi
  echo "=== Snapshotting $disk in $home as $snapshot" >&2
  gc compute disks snapshot "$disk" --zone="$home" --snapshot-names="$snapshot" --storage-location=us
}

try_create() {
  local zone="$1" output
  echo "=== Creating $INSTANCE in $zone from $snapshot" >&2
  if ! output="$(gc compute instances create "$INSTANCE" --zone="$zone" \
      "${CREATE_FLAGS_BEFORE_DISK[@]}" \
      --create-disk="name=$INSTANCE,boot=yes,auto-delete=no,size=${disk_gb}GB,type=$BOOT_DISK_TYPE,source-snapshot=projects/$GCP_PROJECT/global/snapshots/$snapshot" \
      "${CREATE_FLAGS_AFTER_DISK[@]}" 2>&1)"; then
    on_failure "$zone" "$output"
    return 1
  fi
  echo "$output"
  for _ in $(seq 1 "$POLLS"); do
    [[ "$(instance_field "$zone" status)" == RUNNING ]] && return 0
    sleep "$POLL_SECONDS"
  done
  echo "error: $INSTANCE in $zone was created but is not RUNNING; nothing old was deleted" >&2
  exit 1
}

listed="$(instance_zones)"
if [[ -z "$listed" ]]; then
  echo "error: $INSTANCE does not exist; run scripts/gcp/create.sh" >&2
  exit 1
fi
if (( $(grep -c . <<<"$listed") > 1 )); then
  running="$(awk -F'\t' '$2 == "RUNNING" {print $1}' <<<"$listed")"
  if (( $(grep -c . <<<"$running") != 1 )); then
    echo "error: more than one $INSTANCE, and not exactly one RUNNING; resolve it by hand:" >&2
    sed 's/^/  /' <<<"$listed" >&2
    exit 1
  fi
  echo "=== $INSTANCE runs in $running: finishing an interrupted move" >&2
  finish "$running"
fi

home="$(cut -f1 <<<"$listed")"
log_pending_stop "$home"
# Whether every zone this run may try has said it does not offer the VM.
all_skipped() {
  local zone
  is_skipped "$home" || return 1
  $here && return 0
  for zone in "${ZONES[@]}"; do
    is_skipped "$zone" || return 1
  done
}

while true; do
  if ! is_skipped "$home" && try_start "$home"; then
    finish "$home"
  fi
  if ! $here; then
    take_snapshot "$home"
    for zone in "${ZONES[@]}"; do
      [[ "$zone" != "$home" ]] && ! is_skipped "$zone" || continue
      if try_create "$zone"; then
        finish "$zone"
      fi
    done
  fi
  if all_skipped; then
    report_skipped
    echo "error: no zone tried offers $MACHINE_TYPE with this configuration.${snapshot:+ Snapshot $snapshot is kept.}" >&2
    exit 1
  fi
  if out_of_time; then
    report_skipped
    echo "error: no capacity within --max-minutes $max_minutes.${snapshot:+ Snapshot $snapshot is kept; the next start.sh reuses it while the VM has not booted.}" >&2
    exit 1
  fi
  echo "=== No capacity anywhere tried; trying $home again in $WAIT_SECONDS s" >&2
  sleep "$WAIT_SECONDS"
done
