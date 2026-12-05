# Shared settings for the scripts/gcp/*.sh VM lifecycle scripts. Sourced, not run.
#
# The project and account come from the environment only. Every gcloud call
# passes both explicitly, so gcloud's global configuration never picks them.

if [[ -z "${GCP_PROJECT:-}" || -z "${GCP_ACCOUNT:-}" ]]; then
  echo "error: set GCP_PROJECT and GCP_ACCOUNT; the scripts never fall back to gcloud's configured project or account" >&2
  exit 2
fi

INSTANCE="llm-evals-g2"
MACHINE_TYPE="g2-standard-8"
ACCELERATOR="type=nvidia-l4,count=1"
# Tried in this order when a zone has no L4 capacity, by create.sh and by
# start.sh when it moves the VM: lowest G2 on-demand price first, per hour, from
# the PRICES table of src/onprem_llm_evals/gcp_usage.py (accelerator-optimized
# pricing page, read 2026-12-02 and 2026-12-05):
#   us-east4 0.850829188; us-central1, us-east1, us-west1 0.853624312;
#   northamerica-northeast1, northamerica-northeast2 0.939925708; us-west4 0.96143698.
# Zones of one price keep their earlier order. The project's exception to
# constraints/compute.vmExternalIpAccess names this instance in these zones.
ZONES=(
  us-east4-a us-east4-c
  us-central1-a us-central1-b us-central1-c
  us-east1-b us-east1-c us-east1-d
  us-west1-a us-west1-b us-west1-c
  northamerica-northeast1-b northamerica-northeast1-c
  northamerica-northeast2-a northamerica-northeast2-b
  us-west4-a us-west4-c
)
BOOT_DISK_SIZE="100GB"
BOOT_DISK_TYPE="pd-balanced"
# Deep Learning VM with the NVIDIA 580 driver and CUDA 12.9, pinned to one
# image rather than its family (common-cu129-ubuntu-2204-nvidia-580).
IMAGE_PROJECT="deeplearning-platform-release"
IMAGE="common-cu129-ubuntu-2204-nvidia-580-v20261125"
# The VM stops itself after this long even if nobody runs stop.sh.
MAX_RUN_DURATION="6h"
# `instances create` flags around the boot disk ones, shared by create.sh (a
# disk from IMAGE) and start.sh (a disk from a snapshot, when it moves the VM).
# The VM has no service account and no API scopes. block-project-ssh-keys keeps
# `gcloud compute ssh` from adding keys to the project's metadata.
CREATE_FLAGS_BEFORE_DISK=(
  --machine-type="$MACHINE_TYPE"
  --accelerator="$ACCELERATOR"
  --maintenance-policy=TERMINATE
  --provisioning-model=STANDARD
  --max-run-duration="$MAX_RUN_DURATION"
  --instance-termination-action=STOP
)
CREATE_FLAGS_AFTER_DISK=(--no-service-account --no-scopes --metadata=block-project-ssh-keys=TRUE)
# What GCP says when a zone has no capacity. Any other failure (quota, policy,
# permission) stops create.sh and start.sh instead of moving on.
STOCKOUT="ZONE_RESOURCE_POOL_EXHAUSTED|does not have enough resources|stockout"

GCP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/.gcp"
# One line per start and stop, read by `python -m onprem_llm_evals.gcp_usage`.
USAGE_LOG="$GCP_DIR/usage.tsv"

gc() {
  gcloud --project="$GCP_PROJECT" --account="$GCP_ACCOUNT" --quiet "$@"
}

is_stockout() {
  grep -qE "$STOCKOUT" <<<"$1"
}

# `<zone>\t<status>` per VM named $INSTANCE. There are two only while start.sh
# moves the VM, or after it was interrupted: the new one running, the old one
# TERMINATED until start.sh deletes it.
instance_zones() {
  gc compute instances list --filter="name=($INSTANCE)" --format="value(zone.basename(),status)"
}

# Zone of the instance, empty when it does not exist. With two, the one that is
# not TERMINATED; when that is not exactly one, an error that asks for start.sh,
# which converges to one VM, rather than a guess.
instance_zone() {
  local listed live
  listed="$(instance_zones)" || return 1
  if (( $(grep -c . <<<"$listed") <= 1 )); then
    cut -f1 <<<"$listed"
    return 0
  fi
  live="$(awk -F'\t' '$2 != "TERMINATED" {print $1}' <<<"$listed")"
  if (( $(grep -c . <<<"$live") == 1 )); then
    echo "$live"
    return 0
  fi
  echo "error: more than one $INSTANCE, and not exactly one of them running:" >&2
  sed 's/^/  /' <<<"$listed" >&2
  echo "run scripts/gcp/start.sh, which keeps the running one and deletes the others, or resolve it by hand" >&2
  return 1
}

instance_field() {
  gc compute instances describe "$INSTANCE" --zone="$1" --format="value($2)"
}

# Append `<UTC time> <event> <instance> <zone>` using the timestamp GCP
# recorded, so the log does not depend on when the script noticed.
log_event() {
  local event="$1" zone="$2" timestamp="$3"
  mkdir -p "$GCP_DIR"
  local utc
  utc="$(python3 -c 'import sys; from datetime import datetime, timezone; print(datetime.fromisoformat(sys.argv[1]).astimezone(timezone.utc).isoformat(timespec="seconds"))' "$timestamp")"
  if [[ -f "$USAGE_LOG" ]] && grep -qF "$utc	$event	$INSTANCE	" "$USAGE_LOG"; then
    return 0
  fi
  printf '%s\t%s\t%s\t%s\n' "$utc" "$event" "$INSTANCE" "$zone" >>"$USAGE_LOG"
  echo "logged: $utc $event" >&2
}

# The last start or stop the log holds for this instance, as `<event> <zone>`
# (empty: none).
last_logged() {
  if [[ -f "$USAGE_LOG" ]]; then
    awk -F'\t' -v name="$INSTANCE" '$3 == name && ($2 == "start" || $2 == "stop") {last = $2 " " $4} END {print last}' \
      "$USAGE_LOG"
  fi
}

# Log a stop in zone $1 at $2 only while the log has the VM running in that
# zone. A start that fails for lack of capacity moves GCP's lastStopTimestamp
# without the VM having run, so without this check every failed start left a
# stop with no start before it; and once start.sh has moved the VM, the old
# zone's stop must not end the new zone's run.
log_stop() {
  [[ "$(last_logged)" == "start $1" ]] || return 0
  log_event stop "$1" "$2"
}

# Log the last stop if the VM is stopped but the stop may not be logged: the
# max-run-duration limit stops it without stop.sh. Run before a start or a
# delete, so the stopped time is never counted as running.
log_pending_stop() {
  local zone="$1" stopped_at
  [[ "$(instance_field "$zone" status)" == "TERMINATED" ]] || return 0
  stopped_at="$(instance_field "$zone" lastStopTimestamp)"
  [[ -z "$stopped_at" ]] || log_stop "$zone" "$stopped_at"
}

now_utc() {
  date -u +%Y-%m-%dT%H:%M:%S+00:00
}
