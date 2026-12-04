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
# Tried in order when a zone has no L4 capacity. The project's exception to
# constraints/compute.vmExternalIpAccess names this instance in these zones.
ZONES=(
  us-central1-a us-central1-b us-central1-c
  us-east1-b us-east1-c us-east1-d
  us-west1-a us-west1-b us-west1-c
  us-east4-a us-east4-c
  us-west4-a us-west4-c
  northamerica-northeast1-b northamerica-northeast1-c
  northamerica-northeast2-a northamerica-northeast2-b
)
BOOT_DISK_SIZE="100GB"
BOOT_DISK_TYPE="pd-balanced"
# Deep Learning VM with the NVIDIA 580 driver and CUDA 12.9, pinned to one
# image rather than its family (common-cu129-ubuntu-2204-nvidia-580).
IMAGE_PROJECT="deeplearning-platform-release"
IMAGE="common-cu129-ubuntu-2204-nvidia-580-v20261125"
# The VM stops itself after this long even if nobody runs stop.sh.
MAX_RUN_DURATION="6h"

GCP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/.gcp"
# One line per start and stop, read by `python -m onprem_llm_evals.gcp_usage`.
USAGE_LOG="$GCP_DIR/usage.tsv"

gc() {
  gcloud --project="$GCP_PROJECT" --account="$GCP_ACCOUNT" --quiet "$@"
}

# Zone of the instance, empty when it does not exist.
instance_zone() {
  gc compute instances list --filter="name=($INSTANCE)" --format="value(zone.basename())"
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

# Log the last stop if the VM is stopped but the stop may not be logged: the
# max-run-duration limit stops it without stop.sh. Run before a start or a
# delete, so the stopped time is never counted as running. log_event skips a
# stop that stop.sh already logged.
log_pending_stop() {
  local zone="$1" stopped_at
  [[ "$(instance_field "$zone" status)" == "TERMINATED" ]] || return 0
  stopped_at="$(instance_field "$zone" lastStopTimestamp)"
  [[ -z "$stopped_at" ]] || log_event stop "$zone" "$stopped_at"
}
