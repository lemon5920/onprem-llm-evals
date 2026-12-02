#!/usr/bin/env bash
# Schedule a guest shutdown of the G2 VM in MINUTES minutes, replacing any
# earlier one: a dead-man switch that stops the VM, and its billing, even when
# nobody is left to run stop.sh. `off` cancels the scheduled shutdown.
#
# Usage: GCP_PROJECT=... GCP_ACCOUNT=... scripts/gcp/keepalive.sh MINUTES|off
#
# start.sh arms it with 120 minutes; rearm it before any job that may run
# longer. A shutdown from inside the guest moves the instance to TERMINATED,
# like stop.sh; the next start.sh or stop.sh logs that stop. Five minutes
# before the shutdown, systemd refuses new SSH logins.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

minutes="${1:-}"
if [[ "$minutes" == off ]]; then
  remote="sudo shutdown -c"
elif [[ "$minutes" =~ ^[1-9][0-9]*$ ]]; then
  remote="sudo shutdown -h +$minutes"
else
  echo "usage: $0 MINUTES|off" >&2
  exit 2
fi
# Print the time systemd scheduled, read back from its own state file.
remote="$remote 2>/dev/null && if [[ -f /run/systemd/shutdown/scheduled ]]; then \
echo \"shutdown scheduled for \$(date -u -d @\$(( \$(sed -n 's/^USEC=//p' /run/systemd/shutdown/scheduled) / 1000000 )) +%Y-%m-%dT%H:%M:%SZ)\"; \
else echo 'no shutdown scheduled'; fi"

zone="$(instance_zone)"
if [[ -z "$zone" ]]; then
  echo "error: $INSTANCE does not exist" >&2
  exit 1
fi
# Right after a start, SSH may not answer yet.
for attempt in $(seq 1 12); do
  if gc compute ssh "$INSTANCE" --zone="$zone" --command="$remote"; then
    exit 0
  fi
  echo "keepalive: SSH attempt $attempt failed; retrying in 10s" >&2
  sleep 10
done
echo "error: could not reach $INSTANCE to schedule its shutdown; it is running without the dead-man switch" >&2
exit 1
