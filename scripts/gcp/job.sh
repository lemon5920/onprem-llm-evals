#!/usr/bin/env bash
# Run a long command on the G2 VM so that it survives the SSH session, and wait
# for it from this machine.
#
# Usage: GCP_PROJECT=... GCP_ACCOUNT=... scripts/gcp/job.sh start NAME [--keepalive MINUTES] -- COMMAND ...
#        GCP_PROJECT=... GCP_ACCOUNT=... scripts/gcp/job.sh wait NAME [--interval SECONDS]
#        GCP_PROJECT=... GCP_ACCOUNT=... scripts/gcp/job.sh tail NAME [LINES]
#
# `start` runs COMMAND under nohup in ~/onprem-llm-evals on the VM, with uv on
# PATH, writing .server/jobs/NAME.log and, when it ends, its exit code to
# .server/jobs/NAME.exit. It first rearms the dead-man switch
# (scripts/gcp/keepalive.sh) with MINUTES, 120 by default: give a longer job
# more. `wait` polls over SSH until the job has ended, prints the end of its
# log, and exits with the job's exit code (3 when the VM stopped answering).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

action="${1:-}"
name="${2:-}"
if [[ -z "$action" || -z "$name" || ! "$name" =~ ^[A-Za-z0-9._-]+$ ]]; then
  sed -n '2,15p' "$0" >&2
  exit 2
fi
shift 2

zone="$(instance_zone)"
if [[ -z "$zone" ]]; then
  echo "error: $INSTANCE does not exist" >&2
  exit 1
fi
job=".server/jobs/$name"
on_vm() {
  gc compute ssh "$INSTANCE" --zone="$zone" --command="cd ~/onprem-llm-evals && $1"
}

case "$action" in
  start)
    keepalive=120
    while [[ $# -gt 0 && "$1" != "--" ]]; do
      case "$1" in
        --keepalive) keepalive="$2"; shift 2 ;;
        *) echo "error: unknown argument: $1" >&2; exit 2 ;;
      esac
    done
    [[ "${1:-}" == "--" ]] && shift
    if [[ $# -eq 0 ]]; then
      echo "error: no command after --" >&2
      exit 2
    fi
    "$(dirname "${BASH_SOURCE[0]}")/keepalive.sh" "$keepalive"
    command="$(printf '%q ' "$@")"
    inner="export PATH=\"\$HOME/.local/bin:\$PATH\"; $command; echo \$? > $job.exit"
    on_vm "mkdir -p .server/jobs
if [[ -f $job.pid && ! -f $job.exit ]] && kill -0 \"\$(cat $job.pid)\" 2>/dev/null; then
  echo 'error: job $name is still running' >&2; exit 1
fi
rm -f $job.exit
nohup setsid bash -c $(printf '%q' "$inner") > $job.log 2>&1 < /dev/null &
echo \$! > $job.pid
echo \"job $name started (pid \$!)\""
    ;;
  wait)
    interval=60
    if [[ "${1:-}" == --interval ]]; then interval="$2"; fi
    failures=0
    while true; do
      if state="$(on_vm "if [[ -f $job.exit ]]; then echo \"exit \$(cat $job.exit)\"; elif [[ -f $job.pid ]] && kill -0 \"\$(cat $job.pid)\" 2>/dev/null; then echo running; else echo lost; fi; tail -n 1 $job.log 2>/dev/null")"; then
        failures=0
        echo "$(date -u +%H:%M:%SZ) $name: $(tr '\n' ' ' <<<"$state")"
        case "$state" in
          exit*)
            on_vm "tail -n 40 $job.log"
            code="$(head -n 1 <<<"$state" | cut -d' ' -f2)"
            exit "$code"
            ;;
          lost*)
            echo "error: job $name is not running and left no exit code" >&2
            on_vm "tail -n 40 $job.log" || true
            exit 1
            ;;
        esac
      else
        failures=$(( failures + 1 ))
        if (( failures >= 5 )); then
          echo "error: $INSTANCE stopped answering SSH; check its status (the dead-man switch may have stopped it)" >&2
          gc compute instances list --filter="name=($INSTANCE)" || true
          exit 3
        fi
      fi
      sleep "$interval"
    done
    ;;
  tail)
    on_vm "tail -n ${1:-40} $job.log"
    ;;
  *)
    sed -n '2,15p' "$0" >&2
    exit 2
    ;;
esac
