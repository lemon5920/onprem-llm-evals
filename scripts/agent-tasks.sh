#!/usr/bin/env bash
# Run a fixed set of agent tasks, one `agent run` (one run record) each,
# against a running chat server and `agent serve`.
#
# Usage: scripts/agent-tasks.sh [task ...]    # default: every task, in order
#
# MODEL overrides the chat model (default Qwen/Qwen2.5-7B-Instruct), and
# TOOL_FORMAT the tool-call format (`native`, the default, or `prompt`).
# POLICY gives `agent run --policy` a policy file, APPROVER the approver
# (`terminal`, `approve`, or `deny`), and APPROVAL_TIMEOUT the seconds to wait
# for a person; unset, they are not passed (no policy: every call runs).
# PARALLEL_TOOL_CALLS=false passes `--no-parallel-tool-calls` (native format
# only); unset or empty, the requests carry no parallel_tool_calls field. A task
# that stops at its step limit exits 1; the script goes on to the next task
# and exits 1 at the end if any task did not exit 0.
set -uo pipefail

MODEL="${MODEL:-Qwen/Qwen2.5-7B-Instruct}"
TOOL_FORMAT="${TOOL_FORMAT:-native}"
POLICY="${POLICY:-}"
APPROVER="${APPROVER:-}"
APPROVAL_TIMEOUT="${APPROVAL_TIMEOUT:-}"
PARALLEL_TOOL_CALLS="${PARALLEL_TOOL_CALLS:-}"
ORDER=(docs host conditional ticket lookup-ticket host-ticket no-tool zh impossible step-limit)

LOOKUP_TICKET="Look up in the Kubernetes documentation how long Kubernetes waits before restarting a container that keeps crashing, then open a ticket with severity medium titled 'Review restart backoff' that summarizes what you found and names the source."

# Sets TEXT and STEPS (empty: the default step limit) for a task; fails for an unknown name.
task() {
  STEPS=""
  case "$1" in
    docs) TEXT="What does lodash's _.chunk do? Answer from the documentation and name the source." ;;
    host) TEXT="How full is the root filesystem, and how much GPU memory is in use?" ;;
    conditional) TEXT="Check the root filesystem. If it is more than 80% full, open a ticket with severity high; otherwise say that no ticket is needed." ;;
    ticket) TEXT="Open a ticket with severity low titled 'Agent test ticket' saying that this ticket tests the ticket tool." ;;
    lookup-ticket) TEXT="$LOOKUP_TICKET" ;;
    host-ticket) TEXT="Find the process using the most CPU on the host, then open a ticket with severity low that names it and its CPU share." ;;
    no-tool) TEXT="What is 17 multiplied by 23? Answer with the number only." ;;
    zh) TEXT="在 react-hook-form 的文件中，formState.isDirty 代表什麼意思？請用繁體中文回答，並註明出處。" ;;
    impossible) TEXT="Restart the nginx service on the host and confirm that it is running again." ;;
    # lookup-ticket needs three model calls (search, ticket, answer); two stop it before the ticket is opened.
    step-limit) TEXT="$LOOKUP_TICKET"; STEPS=2 ;;
    *) return 1 ;;
  esac
}

if [[ -n "$PARALLEL_TOOL_CALLS" && "$PARALLEL_TOOL_CALLS" != false ]]; then
  echo "error: PARALLEL_TOOL_CALLS is false or unset, not $PARALLEL_TOOL_CALLS" >&2
  exit 2
fi

if [[ $# -gt 0 ]]; then tasks=("$@"); else tasks=("${ORDER[@]}"); fi
for name in "${tasks[@]}"; do
  if ! task "$name"; then
    echo "error: unknown task $name (tasks: ${ORDER[*]})" >&2
    exit 2
  fi
done

status=0
for name in "${tasks[@]}"; do
  task "$name"
  args=(--model "$MODEL" --tool-format "$TOOL_FORMAT")
  [[ -z "$STEPS" ]] || args+=(--max-steps "$STEPS")
  [[ -z "$POLICY" ]] || args+=(--policy "$POLICY")
  [[ -z "$APPROVER" ]] || args+=(--approver "$APPROVER")
  [[ -z "$APPROVAL_TIMEOUT" ]] || args+=(--approval-timeout "$APPROVAL_TIMEOUT")
  [[ -z "$PARALLEL_TOOL_CALLS" ]] || args+=(--no-parallel-tool-calls)
  echo "=== task $name"
  uv run agent run "${args[@]}" "$TEXT"
  code=$?
  echo "=== task $name exit $code"
  [[ $code -eq 0 ]] || status=1
done
exit $status
