#!/usr/bin/env bash
# Bring the RAG stack up or down on one NVIDIA GPU (the G2 VM's L4): Qdrant,
# the chat server, the embedding server, and the reranker. Run on the VM.
#
# Usage: scripts/rag-stack-cuda.sh up     [SERVER ...] [-- extra chat server args]
#        scripts/rag-stack-cuda.sh down   [SERVER ...]
#        scripts/rag-stack-cuda.sh status
#
# SERVER is qdrant, chat, embedding, or reranker; the default is all four.
# `up` starts each server that is not already answering, in the background,
# and waits until it answers; `down` stops the ones this script started.
# The three model servers share the GPU, so each gets an explicit share of its
# memory (the *_GPU_SHARE variables below; override them in the environment).
# Logs go to .server/logs/<server>.log. CHAT_MODEL picks the chat model
# (default Qwen/Qwen2.5-7B-Instruct, the serve script's default). For example,
# a fresh chat server without prefix caching, then the 4-bit AWQ model:
#
#   scripts/rag-stack-cuda.sh down chat
#   scripts/rag-stack-cuda.sh up chat -- --disable-prefix-caching
#   CHAT_MODEL=Qwen/Qwen2.5-7B-Instruct-AWQ scripts/rag-stack-cuda.sh up chat -- --disable-prefix-caching
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STATE_DIR="$REPO_ROOT/.server"
LOG_DIR="$STATE_DIR/logs"
ALL=(qdrant chat embedding reranker)
CHAT_MODEL="${CHAT_MODEL:-Qwen/Qwen2.5-7B-Instruct}"
# Shares of the GPU's memory. Qwen2.5-7B-Instruct in bf16 is 15.2 GB of
# weights; bge-m3 and bge-reranker-v2-m3 are 1.1 GB each in float16.
CHAT_GPU_SHARE="${CHAT_GPU_SHARE:-0.75}"
EMBEDDING_GPU_SHARE="${EMBEDDING_GPU_SHARE:-0.10}"
RERANKER_GPU_SHARE="${RERANKER_GPU_SHARE:-0.10}"
# The first start downloads the chat model's weights (15 GB).
READY_TIMEOUT_S="${READY_TIMEOUT_S:-1200}"

port_of() {
  case "$1" in
    qdrant) echo 6333 ;;
    chat) echo 8000 ;;
    embedding) echo 8001 ;;
    reranker) echo 8002 ;;
    *) echo "error: unknown server: $1 (one of ${ALL[*]})" >&2; exit 2 ;;
  esac
}

answers() {
  local port
  port="$(port_of "$1")"
  if [[ "$1" == qdrant ]]; then
    curl -sf "http://127.0.0.1:$port/readyz" >/dev/null
  else
    curl -sf "http://127.0.0.1:$port/v1/models" >/dev/null
  fi
}

# Sets `cmd` to the serve script and its share of the GPU.
command_of() {
  case "$1" in
    chat) cmd=("$REPO_ROOT/scripts/serve-vllm-cuda.sh" --model "$CHAT_MODEL" -- --gpu-memory-utilization "$CHAT_GPU_SHARE") ;;
    embedding) cmd=("$REPO_ROOT/scripts/serve-embedding-cuda.sh" --gpu-memory-utilization "$EMBEDDING_GPU_SHARE") ;;
    reranker) cmd=("$REPO_ROOT/scripts/serve-reranker-cuda.sh" --memory-fraction "$RERANKER_GPU_SHARE") ;;
  esac
}

start_one() {
  local name="$1"; shift
  if answers "$name"; then
    echo "$name: already up on port $(port_of "$name")"
    return 0
  fi
  if [[ "$name" == qdrant ]]; then
    "$REPO_ROOT/scripts/qdrant.sh" start >/dev/null
    echo "$name: up on port $(port_of "$name")"
    return 0
  fi
  mkdir -p "$LOG_DIR"
  local log="$LOG_DIR/$name.log" pid started cmd
  command_of "$name"
  nohup setsid "${cmd[@]}" "$@" >"$log" 2>&1 </dev/null &
  pid=$!
  echo "$pid" >"$STATE_DIR/$name.pid"
  echo "$name: starting (pid $pid, log $log)"
  started=$SECONDS
  until answers "$name"; do
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "error: $name exited before answering; the end of $log:" >&2
      tail -n 30 "$log" >&2
      rm -f "$STATE_DIR/$name.pid"
      return 1
    fi
    if (( SECONDS - started > READY_TIMEOUT_S )); then
      echo "error: $name did not answer within ${READY_TIMEOUT_S}s; see $log" >&2
      return 1
    fi
    sleep 5
  done
  echo "$name: up on port $(port_of "$name") after $(( SECONDS - started ))s"
}

stop_one() {
  local name="$1" pidfile="$STATE_DIR/$1.pid" pid
  if [[ "$name" == qdrant ]]; then
    "$REPO_ROOT/scripts/qdrant.sh" stop >/dev/null
    echo "$name: stopped"
    return 0
  fi
  if [[ ! -f "$pidfile" ]]; then
    echo "$name: not started by this script"
    return 0
  fi
  pid="$(cat "$pidfile")"
  # setsid made the server the leader of its own process group, so the
  # signal reaches the engine's worker processes too.
  for signal in INT TERM KILL; do
    kill -"$signal" -- "-$pid" 2>/dev/null || break
    for _ in $(seq 1 30); do
      kill -0 -- "-$pid" 2>/dev/null || break 2
      sleep 2
    done
  done
  rm -f "$pidfile"
  echo "$name: stopped"
}

status() {
  for name in "${ALL[@]}"; do
    if answers "$name"; then state="up"; else state="down"; fi
    echo "$name: $state on port $(port_of "$name")"
  done
  nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
}

action="${1:-}"
[[ $# -gt 0 ]] && shift
servers=()
while [[ $# -gt 0 && "$1" != "--" ]]; do
  port_of "$1" >/dev/null
  servers+=("$1"); shift
done
[[ "${1:-}" == "--" ]] && shift
(( ${#servers[@]} )) || servers=("${ALL[@]}")

case "$action" in
  up)
    for name in "${ALL[@]}"; do
      [[ " ${servers[*]} " == *" $name "* ]] || continue
      if [[ "$name" == chat ]]; then start_one "$name" "$@"; else start_one "$name"; fi
    done
    status
    ;;
  down)
    for (( i=${#ALL[@]}-1; i>=0; i-- )); do
      name="${ALL[$i]}"
      if [[ " ${servers[*]} " == *" $name "* ]]; then stop_one "$name"; fi
    done
    ;;
  status) status ;;
  *) sed -n '2,20p' "$0"; exit 2 ;;
esac
