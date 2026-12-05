#!/usr/bin/env bash
# Measure one engine and model on the NVIDIA GPU: start the server, wait until
# it answers, record what it loaded, run the default sweep, and stop it.
#
# Usage: scripts/bench-cuda.sh vllm|sglang MODEL [--ready-timeout SECONDS]
#                              [-- extra engine args]
#
# Everything goes to .server/bench/<UTC time>-<engine>-<model name>/:
#   serve.log  the server's output, from download to shutdown
#   sweep.log  the output of `uv run sweep --model MODEL`
#   bench.txt  one `key: value` line per fact, in order: the command, when the
#              server was ready and after how many seconds, the GPU memory in
#              use after a warmup request, after the sweep, and after the stop,
#              the server's own log lines on weights, KV cache, and load time,
#              the sweep id and exit code, and `outcome`.
# A server that exits before it answers, or never answers within the timeout
# (1200 s by default), is a result too: `outcome` says which, with the cause
# found in serve.log (out of GPU memory, no memory left for the KV cache, no
# C++ compiler, engine environment not installed), and the logs stay. The
# sweep records the KV cache capacity the server reports
# (environment.server.kv_cache).
#
# Starts nothing when the port (BENCH_PORT, 8000) already answers, when the
# engine's environment (.engines/<engine>-cuda) is not installed, or, for
# SGLang, when scripts/check-cxx.sh finds no working `g++` and `c++` (a VM
# rebuilt from the image has neither). Stops the server however the script
# ends. Exits 0 when the sweep ran with no failed request, 1 otherwise.
set -uo pipefail

PORT="${BENCH_PORT:-8000}"
READY_TIMEOUT=1200
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ $# -lt 2 || ! "$1" =~ ^(vllm|sglang)$ ]]; then
  sed -n '2,27p' "$0" >&2
  exit 2
fi
ENGINE="$1"
MODEL="$2"
shift 2
while [[ $# -gt 0 ]]; do
  case "$1" in
    --ready-timeout) READY_TIMEOUT="$2"; shift 2 ;;
    --) shift; break ;;
    *) echo "error: unknown argument: $1" >&2; exit 2 ;;
  esac
done
# Passed to the engine after the serve script's own `--`.
EXTRA=("$@")
extra_text=""
[[ $# -eq 0 ]] || extra_text=" -- $*"

BASE="http://127.0.0.1:$PORT"
if curl -s -o /dev/null --max-time 5 "$BASE/v1/models"; then
  echo "error: something already answers on port $PORT; stop it first" >&2
  exit 1
fi

if [[ ! -x "$REPO_ROOT/.engines/$ENGINE-cuda/bin/python" ]]; then
  echo "error: .engines/$ENGINE-cuda is not installed; run scripts/install-$ENGINE-cuda.sh" >&2
  exit 1
fi
if [[ "$ENGINE" == sglang ]] && ! "$REPO_ROOT/scripts/check-cxx.sh"; then
  exit 1
fi

DIR="$REPO_ROOT/.server/bench/$(date -u +%Y%m%dT%H%M%SZ)-$ENGINE-${MODEL##*/}"
mkdir -p "$DIR"
NOTE="$DIR/bench.txt"

note() {
  printf '%s: %s\n' "$1" "$2" | tee -a "$NOTE" >&2
}

gpu_memory() {
  if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader 2>&1 | head -n 1
  else
    echo "unknown (no nvidia-smi)"
  fi
}

# The server's own lines on weights, KV cache, and load time.
load_lines() {
  grep -E "Model loading took|Available KV cache memory|GPU KV cache size|Maximum concurrency for|Desired GPU memory utilization|init engine|Using .*LinearKernel|Load weight end|KV Cache is allocated|max_total_num_tokens=|Engine startup timings" \
    "$DIR/serve.log" | cut -c1-400
}

# Why a server that did not come up stopped, from its log.
cause() {
  if grep -qE "No available memory for the cache blocks|Not enough memory|increase --mem-fraction-static" "$DIR/serve.log"; then
    echo "no memory left for the KV cache"
  elif grep -qE "CUDA out of memory|OutOfMemoryError" "$DIR/serve.log"; then
    echo "out of GPU memory"
  elif grep -qE "(c\+\+|g\+\+): not found|cannot execute 'cc1plus'" "$DIR/serve.log"; then
    echo "no C++ compiler; run scripts/install-cxx.sh"
  elif grep -qE "bin/python not found; run scripts/install-" "$DIR/serve.log"; then
    echo "engine environment not installed"
  else
    echo "see serve.log"
  fi
}

note command "scripts/bench-cuda.sh $ENGINE $MODEL$extra_text"
note started "$(date -u +%FT%TZ)"
began=$(date +%s)

# In a session of its own, so the stop reaches the engine's worker processes.
launcher=()
if command -v setsid >/dev/null; then
  launcher=(setsid)
fi
${launcher[@]+"${launcher[@]}"} "$REPO_ROOT/scripts/serve-$ENGINE-cuda.sh" --model "$MODEL" --port "$PORT" \
  -- ${EXTRA[@]+"${EXTRA[@]}"} >"$DIR/serve.log" 2>&1 </dev/null &
pid=$!

# SIGTERM, which both engines shut down on; a background job of a script
# ignores SIGINT. SIGKILL after 60 s.
stop_server() {
  local target="$pid"
  [[ ${#launcher[@]} -eq 0 ]] || target="-$pid"
  if kill -0 "$pid" 2>/dev/null; then
    kill -TERM -- "$target" 2>/dev/null
    for _ in $(seq 1 60); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
    kill -KILL -- "$target" 2>/dev/null
  fi
  wait "$pid" 2>/dev/null
  for _ in $(seq 1 30); do curl -s -o /dev/null --max-time 2 "$BASE/v1/models" || break; sleep 1; done
  note gpu_memory_after_stop "$(gpu_memory)"
}
trap stop_server EXIT

ready=""
while (( $(date +%s) - began < READY_TIMEOUT )); do
  if ! kill -0 "$pid" 2>/dev/null; then
    wait "$pid"
    note server_exit "$?"
    break
  fi
  if curl -sf -o /dev/null --max-time 5 "$BASE/v1/models"; then
    ready=1
    break
  fi
  sleep 5
done
while IFS= read -r line; do note load "$line"; done < <(load_lines)
if [[ -z "$ready" ]]; then
  if kill -0 "$pid" 2>/dev/null; then
    note outcome "failed: not ready after $READY_TIMEOUT s ($(cause))"
  else
    note outcome "failed: the server exited before it was ready ($(cause))"
  fi
  tail -n 40 "$DIR/serve.log" >&2
  echo "logs: $DIR" >&2
  exit 1
fi
note ready "$(date -u +%FT%TZ)"
note ready_seconds "$(( $(date +%s) - began ))"

# One request before measuring: SGLang answers /v1/models before its own
# warmup request is done.
curl -s --max-time 300 "$BASE/v1/chat/completions" -H 'content-type: application/json' \
  -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"Say hello.\"}],\"max_tokens\":16,\"temperature\":0}" \
  >"$DIR/warmup.json"
note gpu_memory_after_warmup "$(gpu_memory)"

cd "$REPO_ROOT"
uv run sweep --model "$MODEL" --base-url "$BASE/v1" 2>&1 | tee "$DIR/sweep.log"
code=${PIPESTATUS[0]}
note sweep_id "$(sed -n 's/^sweep_id=\([^ ]*\).*/\1/p' "$DIR/sweep.log" | head -n 1)"
note sweep_exit "$code"
note gpu_memory_after_sweep "$(gpu_memory)"
if (( code == 0 )); then
  note outcome "measured"
else
  note outcome "failed: sweep exited $code"
fi
echo "logs: $DIR" >&2
exit $(( code == 0 ? 0 : 1 ))
