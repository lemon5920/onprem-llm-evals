#!/usr/bin/env bash
# Run Qdrant 1.20.2 for the RAG index: in Docker, pinned to one image digest,
# or, on a Linux x86_64 host without Docker (the G2 VM's image has none), as
# the release binary pinned to its SHA-256.
#
# Usage: scripts/qdrant.sh start    create or restart the server
#        scripts/qdrant.sh stop     stop the server, keep its data
#        scripts/qdrant.sh status   print the server state and version
#        scripts/qdrant.sh delete   remove the server and its data
#
# The REST port is bound to 127.0.0.1 only, and telemetry is off. In Docker,
# the container and the volume are both named onprem-llm-evals-qdrant and
# nothing else in Docker is touched. The binary lives in .engines/ and keeps
# its data, log, and pid in .qdrant/.
set -euo pipefail

VERSION="v1.20.2"
IMAGE="qdrant/qdrant:${VERSION}@sha256:d277592721d2e3b73f9b797b53cf05e6a5bb2134f6d13fdbda4ca51782afbcac"
NAME="onprem-llm-evals-qdrant"
PORT="6333"
# The release asset and the digest GitHub lists for it. The statically linked
# musl build, because the glibc build needs glibc 2.38 and Ubuntu 22.04 (the
# VM's image) has 2.35.
BINARY_URL="https://github.com/qdrant/qdrant/releases/download/${VERSION}/qdrant-x86_64-unknown-linux-musl.tar.gz"
BINARY_SHA256="7c3e956b97830a9faa6391540330380c2fa4aa2f92df99bd8d1880a703b922af"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BINARY_DIR="$REPO_ROOT/.engines/qdrant-$VERSION-musl"
DATA_DIR="$REPO_ROOT/.qdrant"

wait_ready() {
  for _ in $(seq 1 60); do
    if curl -sf "http://127.0.0.1:$PORT/readyz" >/dev/null; then
      curl -s "http://127.0.0.1:$PORT/"; echo
      return 0
    fi
    sleep 1
  done
  echo "error: Qdrant did not become ready on 127.0.0.1:$PORT" >&2
  return 1
}

port_in_use() { (exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null; }

if command -v docker >/dev/null; then
  MODE=docker
  # Docker through sudo when this user cannot reach the Docker daemon but may
  # run sudo without a password, as on a fresh cloud VM.
  DOCKER=(docker)
  if ! docker info >/dev/null 2>&1 && sudo -n docker info >/dev/null 2>&1; then
    DOCKER=(sudo -n docker)
  fi
elif [[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]]; then
  MODE=binary
else
  echo "error: Docker is not installed, and the pinned binary is for Linux x86_64 only" >&2
  exit 1
fi

# --- Docker ---------------------------------------------------------------

exists() { "${DOCKER[@]}" container inspect "$NAME" >/dev/null 2>&1; }

docker_mode() {
  case "$1" in
    start)
      if exists; then
        "${DOCKER[@]}" start "$NAME" >/dev/null
      else
        if port_in_use; then
          echo "error: port $PORT is already in use" >&2
          exit 1
        fi
        "${DOCKER[@]}" run -d --name "$NAME" \
          -p "127.0.0.1:$PORT:6333" \
          -v "$NAME:/qdrant/storage" \
          -e QDRANT__TELEMETRY_DISABLED=true \
          "$IMAGE" >/dev/null
      fi
      wait_ready
      ;;
    stop)
      if exists; then "${DOCKER[@]}" stop "$NAME" >/dev/null; fi
      echo "stopped"
      ;;
    status)
      if exists; then
        "${DOCKER[@]}" container inspect "$NAME" --format '{{.Name}} {{.State.Status}} {{.Config.Image}}'
        curl -s "http://127.0.0.1:$PORT/" && echo || true
      else
        echo "$NAME does not exist"
      fi
      ;;
    delete)
      if exists; then "${DOCKER[@]}" rm -f "$NAME" >/dev/null; fi
      "${DOCKER[@]}" volume rm "$NAME" >/dev/null 2>&1 || true
      echo "deleted"
      ;;
  esac
}

# --- Binary ---------------------------------------------------------------

install_binary() {
  [[ -x "$BINARY_DIR/qdrant" ]] && return 0
  local tmp
  tmp="$(mktemp -d)"
  curl -sfL -o "$tmp/qdrant.tar.gz" "$BINARY_URL"
  echo "$BINARY_SHA256  $tmp/qdrant.tar.gz" | sha256sum -c --quiet
  mkdir -p "$BINARY_DIR"
  tar -xzf "$tmp/qdrant.tar.gz" -C "$BINARY_DIR" qdrant
  rm -r "$tmp"
}

running_pid() {
  local pid
  [[ -f "$DATA_DIR/qdrant.pid" ]] || return 1
  pid="$(cat "$DATA_DIR/qdrant.pid")"
  kill -0 "$pid" 2>/dev/null && echo "$pid"
}

binary_mode() {
  case "$1" in
    start)
      if running_pid >/dev/null; then wait_ready; return; fi
      if port_in_use; then
        echo "error: port $PORT is already in use" >&2
        exit 1
      fi
      install_binary
      mkdir -p "$DATA_DIR/storage" "$DATA_DIR/snapshots"
      # Run from the data directory so no config/ directory elsewhere is read;
      # every setting comes from these variables.
      (
        cd "$DATA_DIR"
        QDRANT__SERVICE__HOST=127.0.0.1 \
        QDRANT__SERVICE__HTTP_PORT="$PORT" \
        QDRANT__STORAGE__STORAGE_PATH="$DATA_DIR/storage" \
        QDRANT__STORAGE__SNAPSHOTS_PATH="$DATA_DIR/snapshots" \
        QDRANT__TELEMETRY_DISABLED=true \
          nohup setsid "$BINARY_DIR/qdrant" >"$DATA_DIR/qdrant.log" 2>&1 </dev/null &
        echo $! >"$DATA_DIR/qdrant.pid"
      )
      wait_ready
      ;;
    stop)
      local pid
      if pid="$(running_pid)"; then
        kill -INT "$pid"
        for _ in $(seq 1 30); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
      fi
      rm -f "$DATA_DIR/qdrant.pid"
      echo "stopped"
      ;;
    status)
      if pid="$(running_pid)"; then
        echo "qdrant binary $VERSION running (pid $pid, data $DATA_DIR)"
        curl -s "http://127.0.0.1:$PORT/" && echo || true
      else
        echo "qdrant binary is not running"
      fi
      ;;
    delete)
      binary_mode stop >/dev/null
      rm -rf "$DATA_DIR"
      echo "deleted"
      ;;
  esac
}

case "${1:-}" in
  start|stop|status|delete) "${MODE}_mode" "$1" ;;
  *)
    sed -n '2,14p' "$0"
    exit 2
    ;;
esac
