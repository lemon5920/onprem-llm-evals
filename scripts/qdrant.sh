#!/usr/bin/env bash
# Run Qdrant in Docker for the RAG index, pinned to one image digest.
#
# Usage: scripts/qdrant.sh start    create or restart the container
#        scripts/qdrant.sh stop     stop the container, keep its data
#        scripts/qdrant.sh status   print the container state and version
#        scripts/qdrant.sh delete   remove the container and its volume
#
# The REST port is bound to 127.0.0.1 only. The container and the volume are
# both named onprem-llm-evals-qdrant; nothing else in Docker is touched.
set -euo pipefail

VERSION="v1.20.2"
IMAGE="qdrant/qdrant:${VERSION}@sha256:d277592721d2e3b73f9b797b53cf05e6a5bb2134f6d13fdbda4ca51782afbcac"
NAME="onprem-llm-evals-qdrant"
PORT="6333"

# Docker through sudo when this user cannot reach the Docker daemon but may
# run sudo without a password, as on a fresh cloud VM.
DOCKER=(docker)
if ! docker info >/dev/null 2>&1 && sudo -n docker info >/dev/null 2>&1; then
  DOCKER=(sudo -n docker)
fi

exists() { "${DOCKER[@]}" container inspect "$NAME" >/dev/null 2>&1; }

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

case "${1:-}" in
  start)
    if exists; then
      "${DOCKER[@]}" start "$NAME" >/dev/null
    else
      if (exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null; then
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
  *)
    sed -n '2,10p' "$0"
    exit 2
    ;;
esac
