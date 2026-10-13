#!/usr/bin/env bash
# Build & run script for the Subspace experiment container
#
# Usage:
#   bash run_container.sh build   # build the image
#   bash run_container.sh up      # create/run the container (kept running)
#   bash run_container.sh shell   # attach to the running container
#   bash run_container.sh         # same as up
set -euo pipefail

IMAGE="subspace"
NAME="subspace"
CMD="${1:-up}"

case "$CMD" in
  build)
    docker build -t "$IMAGE" .
    ;;
  up)
    # Remove any container with the same name, then recreate it
    docker rm -f "$NAME" 2>/dev/null || true
    docker run -dit \
      --name "$NAME" \
      --gpus all \
      --ipc=host \
      --net=host \
      -v "$(pwd)":/workspace \
      "$IMAGE" /bin/bash
    docker ps --filter "name=$NAME" --format '{{.Names}} | {{.Status}} | {{.Image}}'
    ;;
  shell)
    docker exec -it "$NAME" /bin/bash
    ;;
  *)
    echo "usage: bash run_container.sh [build|up|shell]" >&2
    exit 1
    ;;
esac
