#!/bin/sh
set -eu
docker info >/dev/null 2>&1 || { echo "setup error: docker daemon is not running" >&2; exit 1; }
state=$(docker info --format '{{.Swarm.LocalNodeState}}' 2>/dev/null || echo inactive)
if [ "$state" != "active" ]; then
  docker swarm init --advertise-addr 127.0.0.1 >/dev/null
fi
