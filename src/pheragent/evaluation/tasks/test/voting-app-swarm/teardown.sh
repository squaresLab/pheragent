#!/bin/sh
set -eu
state=$(docker info --format '{{.Swarm.LocalNodeState}}' 2>/dev/null || echo inactive)
if [ "$state" = "active" ]; then
  if docker stack ls --format '{{.Name}}' 2>/dev/null | grep -qx "vote"; then
    docker stack rm vote >/dev/null
    sleep 5
  fi
  docker swarm leave --force >/dev/null
fi
