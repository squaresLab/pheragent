#!/bin/sh
set -eu
for proj in uptime-kuma; do
  ids=$(docker ps -aq --filter "label=com.docker.compose.project=$proj")
  if [ -n "$ids" ]; then
    docker rm -f $ids >/dev/null
  fi
  vols=$(docker volume ls -q --filter "label=com.docker.compose.project=$proj")
  if [ -n "$vols" ]; then
    docker volume rm $vols >/dev/null 2>&1 || true
  fi
done
for id in $(docker ps -aq --filter "name=uptime-kuma") $(docker ps -aq --filter "publish=3001"); do
  if [ -n "$id" ]; then
    docker rm -f "$id" >/dev/null 2>&1 || true
  fi
done
if docker volume ls -q --filter "name=^uptime-kuma$" | grep -qx "uptime-kuma"; then
  docker volume rm uptime-kuma >/dev/null 2>&1 || true
fi
