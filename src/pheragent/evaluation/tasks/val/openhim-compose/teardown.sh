#!/bin/sh
set -eu
for proj in openhim-core-js openhim; do
  ids=$(docker ps -aq --filter "label=com.docker.compose.project=$proj")
  if [ -n "$ids" ]; then
    docker rm -f $ids >/dev/null
  fi
  vols=$(docker volume ls -q --filter "label=com.docker.compose.project=$proj")
  if [ -n "$vols" ]; then
    docker volume rm $vols >/dev/null 2>&1 || true
  fi
  nets=$(docker network ls -q --filter "label=com.docker.compose.project=$proj")
  if [ -n "$nets" ]; then
    docker network rm $nets >/dev/null 2>&1 || true
  fi
done
for id in $(docker ps -aq --filter "name=openhim-core") $(docker ps -aq --filter "publish=8080"); do
  if [ -n "$id" ]; then
    docker rm -f "$id" >/dev/null 2>&1 || true
  fi
done
