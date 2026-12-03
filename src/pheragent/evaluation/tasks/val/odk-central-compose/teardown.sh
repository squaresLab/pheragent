#!/bin/sh
set -eu
PROJECT=central
ids=$(docker ps -aq --filter "label=com.docker.compose.project=$PROJECT")
if [ -n "$ids" ]; then
  docker rm -f $ids >/dev/null
fi
vols=$(docker volume ls -q --filter "label=com.docker.compose.project=$PROJECT")
if [ -n "$vols" ]; then
  docker volume rm $vols >/dev/null 2>&1 || true
fi
nets=$(docker network ls -q --filter "label=com.docker.compose.project=$PROJECT")
if [ -n "$nets" ]; then
  docker network rm $nets >/dev/null 2>&1 || true
fi
for id in $(docker ps -aq --filter "publish=443") $(docker ps -aq --filter "publish=80"); do
  if [ -n "$id" ]; then
    docker rm -f "$id" >/dev/null 2>&1 || true
  fi
done
