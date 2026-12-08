#!/bin/sh
set -eu
for proj in nocodb 2_pg 1_auto_upstall; do
  ids=$(docker ps -aq --filter "label=com.docker.compose.project=$proj")
  if [ -n "$ids" ]; then
    docker rm -f $ids >/dev/null
  fi
  vols=$(docker volume ls -q --filter "label=com.docker.compose.project=$proj")
  if [ -n "$vols" ]; then
    docker volume rm $vols >/dev/null
  fi
  nets=$(docker network ls -q --filter "label=com.docker.compose.project=$proj")
  if [ -n "$nets" ]; then
    docker network rm $nets >/dev/null
  fi
done
for id in $(docker ps -aq --filter "name=nocodb") $(docker ps -aq --filter "publish=8080"); do
  if [ -n "$id" ]; then
    docker rm -f "$id" >/dev/null 2>&1 || true
  fi
done
