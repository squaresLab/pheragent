#!/bin/sh
set -eu
for project in kobofe kobobe kobomaintenance; do
  ids=$(docker ps -aq --filter "label=com.docker.compose.project=$project")
  if [ -n "$ids" ]; then
    docker rm -f $ids >/dev/null
  fi
  vols=$(docker volume ls -q --filter "label=com.docker.compose.project=$project")
  if [ -n "$vols" ]; then
    docker volume rm $vols >/dev/null 2>&1 || true
  fi
  nets=$(docker network ls -q --filter "label=com.docker.compose.project=$project")
  if [ -n "$nets" ]; then
    docker network rm $nets >/dev/null 2>&1 || true
  fi
done
by_port=$(docker ps -aq --filter "publish=8080")
if [ -n "$by_port" ]; then
  docker rm -f $by_port >/dev/null 2>&1 || true
fi
