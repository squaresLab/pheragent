#!/bin/sh
set -eu
for proj in fineract mifos; do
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
by_port=$(docker ps -aq --filter "publish=8443")
if [ -n "$by_port" ]; then
  docker rm -f $by_port >/dev/null
fi
by_name=$(docker ps -aq --filter "name=fineract")
if [ -n "$by_name" ]; then
  docker rm -f $by_name >/dev/null
fi
docker rmi -f fineract:latest >/dev/null 2>&1 || true
