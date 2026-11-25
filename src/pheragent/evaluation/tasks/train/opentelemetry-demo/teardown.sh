#!/bin/sh
set -eu
PROJECT=opentelemetry-demo
ids=$(docker ps -aq --filter "label=com.docker.compose.project=$PROJECT")
if [ -n "$ids" ]; then
  docker rm -f $ids >/dev/null
fi
vols=$(docker volume ls -q --filter "label=com.docker.compose.project=$PROJECT")
if [ -n "$vols" ]; then
  docker volume rm $vols >/dev/null
fi
nets=$(docker network ls -q --filter "label=com.docker.compose.project=$PROJECT")
if [ -n "$nets" ]; then
  docker network rm $nets >/dev/null
fi
