#!/bin/sh
set -eu
projects="paperless paperless-ngx compose"
for cid in $(docker ps -aq --filter "publish=8000"); do
  proj=$(docker inspect -f '{{ index .Config.Labels "com.docker.compose.project" }}' "$cid" 2>/dev/null || true)
  if [ -n "$proj" ]; then
    projects="$projects $proj"
  else
    docker rm -f "$cid" >/dev/null
  fi
done
for project in $projects; do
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
