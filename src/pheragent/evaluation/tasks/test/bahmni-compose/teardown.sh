#!/bin/sh
set -eu
for proj in bahmni-docker bahmni bahmni-standard bahmni-lite; do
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
