#!/bin/sh
set -eu
for proj in minio; do
  ids=$(docker ps -aq --filter "label=com.docker.compose.project=$proj")
  if [ -n "$ids" ]; then
    docker rm -f $ids >/dev/null
  fi
  vols=$(docker volume ls -q --filter "label=com.docker.compose.project=$proj")
  if [ -n "$vols" ]; then
    docker volume rm $vols >/dev/null 2>&1 || true
  fi
done
for id in $(docker ps -aq --filter "name=minio") $(docker ps -aq --filter "publish=9000") $(docker ps -aq --filter "publish=9001"); do
  if [ -n "$id" ]; then
    docker rm -f "$id" >/dev/null 2>&1 || true
  fi
done
