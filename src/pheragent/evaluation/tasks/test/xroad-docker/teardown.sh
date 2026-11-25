#!/bin/sh
set -eu
for id in $(docker ps -aq --filter "name=xroad") $(docker ps -aq --filter "publish=4000"); do
  if [ -n "$id" ]; then
    docker rm -f "$id" >/dev/null 2>&1 || true
  fi
done
