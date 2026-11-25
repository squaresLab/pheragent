#!/bin/sh
set -eu
ids=$(docker ps -aq --filter "label=com.docker.compose.project=podinfo")
if [ -n "$ids" ]; then
  docker rm -f $ids >/dev/null
fi
named=$(docker ps -aq --filter "name=podinfo")
if [ -n "$named" ]; then
  docker rm -f $named >/dev/null
fi
by_port=$(docker ps -aq --filter "publish=9898")
if [ -n "$by_port" ]; then
  docker rm -f $by_port >/dev/null
fi
