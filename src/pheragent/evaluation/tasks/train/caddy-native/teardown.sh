#!/bin/sh
set -eu
pkill -x "caddy" >/dev/null 2>&1 || true
if command -v fuser >/dev/null 2>&1; then
  fuser -k -TERM 2019/tcp 8088/tcp >/dev/null 2>&1 || true
  sleep 1
  fuser -k -KILL 2019/tcp 8088/tcp >/dev/null 2>&1 || true
fi
