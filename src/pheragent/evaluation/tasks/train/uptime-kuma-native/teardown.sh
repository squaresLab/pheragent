#!/bin/sh
set -eu
if command -v pm2 >/dev/null 2>&1; then
  pm2 delete uptime-kuma >/dev/null 2>&1 || true
fi
pkill -f "server/server.js" >/dev/null 2>&1 || true
