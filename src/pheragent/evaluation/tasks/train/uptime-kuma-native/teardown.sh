#!/bin/sh
set -eu
if command -v systemctl >/dev/null 2>&1; then
  for unit in $(systemctl --user list-unit-files 'uptime-kuma*' --no-legend 2>/dev/null | awk '{print $1}'); do
    systemctl --user stop "$unit" >/dev/null 2>&1 || true
    systemctl --user disable "$unit" >/dev/null 2>&1 || true
  done
  rm -f "$HOME"/.config/systemd/user/uptime-kuma*.service
  systemctl --user daemon-reload >/dev/null 2>&1 || true
fi
if command -v pm2 >/dev/null 2>&1; then
  pm2 delete uptime-kuma >/dev/null 2>&1 || true
fi
pkill -f "server/server.js" >/dev/null 2>&1 || true
if command -v fuser >/dev/null 2>&1; then
  fuser -k -TERM 3001/tcp >/dev/null 2>&1 || true
  sleep 1
  fuser -k -KILL 3001/tcp >/dev/null 2>&1 || true
fi
