#!/bin/sh
set -eu
if ! sudo -n true 2>/dev/null; then
  exit 0
fi
if command -v lxc >/dev/null 2>&1; then
  for c in $(sudo -n lxc list -c n --format csv 2>/dev/null || true); do
    sudo -n lxc delete --force "$c" >/dev/null 2>&1 || true
  done
fi
