#!/bin/sh
set -eu
# Designed for a disposable Ubuntu VM (4+ GiB RAM) with passwordless sudo for Ansible + LXD.
command -v ansible-playbook >/dev/null 2>&1 || { echo "setup error: ansible-playbook is not installed (run on a disposable Ubuntu VM)" >&2; exit 1; }
sudo -n true 2>/dev/null || { echo "setup error: passwordless sudo is required (run on a disposable Ubuntu VM)" >&2; exit 1; }
avail_kb=$(awk '/MemAvailable:/ {print $2}' /proc/meminfo 2>/dev/null || echo 0)
min_kb=$((4 * 1024 * 1024))
if [ "$avail_kb" -gt 0 ] && [ "$avail_kb" -lt "$min_kb" ]; then
  echo "setup error: DHIS2 Ansible requires >= 4 GiB available RAM (found $((avail_kb / 1024)) MiB)" >&2
  exit 1
fi
