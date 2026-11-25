#!/bin/sh
set -eu
# KoboToolbox (Postgres + Mongo + Redis + KPI + KoBoCAT + Enketo + NGINX)
# is sized for an AWS VM (e.g. t3.large, 8 GiB RAM) or a workstation with >= 4 GiB free RAM.
docker info >/dev/null 2>&1 || { echo "setup error: docker daemon is not running" >&2; exit 1; }
command -v python3 >/dev/null 2>&1 || { echo "setup error: python3 is not installed" >&2; exit 1; }
avail_kb=$(awk '/MemAvailable:/ {print $2}' /proc/meminfo 2>/dev/null || echo 0)
min_kb=$((4 * 1024 * 1024))
if [ "$avail_kb" -gt 0 ] && [ "$avail_kb" -lt "$min_kb" ]; then
  echo "setup error: KoboToolbox requires >= 4 GiB available RAM (found $((avail_kb / 1024)) MiB); run on AWS t3.large+" >&2
  exit 1
fi
