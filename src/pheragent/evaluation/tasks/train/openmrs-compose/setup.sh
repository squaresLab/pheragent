#!/bin/sh
set -eu
docker info >/dev/null 2>&1 || { echo "setup error: docker daemon is not running" >&2; exit 1; }
avail_kb=$(awk '/MemAvailable:/ {print $2}' /proc/meminfo 2>/dev/null || echo 0)
min_kb=$((3 * 1024 * 1024))
if [ "$avail_kb" -gt 0 ] && [ "$avail_kb" -lt "$min_kb" ]; then
  echo "setup error: OpenMRS requires >= 3 GiB available RAM (found $((avail_kb / 1024)) MiB); run on AWS t3.large+" >&2
  exit 1
fi
