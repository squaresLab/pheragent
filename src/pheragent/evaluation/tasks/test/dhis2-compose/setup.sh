#!/bin/sh
set -eu
# DHIS2 (Java/Tomcat + PostgreSQL/PostGIS) is sized for an AWS VM (e.g. t3.large, 8 GiB RAM).
# Verify required base host prerequisites before starting a trial.
docker info >/dev/null 2>&1 || { echo "setup error: docker daemon is not running" >&2; exit 1; }
avail_kb=$(awk '/MemAvailable:/ {print $2}' /proc/meminfo 2>/dev/null || echo 0)
min_kb=$((4 * 1024 * 1024))
if [ "$avail_kb" -gt 0 ] && [ "$avail_kb" -lt "$min_kb" ]; then
  echo "setup error: DHIS2 requires >= 4 GiB available RAM (found $((avail_kb / 1024)) MiB); run on AWS t3.large+" >&2
  exit 1
fi
