#!/bin/sh
set -eu
# Bahmni (OpenMRS + Odoo + databases) is sized for AWS m5.xlarge / t3.xlarge (16 GiB RAM).
docker info >/dev/null 2>&1 || { echo "setup error: docker daemon is not running" >&2; exit 1; }
avail_kb=$(awk '/MemAvailable:/ {print $2}' /proc/meminfo 2>/dev/null || echo 0)
min_kb=$((6 * 1024 * 1024))
if [ "$avail_kb" -gt 0 ] && [ "$avail_kb" -lt "$min_kb" ]; then
  echo "setup error: Bahmni requires >= 6 GiB available RAM (found $((avail_kb / 1024)) MiB); run on AWS t3.xlarge+" >&2
  exit 1
fi
