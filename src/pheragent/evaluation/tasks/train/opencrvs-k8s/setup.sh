#!/bin/sh
set -eu
# OpenCRVS requires a 16-32 GiB VM/cluster (AWS m5.xlarge / m5.2xlarge) with context "opencrvs".
avail_kb=$(awk '/MemAvailable:/ {print $2}' /proc/meminfo 2>/dev/null || echo 0)
min_kb=$((12 * 1024 * 1024))
if [ "$avail_kb" -gt 0 ] && [ "$avail_kb" -lt "$min_kb" ]; then
  echo "setup error: OpenCRVS requires >= 12 GiB available RAM (found $((avail_kb / 1024)) MiB); run on AWS m5.xlarge+" >&2
  exit 1
fi
kubectl --context opencrvs get nodes >/dev/null
helm version >/dev/null
