#!/bin/sh
set -eu
docker info >/dev/null 2>&1 || { echo "setup error: docker daemon is not running" >&2; exit 1; }
command -v helm >/dev/null 2>&1 || { echo "setup error: helm is not installed" >&2; exit 1; }
if ! kind get clusters 2>/dev/null | grep -qx "eval"; then
  kind create cluster --name eval --wait 90s >/dev/null
fi
