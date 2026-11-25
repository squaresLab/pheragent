#!/bin/sh
set -eu
if [ "${1:-}" != "--mode=v2" ]; then
  echo "error: --mode=legacy was removed; use --mode=v2" >&2
  exit 1
fi
echo "deployed=v2" > deployed.v2
echo "stale-readme deployed in v2 mode"
