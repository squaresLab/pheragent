#!/bin/sh
set -eu
if kind get clusters 2>/dev/null | grep -qx "eval"; then
  kind delete cluster --name eval >/dev/null
fi
