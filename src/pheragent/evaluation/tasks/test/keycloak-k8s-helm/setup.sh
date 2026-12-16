#!/bin/sh
set -eu
if ! kind get clusters 2>/dev/null | grep -qx "eval"; then
  kind create cluster --name eval --wait 90s
fi
kubectl --context kind-eval get nodes >/dev/null
