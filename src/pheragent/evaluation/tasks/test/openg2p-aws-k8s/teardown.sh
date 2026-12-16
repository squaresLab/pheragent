#!/bin/sh
set -eu
if kubectl --context openg2p get namespace openg2p >/dev/null 2>&1; then
  for rel in $(helm --kube-context openg2p -n openg2p list -q 2>/dev/null || true); do
    helm --kube-context openg2p -n openg2p uninstall "$rel" >/dev/null 2>&1 || true
  done
  kubectl --context openg2p delete namespace openg2p --ignore-not-found --wait=true >/dev/null
fi
