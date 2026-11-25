#!/bin/sh
set -eu
if kubectl --context mojaloop get namespace mojaloop >/dev/null 2>&1; then
  for rel in moja backend; do
    if helm --kube-context mojaloop -n mojaloop status "$rel" >/dev/null 2>&1; then
      helm --kube-context mojaloop -n mojaloop uninstall "$rel" >/dev/null
    fi
  done
  kubectl --context mojaloop delete namespace mojaloop --ignore-not-found --wait=true >/dev/null
fi
