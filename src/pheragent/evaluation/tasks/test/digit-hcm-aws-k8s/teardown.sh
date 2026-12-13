#!/bin/sh
set -eu
for ns in egov backbone kafka-cluster es-cluster zookeeper-cluster playground; do
  if kubectl --context digit-hcm get namespace "$ns" >/dev/null 2>&1; then
    for rel in $(helm --kube-context digit-hcm -n "$ns" list -q 2>/dev/null || true); do
      helm --kube-context digit-hcm -n "$ns" uninstall "$rel" >/dev/null 2>&1 || true
    done
    kubectl --context digit-hcm delete namespace "$ns" --ignore-not-found --wait=true >/dev/null
  fi
done
