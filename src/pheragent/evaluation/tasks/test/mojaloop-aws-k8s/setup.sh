#!/bin/sh
set -eu
# Mojaloop requires a pre-provisioned AWS Kubernetes cluster (context: mojaloop, e.g. m5.2xlarge+ / 32 GiB RAM).
# Verify cluster reachability and Helm without provisioning any cloud infrastructure.
kubectl --context mojaloop get nodes >/dev/null
helm version >/dev/null
