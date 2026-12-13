#!/bin/sh
set -eu
# DIGIT Core + HCM requires a pre-provisioned multi-node AWS Kubernetes cluster
# (context: digit-hcm; docs.digit.org baseline: 4 nodes x 4 vCPU / 16 GiB RAM = 64 GiB RAM).
# Verify cluster reachability and Helm without provisioning any cloud infrastructure.
kubectl --context digit-hcm get nodes >/dev/null
helm version >/dev/null
