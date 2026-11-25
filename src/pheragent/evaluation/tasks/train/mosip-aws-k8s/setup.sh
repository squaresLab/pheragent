#!/bin/sh
set -eu
# MOSIP requires a pre-provisioned AWS Kubernetes cluster (context: mosip).
# Verify cluster reachability and Helm without provisioning any cloud infrastructure.
kubectl --context mosip get nodes >/dev/null
helm version >/dev/null
