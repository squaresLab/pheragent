#!/bin/sh
set -eu
# OpenG2P (Odoo + PostgreSQL + Keycloak + Kafka + MinIO) requires a provisioned Kubernetes cluster (context: openg2p).
kubectl --context openg2p get nodes >/dev/null
helm version >/dev/null
