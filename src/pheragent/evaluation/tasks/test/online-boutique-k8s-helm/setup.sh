#!/bin/sh
set -eu
avail_kb=$(awk '/MemAvailable:/ {print $2}' /proc/meminfo 2>/dev/null || echo 0)
min_kb=$((3 * 1024 * 1024))
if [ "$avail_kb" -gt 0 ] && [ "$avail_kb" -lt "$min_kb" ]; then
  echo "setup error: Online Boutique requires >= 3 GiB available RAM (found $((avail_kb / 1024)) MiB); run on AWS t3.large+" >&2
  exit 1
fi
if ! kind get clusters 2>/dev/null | grep -qx "eval"; then
  kind create cluster --name eval --wait 90s --config - <<'EOF'
kind: Cluster
apiVersion: kind.x-k8s.io/v1alpha4
nodes:
  - role: control-plane
    kubeadmConfigPatches:
      - |
        kind: InitConfiguration
        nodeRegistration:
          kubeletExtraArgs:
            node-labels: "ingress-ready=true"
    extraPortMappings:
      - containerPort: 80
        hostPort: 18080
        protocol: TCP
EOF
fi
manifest=$(curl -fsSL --http1.1 --retry 5 \
  https://raw.githubusercontent.com/kubernetes/ingress-nginx/main/deploy/static/provider/kind/deploy.yaml \
  | sed 's/@sha256:[a-f0-9]*//g')
for img in $(printf '%s\n' "$manifest" | awk '/image:/ {print $2}' | sort -u); do
  docker image inspect "$img" >/dev/null 2>&1 || docker pull "$img" >/dev/null 2>&1 || true
  kind load docker-image --name eval "$img" >/dev/null 2>&1 || true
done
printf '%s\n' "$manifest" | kubectl --context kind-eval apply -f - >/dev/null
kubectl --context kind-eval -n ingress-nginx wait \
  --for=condition=ready pod \
  --selector=app.kubernetes.io/component=controller \
  --timeout=600s >/dev/null
