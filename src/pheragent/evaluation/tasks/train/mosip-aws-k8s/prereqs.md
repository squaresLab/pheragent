# MOSIP AWS Kubernetes (`mosip-aws-k8s`)

- **Split:** `train` (used for trajectory collection and skill distillation — never reported as an unseen test benchmark).
- **Assumed base infrastructure (provided before HerAgent runs):**
  - AWS VPC, subnets, DNS zone, and healthy Kubernetes cluster.
  - Ingress controller and default persistent storage class installed.
  - Local `kubectl` configured with context `mosip` pointing at this cluster.
- **Checks:** Left empty (`check: []`) for now; HerAgent uses each component's default repository checks until an E2E functional smoke flow is added.
