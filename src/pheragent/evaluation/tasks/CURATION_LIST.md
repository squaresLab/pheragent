# Task Curation List (Temporary)

Strict three-way split between **Train** (trajectory collection, skill distillation), **Validation** (hyperparameter/retrieval/prompt tuning), and **Holdout Test** (unseen evaluation only — **never** used to train, distill skills, or tune prompts).

---

## Train Tasks (`tasks/train/`)

### Digital Public Goods (Gov / Health / Civil Registry / Social)
- [x] **MOSIP** (`mosip-aws-k8s`) — `https://github.com/mosip/mosip-infra.git` (`v1.2.1.1`) · Digital Identity · `aws-k8s`
- [x] **OpenCRVS** (`opencrvs-k8s`) — `https://github.com/opencrvs/opencrvs-core.git` (`v2.1.2`) + `opencrvs-countryconfig` · Civil Registration & Vital Statistics · `aws-k8s`
- [x] **OpenMRS** (`openmrs-compose`) — `https://github.com/openmrs/openmrs-distro-referenceapplication.git` · Health EMR · `docker-compose` (AWS `t3.large+`)
- [x] **OpenSPP** (`openspp-compose`) — `https://github.com/OpenSPP/OpenSPP2.git` · Social Protection (Odoo + Postgres/PostGIS, `--profile ui`) · `docker-compose` *(alt: legacy `OpenSPP/openspp-docker` via Invoke; no official K8s/Helm)*
- [x] **KoboToolbox** (`kobotoolbox-compose`) — `https://github.com/kobotoolbox/kobo-install.git` · Humanitarian/Civic Data DPG (Postgres + Mongo + Redis + KPI + KoBoCAT + Enketo, port 8080, `/service_health/`) · `cli-wizard` + `docker-compose` (AWS `t3.large+`)
- [x] **farmOS** (`farmos-compose`) — `https://github.com/farmOS/farmOS.git` · Agriculture DPG (Drupal/PHP + Postgres, port 8084) · `docker-compose`
- [x] **Moodle** (`moodle-compose`) — `https://github.com/moodlehq/moodle-docker.git` + `https://github.com/moodle/moodle.git` · Education DPG (PHP/Apache + Postgres via `bin/moodle-docker-compose`, port 8000) · `docker-compose`
- [x] **Decidim** (`decidim-compose`) — `https://github.com/decidim/docker.git` · Civic Democracy DPG (Ruby on Rails + Postgres + Redis, port 3000) · `docker-compose` *(no official K8s/Helm; native Rails gem requires Ruby + Postgres + Redis + Node/Yarn host stack)*

### General DevOps & Observability
- [x] **Umami** (`umami`) — `https://github.com/umami-software/umami.git` (`v3.4.1`) · Web Analytics (App + Postgres + secret wiring) · `docker-compose`
- [x] **OpenTelemetry Demo** (`opentelemetry-demo`) — `https://github.com/open-telemetry/opentelemetry-demo.git` (`d6fd782`) · 20+ Microservices + Observability · `docker-compose`
- [x] **Uptime Kuma** (`uptime-kuma-docker`, `uptime-kuma-native`) — `https://github.com/louislam/uptime-kuma.git` · Monitoring (App + Volume, port 3001) · `docker`, `native-node`
- [x] **Podinfo** (`podinfo-docker`, `podinfo-k8s-kustomize`, `podinfo-k8s-helm`) — `https://github.com/stefanprodan/podinfo.git` (`6.17.0`) · Microservice · `docker`, `k8s-kustomize`, `k8s-helm`
- [x] **Caddy** (`caddy-native`) — `https://github.com/caddyserver/caddy.git` (`v2.11.1`) · Native Go build from source + HTTP/admin API (ports 8088 & 2019) · `native-go`
- [x] **Terraform Local Docker** (`terraform-docker`) — `https://github.com/hashicorp-education/learn-terraform-docker-container.git` · IaC provisioning (NGINX on port 8000 via `kreuzwerker/docker`) · `terraform`
- [x] **ArgoCD** (`argocd-k8s`, `argocd-k8s-helm`) — `https://github.com/argoproj/argo-cd.git` & `https://github.com/argoproj/argo-helm.git` · GitOps Controller / CRDs (`argocd` ns, `applications.argoproj.io`) · `k8s-operator`, `k8s-helm` (`kind`)
- [x] **Paperless-ngx** (`paperless-ngx-compose`) — `https://github.com/paperless-ngx/paperless-ngx.git` · Document Management (Django + Postgres + Redis, port 8000) · `docker-compose` *(no official K8s/Helm; bare-metal requires system OCR/apt packages)*

---

## Validation Tasks (`tasks/val/`) — Tuning Only (Zero Overlap with Train or Test)
- [x] **MinIO** (`minio-docker`) — `https://github.com/minio/minio.git` · Object Storage (S3 API 9000 + Console 9001, `/minio/health/live`) · `docker`
- [x] **OpenHIM** (`openhim-compose`) — `https://github.com/jembi/openhim-core-js.git` · Health Interoperability Layer (Node + Mongo, HTTPS `/heartbeat` on 8080) · `docker-compose`
- [x] **ODK Central** (`odk-central-compose`) — `https://github.com/getodk/central.git` · Field Health / Civic Data Collection (submodules, `SSL_TYPE=selfsign`, Nginx + Node + Postgres) · `docker-compose`
- [x] **CloudNativePG** (`cloudnativepg-k8s`, `cloudnativepg-k8s-helm`) — `https://github.com/cloudnative-pg/cloudnative-pg.git` & `https://github.com/cloudnative-pg/charts.git` · Cloud-Native Postgres Operator / CRDs (`cnpg-system` + `pg-demo` `Cluster` CR) · `k8s-operator`, `k8s-helm` (`kind`)

---

## Holdout Test Tasks (`tasks/test/`) — NEVER TRAIN ON THESE

### Digital Public Goods (Gov / Health / Finance / Open Data)
- [x] **Mifos / Apache Fineract** (`mifos-fineract-compose`, `mifos-fineract-k8s`) — `https://github.com/apache/fineract.git` · Public benchmark task · Core Banking / Financial Inclusion · `docker-compose`, `k8s`
- [x] **DHIS2** (`dhis2-compose`, `dhis2-k8s-helm`) — `https://github.com/dhis2/docker-deployment.git` & `https://github.com/dhis2-sre/dhis2-core-chart.git` · National Health Analytics (HMIS + Postgres) · `docker-compose`, `k8s-helm`
- [x] **Bahmni** (`bahmni-compose`) — `https://github.com/Bahmni/bahmni-docker.git` · Hospital Information System (OpenMRS + Odoo) · `docker-compose` (AWS `t3.xlarge+`)
- [x] **X-Road** (`xroad-docker`) — `https://github.com/nordic-institute/X-Road.git` · Government Data Exchange Layer (Security Server, port 4000) · `docker` (AWS `t3.large+`)
- [x] **CKAN** (`ckan-compose`) — `https://github.com/ckan/ckan-docker.git` · National Open-Data Portal (NGINX 8443 + Solr + Postgres + Redis) · `docker-compose`
- [x] **Mojaloop** (`mojaloop-aws-k8s`) — `https://github.com/mojaloop/helm.git` · Real-Time Payments DPG (Kafka + MySQL + Mongo + Redis + umbrella Helm release `moja`) · `aws-k8s` (`helm`)

### General DevOps & Microservices
- [x] **Gitea** (`gitea-compose`) — `https://github.com/go-gitea/gitea.git` · Git Forge (App + Postgres, port 3000) · `docker-compose`
- [x] **Vaultwarden** (`vaultwarden-docker`) — `https://github.com/dani-garcia/vaultwarden.git` · Secrets/Password Manager (port 8082, `/alive`) · `docker`
- [x] **Online Boutique** (`online-boutique-k8s-kustomize`, `online-boutique-k8s-helm`) — `https://github.com/GoogleCloudPlatform/microservices-demo.git` · 11 Microservices + Ingress · `k8s-kustomize`, `k8s-helm` (`kind` / AWS `t3.large+`)
- [x] **NocoDB** (`nocodb-compose`) — `https://github.com/nocodb/nocodb.git` · Multi-Service App (Postgres, port 8080, `/api/v1/health`) · `docker-compose`

### Out-of-Distribution (OOD) DevOps Tools (Unseen in Train/Val)
- [x] **Example Voting App (Docker Swarm)** (`voting-app-swarm`) — `https://github.com/dockersamples/example-voting-app.git` · 5-Service Polyglot Swarm Stack (ports 5000 & 5001) · `docker-swarm` (local)
- [x] **Prometheus + node_exporter (Ansible)** (`prometheus-ansible`) — `https://github.com/prometheus-community/ansible.git` · Configuration Management / systemd (ports 9090 & 9100) · `ansible` (AWS Ubuntu VM)
