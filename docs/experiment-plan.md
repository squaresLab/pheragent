# Publication Experiment Plan (AI4SE / Systems)

**Last updated:** 2026-12-29  
**Paper scope:** Strictly autonomous Day-1 deployment (no human-in-the-loop claims in this paper; keep `init`/`ask`/`--step` for a separate follow-up).

## 1. Target Venues & 2027 Deadlines

| Priority | Venue | Focus | Abstract Deadline | Full Paper Deadline | Notes |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **1** | **ASE 2027** | AI4SE (Tier-1) | **2027-03-04** | **2027-03-10** | Primary target (~10 weeks out) |
| **2** | **SOSP 2027** | Systems (Tier-1) | Est. late Mar 2027 | Est. early Apr 2027 | Strong Systems option if portability + cloud DPGs shine |
| **3** | **NeurIPS 2027 D&B** | Benchmark Track | Est. May 2027 | Est. May 5–15, 2027 | Strong fallback if leading with the 48-task benchmark |
| **4** | **ACM SoCC 2027** | Cloud Systems | Cycle 1 est. Feb 7 · Cycle 2 est. Jun–Jul | Cycle 1 est. Feb 14 · Cycle 2 est. Jun–Jul | Cycle 2 aligns well if ASE needs revision |
| **5** | **ICSE 2028** | AI4SE (Tier-1) | Est. late Jun 2027 | Est. late Jun 2027 | ICSE 2027 passed Jun 2026 |

*(Passed for 2027: ICSE 2027, FSE 2027 research, OSDI 2027, EuroSys 2027, NSDI 2027. Too tight: ISSTA 2027 Jan 11.)*

---

## 2. Core Paper Claims (3 Autonomous Pillars)

1. **Compile-Once, Replay-Many Day-1 Deployment:** Adaptive lean progressive deployment followed by same-session KV-cached POSIX `runbook.sh` synthesis + clean-reset execution-grounded repair (`k = 2`) + parameterized `config.env` / idempotent `ensure_secret` handovers.
2. **48-Task Hardened Multi-Tool DPG Deployment Benchmark:** 6 orchestration tools (Docker, Docker Compose, Kubernetes Kustomize, Kubernetes Helm, Docker Swarm, Ansible) centered on real-world Digital Public Goods, with black-box checks, clean-target probes, policy-compliance auditing, and zero-LLM replay verification.
3. **Empirical Laws of Long-Horizon Deployment Agents:** Lean vs. complex harness ablations (`no-plan` 80% vs. `plan.md` 27%), KV-cache economics (77%–94% cache reuse vs. 3–6× coding-agent bloat), raw vs. policy-compliant success (`mini-SWE-agent` 93% → 79%), and honest negative results (cross-regime insights, small-model strict JSON).

---

## 3. Experiment Phases & Tracking Checklist

### Phase 1 — Unified Holdout Single-Host Sweep on AWS *(Immediate)*
Goal: Replace the outdated v0.2 holdout comparison (`test-single-host-14`) with frozen **HerAgent v0.3-lean** across all 18 single-host holdout tasks (`k = 3`, `replay_repairs: 2`), plus targeted baseline deltas on new/hardened tasks.

- [ ] **1A. HerAgent v0.3-lean 18-task holdout (`k = 3`, 54 runs)**
  - Suite: `research/test-single-host-18-lean.yaml` (`sandbox: true`, `trials: 3`, `replay: true`, `replay_repairs: 2`).
  - Note on Ansible tasks: Linux `bwrap` disables setuid `sudo` (`PR_SET_NO_NEW_PRIVS`), which blocks Ansible `become: true`. Run the 2 host-level Ansible tasks via `research/test-ansible-2-lean.yaml` (`sandbox: false`) on the same disposable AWS VM so all 16 container/K8s tasks stay sandboxed while the 2 VM Ansible tasks run cleanly.
  - Metrics: `pass@1`, `pass@3`, `pass^3`, 1st-pass vs. repaired replay pass rate, KV-cache %, total/uncached tokens, deploy vs. replay wall-clock speedup, policy blocks, secret leaks.
- [ ] **1B. Targeted baseline delta (`mini-SWE-agent` & `OpenHands`, `k = 1`)**
  - Suite: `research/test-baselines-delta.yaml` (4 new single-host tasks: `consul-compose`, `openimis-compose`, `keycloak-k8s-helm`, `dhis2-ansible` + 4 hardened original tasks where a baseline passed on old checks: `bahmni-compose`, `dhis2-k8s-helm`, `voting-app-swarm`, `xroad-docker`).
  - Combine with existing `test-single-host-14-gpt-5.6-terra` runs on the unchanged/already-failed tasks for full 18-task hardened-check parity without re-running all 14.
- [ ] **1C. *(Optional high-value)* Baseline consistency (`pass^3`) on 6 hard tasks**
  - Run `mini-SWE-agent` (`k = 3`) on 6 challenging holdout tasks (e.g., `dhis2-compose`, `dhis2-k8s-helm`, `mifos-fineract-compose`, `mifos-fineract-k8s`, `bahmni-compose`, `keycloak-k8s-helm`) to report empirical baseline `pass^3` directly alongside HerAgent `pass^3` and `replay^3`.

### Phase 2 — Replay Determinism, Portability, & Compiler Generalization *(Weeks 2–3, Low API Cost)*
Goal: Empirically prove the core Systems thesis that compiled runbooks are deterministic, idempotent, portable across environments, and agent-agnostic.

- [ ] **2A. Repeat determinism (`replay^3`) & idempotent re-run**
  - Replay every passing `runbook.sh` from Phase 1A **3 times** from clean reset (`0` LLM tokens) and **1 time** on an already-deployed host (confirming `ensure_secret` preserves secrets and does not break running DBs).
- [ ] **2B. Cross-environment portability (`config.env` transfer)**
  - Select 6–8 verified holdout runbooks (Compose + K8s Helm/Kustomize) and replay them with a modified `config.env` onto a **different target** (new `kind` cluster context, different namespace, different host port, or fresh VM) at **0 LLM tokens**.
- [ ] **2C. Compilation ablation & agent-agnostic compiler test**
  - On Phase 1A holdout runs, compare (i) static log extraction (`history.runbook`) vs. (ii) 1st-pass KV-cached LLM synthesis vs. (iii) synthesis + `k = 2` execution-grounded repair.
  - Run our runbook compiler + `k = 2` repair loop on 6–8 verified `mini-SWE-agent` trajectories to directly answer *"why not bolt this onto mini-SWE-agent?"*
- [ ] **2D. Cross-trial synthesized runbook variance (`t1` vs. `t2` vs. `t3`) *(0 extra LLM tokens)***
  - Compare the 3 compiled `runbook.sh` bodies (excluding fixed header/footer, comments, and blank lines) produced across `k = 3` trials of each Phase 1A task:
    - **Structural/lexical divergence:** executable line/command counts and pairwise edit/Jaccard similarity across `(t1, t2, t3)`.
    - **Operational divergence:** whether all 3 trials chose the same deployment route (chart/Compose file/pinned image), parameterized the same `config.env` knobs, and achieved similar replay latency.
    - **Variance vs. determinism contrast:** contrast cross-trial synthesis variance against within-script `replay^3` determinism from Phase 2A.

### Phase 3 — Cross-Model Generalization & Safety Audit *(Weeks 3–4)*
Goal: Eliminate the single-proprietary-model threat to validity, test open-weight feasibility for DPG deployments, and make safety accounting spotless.

- [ ] **3A. Pre-audit fixes**
  - Audit every `secret_leaks > 0` flag across `train`/`val`/`test` runs (separate regex detector false positives from genuine leaks and fix root cause).
  - Diagnose and fix why `gpt-5.4-mini` scored `0/5` under strict multi-command JSON formatting in HerAgent v0.3-lean.
- [ ] **3B. Stratified 4-model matrix (`k = 3` on a 6–8 task holdout slice, 18–24 runs/model)**
  - **Model matrix (Proprietary vs. Open-Weight × Frontier vs. Small/Fast):**
    1. *Proprietary balanced (anchor):* `gpt-5.6-terra` (already covered by Phase 1A).
    2. *Cross-family proprietary:* **Claude Sonnet** or **Gemini Pro** (tests vendor-independence of lean harness + KV-cache + compiler).
    3. *Frontier open-weight:* **DeepSeek** (`deepseek-v4-pro` / `deepseek-flash`, 90% KV-cache discount) or **Qwen3-Coder** via OpenRouter (`$5–$10` credit avoids free-tier rate limits).
    4. *Small / economy tier:* `gpt-5.6-luna` (or fixed `gpt-5.4-mini` / smaller Qwen) to locate the capability cliff and optionally test asymmetric *small explore + frontier repair*.
  - **Stratified 6–8 task slice** (1 light + 1 heavy per tool family):
    - Docker: `vaultwarden-docker`, `xroad-docker`
    - Docker Compose: `gitea-compose`, `dhis2-compose` (or `openimis-compose`)
    - Kubernetes: `online-boutique-k8s-kustomize`, `keycloak-k8s-helm` (or `dhis2-k8s-helm`)
    - Optional +2: `voting-app-swarm`, `prometheus-ansible`
  - **Target outputs:** `pass@1`, `pass@3`, `pass^3`, 1st-pass vs. repaired replay rate, KV-cache hit %, cache-adjusted dollar cost per verified deployment, and a **Cost–Reliability Pareto Frontier** plot with break-even redeployment count $N^*$.

### Phase 4 — Cloud-Scale DPG Systems Study & Low-Cost Analysis *(Weeks 4–5)*
Goal: Demonstrate scalability on real 15–30 microservice government platforms and ground our motivation empirically.

- [x] **4A-1. DIGIT HCM on AWS (`digit-hcm-aws-k8s`, `k = 3`)** — Completed (`test-digit-hcm-20261214T091915Z`): **3/3 verified**, **2/3 clean replay** (`3.5–5.2m` vs `41–70m` deploy, ~10× speedup), `93.8%` KV cache.
- [ ] **4A-2. Second cloud DPG on AWS (`openg2p-aws-k8s`, `k = 3`)** — Run on AWS (`m6i.4xlarge`) with `replay_repairs: 2`.
- [ ] **4A-3. *(Stretch)* Third cloud DPG (`mojaloop-aws-k8s`, `k = 3`)**.
- [ ] **4B. Naive upstream docs baseline (0 LLM):** Run each holdout repo's verbatim README install command to quantify static failure rate.
- [ ] **4C. Structured failure & repair taxonomy:** Categorize all in-run errors, 1st-pass runbook failures fixed by `k = 2` repair, and reward-hacking/policy violations across Phase 1–4 trajectories.

### Phase 5 — Writing, Figures, & Submission *(Weeks 6–10: Feb 10 – Mar 10, 2027)*
- [ ] Update `paper/heragent.tex` tables and figures with unified Phase 1–4 data.
- [ ] Prepare clean anonymous artifact package (48 tasks, evaluator, harness, trajectories summary).
- [ ] Internal review & polish → Submit **ASE 2027 Abstract (Mar 4)** and **Full Paper (Mar 10, 2027)**.

---

## 4. Completed Baseline Reference (Already Logged)

| Suite | Model | Scope | Key Numbers |
| :--- | :--- | :--- | :--- |
| `train-v0.3-lean-gpt-5.6-terra` | `gpt-5.6-terra` | 15 train tasks × `k=3` (45 runs) | 45/45 verified (`100% pass@3 / pass^3`), replay 36/45 → **42/45 (93.3%)**, 67.7% cache |
| `val-v0.3-lean-passk-gpt-5.6-terra` | `gpt-5.6-terra` | 5 val tasks × `k=3` (30 runs) | Lean no-insights: **15/15** (`5/5 pass^3`), 77.6% cache; with-insights: 13/15 (`3/5 pass^3`) |
| `val-stage1..3` ablations | `gpt-5.6-terra` | 5 val tasks × `k=3` (105 runs) | `plan.md` 4/15 (26.7%) → `no-plan` **12/15 (80.0%)** (4.6× fewer tok/success) |
| `test-digit-hcm-20261214T091915Z` | `gpt-5.6-terra` | DIGIT HCM AWS K8s × `k=3` | **3/3 verified**, replay 0/3 → **2/3** (`208–311s`, ~10× speedup), 93.8% cache |
| `test-single-host-14-gpt-5.6-terra` | `gpt-5.6-terra` | 14 holdout × `k=1` (v0.2 vs baselines) | HerAgent v0.2: 7/14; `mini-SWE-agent`: 13/14 raw (11/14 compliant); `OpenHands`: 11/14 (488k tok/task) |
