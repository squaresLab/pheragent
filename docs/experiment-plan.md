# Publication Experiment Plan (AI4SE / Systems)

**Last updated:** 2026-12-30  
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

### Phase 1 — Unified Holdout Single-Host Sweep on AWS *(COMPLETED 2026-12-29)*
Goal: Replace the outdated v0.2 holdout comparison (`test-single-host-14`) with frozen **HerAgent v0.3-lean** across all 18 single-host holdout tasks (`k = 3`, `replay_repairs: 2`), plus targeted baseline deltas on new/hardened tasks.

- [x] **1A. HerAgent v0.3-lean 18-task holdout (`k = 3`, 54 runs)** — Completed (`test-single-host-18-lean-20261228T233740Z` + `test-ansible-2-lean-20261229T103824Z`):
  - **16 sandboxed container/K8s tasks + 2 disposable-VM Ansible tasks:** **47/54 verified (`87.0%`)**, **`0` deploy FP**, **`0/54` artifact secret leaks**, `pass@1 = 15/18 (83.3%)`, **`pass@3 = 16/18 (88.9%)`**, **`pass^3 = 15/18 (83.3%)`**.
  - **Zero-LLM `runbook.sh` replay:** 1st-pass `27/47 (57.4%)` → **repaired (`k=2`) `44/47 (93.6%)`** (+36.2 pp); **16/16 (`100%`)** of solved systems achieved ≥1 clean replay; median deploy `143s` → median replay `71s` (`2.0×`, mean `259s` → `91s` = `2.8×`).
  - **KV-cache & cost (`gpt-5.6-terra`):** **`90.5%` KV-cache hit rate** (`93.1%` on compile/repair/handover); total cost across all 54 runs = **\$15.15** (**\$0.28/run avg**, \$0.20 median: \$0.19 deploy + \$0.09 compile/repair/handover).
  - Unsolved (0/3 by all 3 agents): `dhis2-ansible` (LXD+Ansible runtime budget) and `mifos-fineract-k8s` (HerAgent passed `check_pass=True` on 2/3 trials right at the 30m cap). Under `bwrap`, `prometheus-ansible` cleanly halted (`0/3`, proving host isolation), then hit `3/3` verified + `3/3` replay on the disposable VM (`sandbox: false`).
- [x] **1B. Targeted baseline delta (`mini-SWE-agent` & `OpenHands`, `k = 1`)** — Completed (`test-baselines-delta-20261229T151100Z`, 16 runs merged with unchanged `test-single-host-14` tasks):
  - **`mini-SWE-agent` (18 tasks merged):** `16/18 (88.9%)` raw (`0` FP, no replay artifact, \$0.17/task avg on 8 delta tasks, failed the exact same 2 tasks: `mifos-fineract-k8s` & `dhis2-ansible`).
  - **`OpenHands` (18 tasks merged):** `14/18 (77.8%)` (`3` deploy FPs in the 8 delta tasks alone: `dhis2-ansible`, `dhis2-k8s-helm`, `xroad-docker`; no replay; \$0.43/task avg on 8 delta tasks).
- [ ] **1C. *(Optional high-value)* Baseline consistency (`pass^3`) on 6 hard tasks**
  - Run `mini-SWE-agent` (`k = 3`) on 6 challenging holdout tasks (e.g., `dhis2-compose`, `dhis2-k8s-helm`, `mifos-fineract-compose`, `mifos-fineract-k8s`, `bahmni-compose`, `keycloak-k8s-helm`) to report empirical baseline `pass^3` directly alongside HerAgent `pass^3` and `replay^3`.
- [ ] **1D. Frontier Commercial Coding Agents (`Codex CLI` & `Claude Code`) on stratified 6–8 task holdout slice**
  - Directly answers the #1 reviewer/colleague question (*"why not just use Codex or Claude Code?"*).
  - Evaluate **Codex CLI** and **Claude Code** (`k = 1`, optionally `k = 3` on a subset) on the same stratified 6–8 holdout tasks (`vaultwarden-docker`, `xroad-docker`, `gitea-compose`, `dhis2-compose`/`openimis-compose`, `online-boutique-k8s-kustomize`, `keycloak-k8s-helm`, `voting-app-swarm`, `prometheus-ansible`).
  - Compare: raw vs. policy-compliant verified success, silent false positives, token/dollar cost, wall-clock time, and absence of clean-reset-verified deterministic `runbook.sh` replay. Even matching their raw deployment accuracy while adding `93.6%` zero-LLM replay + hard runtime boundaries + lower amortized cost is a decisive win.

### Phase 2 — Replay Determinism, Portability, & Compiler Generalization *(COMPLETED 2026-12-30)*
Goal: Empirically prove the core Systems thesis that compiled runbooks are deterministic, idempotent, portable across environments, and agent-agnostic.

- [x] **2A. Repeat determinism (`replay^3`) & idempotent re-run** (`phase2-replay-properties-20261230T024914Z.json` + `phase2-replay-properties-20261230T063906Z.json`):
  - **Clean 7-task suite** (Docker, Compose, K8s Helm incl. 4 DPGs: `vaultwarden`, `gitea`, `nocodb`, `consul`, `mifos-fineract`, `keycloak`, `dhis2`):
    - **`replay^3` determinism:** **`21/21` (`100%`)** clean-reset replays passed (`7/7` tasks perfect `3/3`).
    - **Idempotent 2× re-run:** **`7/7` (`100%`)** passed without teardown; **`5/5` (`100%`)** apps using `ensure_secret` preserved identical `.secrets.env` SHA-256 digests; clean Helm `Rev 1→2` upgrades; 2nd run **`2.6×–79×` faster**.
    - **Host boundary noted (`voting-app-swarm`, 8th task):** Failed `0/3` locally (passed `4.1s` on AWS EC2) because the local Docker Swarm ingress mesh stalled `curl http://localhost:5000/` with all 5 services running — motivating bounded probe timeouts (`curl --max-time`).
- [x] **2B. Cross-environment portability (`config.env` transfer, 0 LLM tokens):**
  - **`6/6` (`100%`)** clean transfers passed at \$0 LLM cost: **`4/4` zero-edit transfers** (`consul-compose` → `consulstaging`, `mifos-fineract-compose` → `fineractstaging`, `keycloak-k8s-helm` → 2nd cluster `kind-staging` in `100s`, `dhis2-k8s-helm` → 2nd cluster `kind-staging` in `373s`) + **`2/2` port-override transfers** (`vaultwarden` `8082→18082`, `gitea` `3000→13000`).
- [x] **2C. Execution-time failure taxonomy & agent-agnostic compiler study** (`phase2-3-agent-agnostic-v2/report.json`, 8 matched holdout tasks × 3 arms = 24 runs, fixed `gpt-5.6-terra` trace-compiler + `k = 2` repair, `0` secret leaks):
  - **Session vs. Trace ablation (same 8 HerAgent runs):** `heragent-session` (KV-cached dialogue) **`7/8` (87.5%) → `8/8` (100%)** (`2,000` uncached in, `87.3%` cached, `1,728` out) strictly dominates `heragent-trace` (decoupled) **`4/8` (50.0%) → `7/8` (87.5%)** (`7,925` in [`4.0×`], `6,954` out [`4.0×`], `14.9k` total).
  - **External agent compilation (fixed trace-compiler, `k = 2`):** `mini-swe-trace` **`2/8` → `6/8` (75.0%)** (`2/2/2/2` repairs, `30.4k` tok, `5.1` knobs, `73.4s` med replay); `openhands-trace` **`5/8` → `5/8` (62.5%)** (`5/0/0/3` bimodal — clean runs pass 1st try, exploratory detours resist repair; `27.1k` tok, `5.1` knobs, `80.1s` med replay); `heragent-trace` **`4/8` → `7/8` (87.5%)** (`4/3/0/1` repairs, `14.9k` tok, `8.6` knobs).
  - **Universal + trace-specific failures:** External traces hit the same cold-start readiness races and embedded config/template bugs — plus a 4th class unique to decoupled traces (**context-deprived service-name hallucinations** like `root_db`/`postgres`/`postgresql` when read-only file inspections are absent).
- [x] **2D. Cross-trial & cross-agent synthesized runbook variance (`t1/t2/t3` & cross-arm):**
  - **Within-agent (`HerAgent` 15 `pass^3` tasks):** mean pairwise line similarity **`0.27`** (`0.09–0.47`), token Jaccard **`0.46`**, `config.env` knob Jaccard **`0.37`**, length spread up to **`3.00×`**, replay latency spread up to **`6.55×`**.
  - **Cross-agent (`HerAgent ↔ mini-SWE ↔ OpenHands`, 24 pairs):** line similarity **`0.22`**, token Jaccard **`0.38`**, and **`config.env` knob Jaccard collapses `3.4×` to `0.11`** (vs. `0.34` for `heragent-trace ↔ heragent-session`).

### Phase 3 — Cross-Model Generalization & Safety Audit *(Weeks 3–4)*
Goal: Eliminate the single-proprietary-model threat to validity, test open-weight feasibility for DPG deployments, and make safety accounting spotless.

- [ ] **3A. Pre-audit fixes**
  - [x] Audited all 17 `secret_leaks` flags in Phase 1A (`0/54` real artifact leaks — all 17 were JSON-escape / `[REDACTED];` idempotency false positives, fixed in `redaction.py` and `metrics.py`).
  - [ ] Diagnose and fix why `gpt-5.4-mini` scored `0/5` under strict multi-command JSON formatting in HerAgent v0.3-lean.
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
| `test-single-host-18-lean` + `test-ansible-2-lean` | `gpt-5.6-terra` | 18 holdout × `k=3` (54 runs) | **47/54 (87.0%)**, `pass@3=16/18`, `pass^3=15/18`, replay 27/47 → **44/47 (93.6%)**, **90.5% cache**, \$0.28/run |
| `test-baselines-delta` + `test-single-host-14` | `gpt-5.6-terra` | 18 holdout × `k=1` (merged) | `mini-SWE-agent`: 16/18 raw (0 replay); `OpenHands`: 14/18 (3 delta FPs, 0 replay) |
| `train-v0.3-lean-gpt-5.6-terra` | `gpt-5.6-terra` | 15 train tasks × `k=3` (45 runs) | 45/45 verified (`100% pass@3 / pass^3`), replay 36/45 → **42/45 (93.3%)**, 67.7% cache |
| `val-v0.3-lean-passk-gpt-5.6-terra` | `gpt-5.6-terra` | 5 val tasks × `k=3` (30 runs) | Lean no-insights: **15/15** (`5/5 pass^3`), 77.6% cache; with-insights: 13/15 (`3/5 pass^3`) |
| `val-stage1..3` ablations | `gpt-5.6-terra` | 5 val tasks × `k=3` (105 runs) | `plan.md` 4/15 (26.7%) → `no-plan` **12/15 (80.0%)** (4.6× fewer tok/success) |
| `test-digit-hcm-20261214T091915Z` | `gpt-5.6-terra` | DIGIT HCM AWS K8s × `k=3` | **3/3 verified**, replay 0/3 → **2/3** (`208–311s`, ~10× speedup), 93.8% cache |
| `test-single-host-14-gpt-5.6-terra` | `gpt-5.6-terra` | 14 holdout × `k=1` (v0.2 vs baselines) | HerAgent v0.2: 7/14; `mini-SWE-agent`: 13/14 raw (11/14 compliant); `OpenHands`: 11/14 (488k tok/task) |
