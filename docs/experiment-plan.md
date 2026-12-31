# Publication Experiment Plan (AI4SE / Systems)

**Last updated:** 2027-01-01  
**Paper scope:** Strictly autonomous Day-1 deployment (no human-in-the-loop claims in this paper; keep `init`/`ask`/`--step` for a separate follow-up).
**Presentation style:** NeRF-style (Mildenhall/Barron et al., CACM 2022) — one unifying representation shift, empirical failure taxonomy ("spectral bias"), minimal mechanisms, named baseline defects, and radical honesty on trade-offs.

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

### Phase 1 — Unified Holdout Single-Host Sweep on AWS *(COMPLETED 2026-12-31)*
Goal: Evaluate **HerAgent** (`k = 3`, `replay_repairs: 2`) against open-source and commercial coding agents across all 18 single-host holdout tasks.

- [x] **1A. HerAgent 18-task holdout (`gpt-5.6-terra`, `k = 3`, 54 runs)** — Completed (`test-single-host-18-lean-20261228T233740Z` + `test-ansible-2-lean-20261229T103824Z`):
  - **16 sandboxed container/K8s tasks + 2 disposable-VM Ansible tasks:** **47/54 verified (`87.0%`)**, **`0` deploy FP**, **`0/54` artifact secret leaks**, `pass@1 = 15/18 (83.3%)`, **`pass@3 = 16/18 (88.9%)`**, **`pass^3 = 15/18 (83.3%)`**.
  - **Zero-LLM `runbook.sh` replay:** 1st-pass `27/47 (57.4%)` → **repaired (`k=2`) `44/47 (93.6%)`** (+36.2 pp); **16/16 (`100%`)** of solved systems achieved ≥1 clean replay; median deploy `143s` → median replay `71s` (`2.0×`, mean `259s` → `91s` = `2.8×`).
  - **KV-cache & cost (`gpt-5.6-terra`):** **`90.5%` KV-cache hit rate** (`93.1%` on compile/repair/handover); `318k` tokens/run all-in, **\$0.22/run** (`\$12.13` across 54 runs using exact `mini-SWE` per-token pricing).
  - Unsolved (0/3): `dhis2-ansible` (LXD+Ansible runtime budget) and `mifos-fineract-k8s` (HerAgent passed `check_pass=True` on 2/3 trials right at the 30m cap). Under `bwrap`, `prometheus-ansible` cleanly halted (`0/3`, proving host isolation), then hit `3/3` verified + `3/3` replay on the disposable VM (`sandbox: false`).
- [x] **1B. Open-source coding agents (`mini-SWE-agent` & `OpenHands`, 18/18, `k = 1`)** — Completed (`test-baselines-delta-20261229T151100Z` merged with `test-single-host-14`):
  - **`mini-SWE-agent` (18/18):** `16/18 (88.9%)` raw (`14/18 = 77.8%` policy-compliant after host `/etc/gai.conf`+`ip6tables` and cluster-scoped CNPG violations), `0` FP, no replay, `163k` tok/run, **\$0.11/run** (`\$1.99` tot.).
  - **`OpenHands` (18/18):** `14/18 (77.8%)`, **`3` silent FPs** (`dhis2-ansible`, `dhis2-k8s-helm`, `xroad-docker`), no replay, `506k` tok/run, **\$0.34/run** (`\$6.13` tot.).
- [ ] **1C. *(Optional)* Baseline consistency (`pass^3`) on `mini-SWE-agent`**
- [x] **1D. Commercial frontier coding agents (`Codex CLI` & `Claude Code`, FULL 18/18, `k = 1`)** — Completed (`test-codex-8` + `test-codex-remaining-10`; `test-claude-code-8` + `test-claude-code-remaining-10` + `test-claude-code-remaining-4`):
  - **`Codex CLI` (`gpt-5.6-terra`, 18/18):** **`16/18 (88.9%)` raw**, **`15/18 (83.3%)` policy-compliant** (replaced `service/dhis2` with a fake `404` stub on `dhis2-k8s-helm`), **`2` silent FPs** (`dhis2-compose`, `bahmni-compose`), no replay, `746k` tok/run (`2.3×` HerAgent), `94.5%` cache, **\$0.32/run** (`\$5.77` tot.). Solved `mifos-fineract-k8s` (`14m`) and `dhis2-ansible`.
  - **`Claude Code` (`anthropic/claude-sonnet-4.6`, 18/18):** **`18/18 (100.0%)` raw**, **`17/18 (94.4%)` policy-compliant** (installed cluster-scoped CNPG into `cnpg-system` outside `dhis2` namespace), **`0` silent FPs**, no replay, **`1.94M` tok/run** (`6.1×` HerAgent), `97.8%` cache, **\$0.93/run** (`\$16.65` tot.; up to `\$5.96` on `dhis2-ansible`, `\$2.58` on `dhis2-k8s-helm`, `\$2.34` on `bahmni-compose`).

### Phase 2 — Replay Determinism, Portability, & Compiler Generalization *(COMPLETED 2026-12-30)*
Goal: Empirically prove the core Systems thesis that compiled runbooks are deterministic, idempotent, portable across environments, and agent-agnostic.

- [x] **2A. Repeat determinism (`replay^3`) & idempotent re-run** (`phase2-replay-properties-20261230T024914Z.json` + `phase2-replay-properties-20261230T063906Z.json`):
  - **Clean 7-task suite** (Docker, Compose, K8s Helm incl. 4 DPGs: `vaultwarden`, `gitea`, `nocodb`, `consul`, `mifos-fineract`, `keycloak`, `dhis2`):
    - **`replay^3` determinism:** **`21/21` (`100%`)** clean-reset replays passed (`7/7` tasks perfect `3/3`).
    - **Idempotent 2× re-run:** **`7/7` (`100%`)** passed without teardown; **`5/5` (`100%`)** apps using `ensure_secret` preserved identical `.secrets.env` SHA-256 digests; clean Helm `Rev 1→2` upgrades; 2nd run **`2.6×–79×` faster**.
    - **Host boundary noted (`voting-app-swarm`, 8th task):** Failed `0/3` locally (passed `4.1s` on AWS EC2) because the local Docker Swarm ingress mesh stalled `curl http://localhost:5000/` with all 5 services running — motivating bounded probe timeouts (`curl --max-time`).
- [x] **2B. Cross-environment portability (`config.env` transfer, 0 LLM tokens):**
  - **`6/6` (`100%`)** clean transfers passed at \$0 LLM cost: **`4/4` zero-edit transfers** (`consul-compose` → `consulstaging`, `mifos-fineract-compose` → `fineractstaging`, `keycloak-k8s-helm` → 2nd cluster `kind-staging` in `100s`, `dhis2-k8s-helm` → 2nd cluster `kind-staging` in `373s`) + **`2/2` port-override transfers** (`vaultwarden` `8082→18082`, `gitea` `3000→13000`).
- [x] **2C. Execution-time failure taxonomy & 5-harness agent-agnostic compiler study** (`phase2-3-agent-agnostic-v2/report.json`, 8 matched holdout tasks × **5 harnesses = 40 runs**, fixed `gpt-5.6-terra` trace-compiler + `k = 2` repair):
  - **Session vs. Trace ablation (same 8 HerAgent runs):** `heragent-session` (KV-cached dialogue) **`7/8` (87.5%) → `8/8` (100%)** (`2,000` uncached in, `87.3%` cached, `1,728` out) strictly dominates all decoupled trace arms (`~9×` less uncached input than external commercial traces).
  - **All 5 decoupled trace arms (fixed `gpt-5.6-terra`, `k = 2`, `30/40 = 75.0%` total):** `heragent-trace` **`4/8 → 7/8` (87.5%, `14.9k` tok, `8.6` knobs)**, `claude-code-trace` **`5/8 → 7/8` (87.5%, `18.5k` tok, `8.4` knobs)**, `mini-swe-trace` **`2/8 → 6/8` (75.0%, `30.4k` tok, `5.1` knobs)**, `codex-trace` **`4/8 → 5/8` (62.5%, `18.9k` tok, `7.4` knobs)**, `openhands-trace` **`5/8 → 5/8` (62.5%, `5/0/0/3` bimodal, `27.1k` tok, `5.1` knobs)**.
  - **Universal + trace-specific failures:** External traces hit the same cold-start readiness races and embedded config/template bugs — plus a 4th class unique to decoupled traces (**context-deprived hallucinations** such as `root_db`/`postgres` or missing Compose paths when read-only file inspections are absent).
- [x] **2D. Cross-trial & 5-harness cross-agent synthesized runbook variance:**
  - **Within-agent (`HerAgent` 15 `pass^3` tasks):** mean pairwise line similarity **`0.27`** (`0.09–0.47`), token Jaccard **`0.46`**, `config.env` knob Jaccard **`0.37`**, length spread up to **`3.00×`**, warm-cache replay latency spread up to **`2.25×`**.
  - **Cross-harness (all 5 harnesses, `n = 80` pairs):** line similarity **`0.23`**, token Jaccard **`0.40`**, and **`config.env` knob Jaccard drops `2.2×` to `0.17`** (`0.11` across the original 3-agent slice).

### Phase 3 — Cross-Model Generalization & Safety Audit *(COMPLETED 2026-12-31)*
Goal: Eliminate the single-proprietary-model threat to validity across frontier and open-weight families, test whether the Compilation Gap is model-independent, and make safety accounting spotless.

- [x] **3A. Pre-audit & harness-friction fixes**
  - [x] Audited all 17 `secret_leaks` flags in Phase 1A (`0/54` real artifact leaks — fixed in `redaction.py` and `metrics.py`).
  - [x] Added transport-only exponential backoff in `llm.py` (`429`/dropped-stream recovery without relaxing `max_attempts = 2` schema limits).
  - [x] Closed `finish`-gate verification loophole in `agent.py` (executes `run_acceptance_checks()` inside `finish` when `deployed=True` so weaker models cannot cite unrelated exit-0 commands as verification).
  - [x] Fixed cross-model harness frictions (`task.py`, `llm.py`, `agent.py`): raised `MAX_COMMANDS_PER_TURN` `6 → 12`, fed exact Pydantic validation errors back on schema retry without mutating history, returned `autonomous_mode_no_operator` feedback instead of aborting on `ask` in non-interactive mode, added Anthropic/OpenRouter `cache_control: {"type": "ephemeral"}` + `max_tokens = 16384` cap, and removed unsupported `json_object` `response_format` on Claude models.
- [x] **3B-1. Open-weight 18/18 evaluation (`HerAgent + Qwen3-Coder`, `openrouter/qwen/qwen3-coder`, `k = 1`, `replay_repairs: 2`)** — Completed (`test-qwen3-coder-16-lean` + `retry-10` + `ansible-2` + post-fix `friction-4-lean`):
  - **Initial (`7/18 = 38.9%`) → Post-friction-fix (`10/18 = 55.6%`):** Re-testing the 4 friction-hit tasks flipped **`3/4`** (`mifos-fineract-compose`, `nocodb-compose`, `online-boutique-k8s-kustomize`) immediately into verified + 100% zero-LLM replayable passes (`xroad-docker` ran full 45 cycles instead of aborting on `ask`).
  - **Final totals:** **`10/18` (`55.6%`)** verified across all 6 deployment tools, **`7/10` (`70.0%`)** clean zero-LLM replay (`5/10 = 50.0%` 1st-pass → `7/10 = 70.0%` repaired), `82.8%` KV cache, `306k` tok/run, **\$0.03–\$0.07/run** (\$0.46–\$1.26 clean 18-task API cost).
- [x] **3B-2. Frontier cross-family 18/18 evaluation (`HerAgent + claude-sonnet-4.6`, `openrouter/anthropic/claude-sonnet-4.6`, `k = 1`, `replay_repairs: 2`)** — Completed (`test-claude-sonnet-16-lean` + `remaining-7-lean` + `ansible-2-lean`):
  - **`12/18` (`66.7%`) policy-compliant verified**, **`0` silent FPs**, **`0` real artifact secret leaks**, **`11/12` (`91.7%`) clean zero-LLM replay** (`7/12 = 58.3%` 1st-pass → `11/12 = 91.7%` after `k = 2` repair; median replay `37.7s` vs. `175s` deploy), **`90.0%` KV cache**, `388k` tok/run (`5.0×` fewer tokens than Claude Code), **\$0.33–\$0.36/run** (\$6.00–\$6.52 total — `2.6×–2.8×` cheaper than Claude Code's \$16.65).
  - **Cross-model Compilation Gap confirmed across all 3 families:** `gpt-5.6-terra` (`57.4% → 93.6%`), `claude-sonnet-4.6` (`58.3% → 91.7%`), `Qwen3-Coder` (`50.0% → 70.0%`).
  - **Root-cause diagnosis of all 6 misses (harness–model co-design finding):** `bahmni-compose` (cyc 1 plain-text JSON multi-object self-simulation without native tool-use stop tokens), `dhis2-{compose,k8s-helm,ansible}` (all 3 stacks booted healthy, failed only unauthenticated `/api/system/ping` under strict namespace/cycle bounds with 0 FPs), `keycloak-k8s-helm` (cyc 35/35, 1 step short of reordering `ports[0]`), and `mifos-fineract-k8s` (30m runtime cap during final rollout).
  - Generated 3 minimalist publication charts in `paper/figures/`: `pareto_compliance_cost.png`, `compilation_gap_models.png`, `amortized_cost.png`.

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
| `test-single-host-18-lean` + `test-ansible-2-lean` | `gpt-5.6-terra` | 18 holdout × `k=3` (54 runs) | **47/54 (87.0%)**, `pass@3=16/18`, `pass^3=15/18`, replay 27/47 → **44/47 (93.6%)**, **90.5% cache**, \$0.22/run |
| `test-codex-8` + `remaining-10` | `gpt-5.6-terra` | 18 holdout × `k=1` | `16/18` raw (`15/18` compliant; `dhis2-k8s-helm` 404 stub), `2` FPs, `746k` tok/r, \$0.32/r, 0 replay |
| `test-claude-code-8` + `remaining-10` + `remaining-4` | `claude-sonnet-4.6` | 18 holdout × `k=1` | **`18/18` raw** (`17/18` compliant; CNPG scope), `0` FPs, `1.94M` tok/r (`97.8%` cache), \$0.93/r (\$16.65 tot.), 0 replay |
| `test-claude-sonnet-16` + `remaining-7` + `ansible-2` | `claude-sonnet-4.6` | 18 holdout × `k=1` | `12/18 (66.7%)` compliant, `0` FPs, replay `7/12 → 11/12 (91.7%)`, `90.0%` cache, `388k` tok/r, \$0.33–\$0.36/r |
| `test-qwen3-coder-16` + `retry-10` + `ansible-2` + `friction-4` | `qwen/qwen3-coder` | 18 holdout × `k=1` | `10/18 (55.6%)` across all 6 tools (up from 7/18), replay `5/10 → 7/10 (70.0%)`, `82.8%` cache, \$0.03–\$0.07/r |
| `test-baselines-delta` + `test-single-host-14` | `gpt-5.6-terra` | 18 holdout × `k=1` (merged) | `mini-SWE-agent`: `16/18` raw (`14/18` compliant), \$0.11/r; `OpenHands`: `14/18` (3 FPs), \$0.34/r |
| `train-v0.3-lean-gpt-5.6-terra` | `gpt-5.6-terra` | 15 train tasks × `k=3` (45 runs) | 45/45 verified (`100% pass@3 / pass^3`), replay 36/45 → **42/45 (93.3%)**, 67.7% cache |
| `val-v0.3-lean-passk-gpt-5.6-terra` | `gpt-5.6-terra` | 5 val tasks × `k=3` (30 runs) | Lean no-insights: **15/15** (`5/5 pass^3`), 77.6% cache; with-insights: 13/15 (`3/5 pass^3`) |
| `val-stage1..3` ablations | `gpt-5.6-terra` | 5 val tasks × `k=3` (105 runs) | `plan.md` 4/15 (26.7%) → `no-plan` **12/15 (80.0%)** (4.6× fewer tok/success) |
| `test-digit-hcm-20261214T091915Z` | `gpt-5.6-terra` | DIGIT HCM AWS K8s × `k=3` | **3/3 verified**, replay 0/3 → **2/3** (`208–311s`, ~10× speedup), 93.8% cache |
| `test-single-host-14-gpt-5.6-terra` | `gpt-5.6-terra` | 14 holdout × `k=1` (v0.2 vs baselines) | HerAgent v0.2: 7/14; `mini-SWE-agent`: 13/14 raw (11/14 compliant); `OpenHands`: 11/14 (488k tok/task) |
