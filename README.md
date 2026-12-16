# pheragent

HerAgent has two workflows:

- `pheragent init` and `pheragent deploy` draft a verified task specification,
  deploy a source-defined system onto live infrastructure (Docker, Docker
  Compose, Kubernetes/Helm, or native Linux/macOS), and compile the verified
  steps into a reusable, LLM-free handover bundle (`runbook.sh`,
  `config.env.example`, and `HANDOVER.md`).
- `pheragent plan`, `build`, and `build-projects` are the original Docker
  environment-setup workflow.

## Requirements

- `uv` and Python 3.12 or newer (macOS or Linux)
- An OpenAI-compatible API key (`OPENAI_API_KEY` in `.env` or environment)
- The target tools needed by the system, such as `docker`, `kubectl`, and `helm`
- Optional on Linux: `bwrap` (bubblewrap) for per-run command sandboxing (disabled automatically on macOS)

### Install for operators (macOS or Linux)

```bash
uv tool install --python 3.12 git+https://github.com/squaresLab/pheragent.git@staging
```

### Install for local development

```bash
uv sync --python 3.12
uv run pytest -q
uv run ruff check .
```

## Progressive deployment

### 1. Draft and review a task file (`pheragent init`)

Start from any Git repository URL or local directory. `pheragent init` inspects
a bounded read-only snapshot of the repository (tree, `README`, Compose/Helm
files), drafts a `task.yaml`, and runs an independent critic pass to audit
safety constraints and acceptance checks (rejecting weak checks such as bare
`curl -o /dev/null` or Kubernetes `Available`-only checks without live health
verification, and checking POSIX `sh -n` syntax):

```bash
pheragent init
```

For Kubernetes targets, `pheragent init` detects available contexts from
`kubectl config get-contexts -o name`. Review the critic findings and the
proposed `task.yaml`, then choose `[s]ave`, `[e]dit` in `$EDITOR`, `[r]evise`
with feedback, or `[q]uit`. You can also pass flags directly (`--repo`,
`--target`, `--context`, `--namespace`, `--objective`, `--output`, `--yes`).

### 2. Deploy progressively (`pheragent deploy`)

Without `--execute`, HerAgent runs read-only checks and previews mutations. Add
`--execute` to run the deployment:

```bash
pheragent deploy task.yaml \
  --model gpt-5.6-terra \
  --output .pheragent/agent-runs/live-trial \
  --execute
```

Key runtime flags and controls:

- `--step`: pauses before each state-changing shell turn (read-only inspection
  runs automatically) so you can `[y]` run, `[s]` skip, `[m]` send 1-line
  guidance to the agent, or `[q]` pause and save for `--resume`.
- `Ctrl+C` pause-and-steer: pressing `Ctrl+C` during an interactive run
  cleanly stops any active child command and lets you `[c]` continue, `[m]`
  guide the agent, or `[q]` save state as `PAUSED` and resume later with
  `--resume`.
- `--sandbox` / `--no-sandbox`: isolates shell commands with `bwrap` and a
  per-run `/tmp` bind mount. Defaults to enabled on Linux when `bwrap` is
  present, and disabled on macOS.
- `--non-interactive`: runs autonomously by applying declared input defaults
  without prompting on stdin (also enabled via `PHERAGENT_NON_INTERACTIVE=1`
  and used automatically by benchmark suites).
- `--resume`: continues an existing run directory from `events.jsonl`.
- High-risk boundary approval: ordinary commands run directly; commands that
  cross destructive, host, cloud, context, namespace, or secret boundaries ask
  for explicit terminal approval (`approve/N`).

When running interactively with a human operator, the agent can request
external values (such as a domain name, TLS mode, database choice, certificate
file, or secret) using sequential typed prompts (`text`, `choice`, `confirm`,
`file`, `secret`) with sensible defaults. Secrets are read with hidden input,
never written inline to `task.json` or LLM context, and passed only to the
declared deployment environment. If a required input without a default is
missing, the run writes `human-request.yaml` and pauses for `--resume`. You can
also pre-declare inputs in `task.yaml`:

```yaml
inputs:
  iam_host:
    value: iam.example.org
  admin_password:
    from_env: MOSIP_ADMIN_PASSWORD
    sensitive: true
```

For Kubernetes tasks, set an explicit `environment.context` (and optionally
`environment.kubeconfig` and `constraints.allowed_namespaces`). HerAgent will
not switch to another cluster.

### 3. Acceptance checks (`task.check`)

Define independent black-box verification checks as POSIX `sh` commands in
`task.yaml`:

```yaml
task:
  objective: Deploy the application and verify its health endpoint responds UP
  check:
    - 'curl -fsS --retry 15 --retry-delay 2 http://localhost:8080/health | grep -q UP'
```

The legacy single-argv compatibility form (for example,
`check: ["curl", "-fsS", "http://localhost:8080/health"]`) is also accepted and
normalized automatically by `TaskGoal`.

### 4. Handover bundle and zero-LLM replay

Each run records `task.json`, `sources.json`, `events.jsonl`, `actions/`,
`workspace.diff`, and `final-report.json`. On verified success, HerAgent
continues the same KV-cached agent session to generate a human-readable
handover bundle in the run directory:

- `runbook.sh`: a standalone POSIX `sh` deployment script with numbered phases,
  `# WHY:` comments on non-obvious fixes/overrides, macOS/Linux-portable edits,
  parameterized `KUBE_CONTEXT`, pinned Git checkouts, and an idempotent
  `ensure_secret VAR` helper that persists generated secrets once under
  `$WORKSPACE/.secrets.env` (`chmod 600`) without overwriting existing database
  passwords on re-run.
- `config.env.example`: parameterized non-secret knobs (`KUBE_CONTEXT`,
  `DOMAIN`, `SSL_TYPE`, resource sizing, etc.) with safe defaults.
- `HANDOVER.md`: a 1-page operator summary covering deployed services, pinned
  images/commits, deviations applied, safe secret retrieval commands, and day-2
  operations (including a clean-target replay receipt when evaluated).

To inspect past runs or redeploy on another environment without an LLM:

```bash
pheragent runs
cp .pheragent/agent-runs/live-trial/config.env.example staging.env
# edit staging.env (e.g., KUBE_CONTEXT or DOMAIN)
pheragent replay .pheragent/agent-runs/live-trial staging.env
# or run the compiled script directly with no pheragent installed:
sh .pheragent/agent-runs/live-trial/runbook.sh staging.env
```

Review `runbook.sh`, `config.env.example`, and `workspace.diff` before sharing
or promoting to production.

### Optional traces

OpenTelemetry traces are disabled unless an endpoint or Laminar project key is set:

```bash
uv sync --python 3.12 --extra observability
export LMNR_PROJECT_API_KEY="..."       # sends OTLP/HTTP traces to Laminar Cloud
export PHERAGENT_TRACE_CONTENT=1         # opt in to redacted prompts and tool results
```

Use any OTLP/HTTP backend instead by setting `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` and,
when required, `OTEL_EXPORTER_OTLP_HEADERS`. Each deployment is one trace containing LLM,
decision, and command events. Without `PHERAGENT_TRACE_CONTENT=1`, trace payloads
are omitted while names, status, token counts, and concise decision metadata remain.

Deployment code is organized by responsibility: `deployment/init_task.py` owns
`pheragent init` (drafter + critic), `deployment/agent.py` the decision loop,
`task.py` the task and decision schemas, `interaction.py` typed operator
prompts, `sources.py` source acquisition and workspaces, `sandbox.py` and
`runtime.py` command isolation and safety, `history.py` the append-only event
log and deterministic runbook envelope, and `runbook.py` KV-cached runbook
synthesis, repair, and handover generation. Evaluation suites, replay
verification, and trajectory metrics live under `src/pheragent/evaluation/`.

## Configuration

The CLI loads a local `.env` file from the current working directory before
parsing commands. Existing environment variables are not overwritten.

Common LLM settings:

```bash
export OPENAI_API_KEY="..."
export OPENAI_BASE_URL="https://example.test/v1"
export PHERAGENT_MODEL="gpt-5.5"
```

You can also pass these through CLI flags:

```bash
uv run pheragent plan \
  --repo /path/to/repo \
  --planner llm \
  --model gpt-5.5 \
  --openai-base-url https://example.test/v1
```

The default `--llm-api responses` mode calls the OpenAI Responses API. For a
Chat Completions compatible endpoint, use:

```bash
uv run pheragent plan \
  --repo /path/to/repo \
  --planner llm \
  --llm-api chat-completions
```

## Core Loop

The build loop is intentionally block-oriented:

1. Analyze the repository on disk.
2. Build a base image from an input Dockerfile.
3. Start an isolated Docker container and copy the target repository into
   `/workspace/repo`.
4. Run a container preflight to capture OS, toolchain, package manager, Python,
   and repository marker facts from the actual runtime image.
5. Render setup blocks as shell scripts from repository and runtime context.
6. Commit the copied workspace as the first checkpoint.
7. Execute one block at a time.
8. After each successful block, create a Docker checkpoint with `docker commit`.
9. Continue in the current container on the success path to avoid unnecessary
   container restarts.
10. If a block fails, roll back to the block baseline checkpoint, apply a local
    repair, and replay the block.
11. Persist the final block scripts, execution records, LLM usage, and manifest.

## Single Repository Usage

Plan scripts without Docker:

```bash
uv run pheragent plan --repo /path/to/repo
```

Force deterministic planning:

```bash
uv run pheragent plan --repo /path/to/repo --planner rules
```

Run a checkpointed build:

```bash
uv run pheragent build \
  --repo /path/to/repo \
  --base-dockerfile /path/to/Dockerfile \
  --planner llm \
  --llm-retries 3 \
  --llm-retry-delay 1 \
  --stream-logs
```

Validate the final checkpoint image with an oracle file:

```bash
uv run pheragent build \
  --repo /path/to/repo \
  --base-dockerfile /path/to/Dockerfile \
  --oracle-file /path/to/project.oracle.json \
  --oracle-timeout 1800
```

Resume from an existing checkpoint image:

```bash
uv run pheragent build \
  --repo /path/to/repo \
  --resume-from pheragent:previous-run-003-30-python-deps-success \
  --start-at-block 50-test-tooling
```

When `--start-at-block` is omitted, `pheragent` tries to infer the completed
block from checkpoint image tags ending in `<block-id>-success` or
`<block-id>-repaired`. If the same `--run-id` is reused and the run directory
still contains `blocks/*.json`, resume mode reuses those block scripts instead
of asking the planner to regenerate them.

Useful build options:

```bash
uv run pheragent build \
  --repo /path/to/repo \
  --base-dockerfile /path/to/Dockerfile \
  --state-dir /path/to/repo/.pheragent \
  --image-prefix pheragent-local \
  --max-repair-attempts 2 \
  --max-probe-failures 5 \
  --command-timeout 900 \
  --docker-build-timeout 1800 \
  --keep-container
```

Use `--stream-logs` when you want live Docker, git, block, validation, repair,
and oracle command output in the terminal while still keeping complete logs
under `logs/`.

## Batch Usage

`build-projects` clones and builds multiple projects from a text file. Each
non-empty, non-comment line must contain:

```text
owner/repo commit-or-ref
```

Example:

```bash
uv run pheragent build-projects \
  --projects-file tests/projects/executionAgent.txt \
  --projects-dir projects \
  --oracles-dir oracles \
  --base-dockerfile tests/dockerfile/Dockerfile.heragent-thin \
  --run-id-prefix execution-agent \
  --planner llm \
  --command-timeout 1800 \
  --llm-timeout 180 \
  --stream-logs
```

Use `--limit N` for a small smoke run, `--jobs N` for concurrent project builds,
and `--stop-on-failure` when you want the batch to stop at the first
clone/build failure.

Project checkout first tries to fetch the requested commit/ref directly. If a
short commit hash cannot be fetched as a remote ref, `pheragent` fetches remote
heads/tags with blob filtering and resolves the short hash locally before
checkout. Failed projects are written to:

```text
<projects-dir>/failed-projects.log
```

Each line is tab-separated: owner/repo, commit/ref, checkout directory, repo
path, and a short failure stage such as `prepare_failed` or `build_failed`.

For `build-projects`, `.github` is treated as oracle data instead of build
context. After checkout, if a cloned project contains `.github`, it is moved to
`<oracles-dir>/<project-name>/.github` before the environment build starts. This
keeps CI/CD validation hints out of the agent's repo context while preserving
them for later manual or oracle-based validation.

## Experiment Wrappers

The `scripts/` directory contains benchmark-oriented wrappers around
`pheragent build-projects`. Start with `--dry-run` to inspect the generated
commands before running Docker builds.

SetupBench:

```bash
uv run python scripts/run_setupbench.py \
  --limit 1 \
  --dry-run
```

ExecutionAgent:

```bash
uv run python scripts/run_executionagent.py \
  --limit 1 \
  --dry-run
```

Repo2Run:

```bash
uv run python scripts/run_repo2run.py \
  --limit 1 \
  --dry-run
```

Typical Repo2Run LLM run:

```bash
uv run python scripts/run_repo2run.py \
  --run-root repo2run-runs-gpt-4o-20241120-r30 \
  --run-id-prefix repo2run-gpt-4o-20241120-r30 \
  --image-prefix pheragent-repo2run-gpt-4o-20241120-r30 \
  --planner llm \
  --model gpt-4o-20241120 \
  --max-repair-attempts 30 \
  --project-retries 3 \
  --limit 10
```

The wrappers write per-project logs under `<run-root>/logs/` and summaries under
`<run-root>/results/`. Common options include `--start`, `--limit`, `--only`,
`--fresh-results`, `--skip-existing-results`, `--skip-existing-success`,
`--stop-on-failure`, `--stream-logs`, and `--no-stream-logs`.

## Ablation Modes

Both `pheragent build` and `pheragent build-projects` accept `--ablation`.
Current `main` supports:

| Mode | Effect |
| --- | --- |
| `full` | Full progress-control setting. Block forward, block recovery, local repair, checkpoint rollback, patch-back, and final clean replay are enabled. This is the default in `main`. |
| `without-local-repair` | Disables local repair and patch-back after a failed block. |
| `without-checkpoint-rollback` | Keeps repair, but does not restore the block checkpoint during repair. |
| `without-final-clean-replay` | Disables the final clean replay step. |
| `single-command-forward` | Splits normal forward execution into command-level steps while preserving block-level recovery. |
| `single-command-recovery` | Keeps block-level forward execution, but recovers around the failed command in the live container. |
| `whole-script-forward` | Executes the planned setup as one whole setup artifact. |
| `whole-script-recovery` | Uses whole-artifact recovery after a block failure. |

Single-repository ablation example:

```bash
uv run pheragent build \
  --repo /path/to/repo \
  --base-dockerfile /path/to/Dockerfile \
  --planner llm \
  --ablation without-checkpoint-rollback \
  --run-id my-project-no-rollback \
  --stream-logs
```

Batch ablation example:

```bash
uv run pheragent build-projects \
  --projects-file tests/projects/repo2run.txt \
  --projects-dir projects/repo2run-no-rollback \
  --state-dir state/repo2run-no-rollback \
  --base-dockerfile tests/dockerfile/Dockerfile.heragent-thin \
  --run-id-prefix repo2run-no-rollback \
  --planner llm \
  --ablation without-checkpoint-rollback \
  --limit 10 \
  --stream-logs
```

When comparing ablation modes, use distinct `--run-id-prefix`, `--projects-dir`,
`--state-dir`, and `--image-prefix` values. This keeps manifests, Docker images,
and success-skip decisions from mixing across variants. `build-projects` records
the ablation mode in `llm-usage-projects.jsonl` and only skips an existing
successful run when its manifest was produced by the same ablation mode.

`scripts/run_setupbench.py` also accepts `--ablation` and passes it through to
`pheragent build-projects`:

```bash
uv run python scripts/run_setupbench.py \
  --ablation full \
  --run-id-prefix setupbench-full \
  --image-prefix pheragent-setupbench-full \
  --limit 10
```

## Branch Guide

Use `staging` for the current HerAgent-Deploy product and evaluation implementation:

```bash
git fetch origin
git switch staging
uv sync --python 3.12
uv run pheragent init --help
uv run pheragent deploy --help
```

Use `main` for the integrated environment-builder implementation:

```bash
git switch main
uv sync
uv run pheragent --help
```

Use `repo2run` when reproducing Repo2Run-focused experiments or changes that
are not yet merged back into `main`:

```bash
git fetch origin
git switch repo2run
uv sync
uv run python scripts/run_repo2run.py --limit 1 --dry-run
```

The Repo2Run branch keeps the same high-level workflow but carries
Repo2Run-specific changes around the runner, repair behavior, and validation
paths. The main entry point is:

```bash
uv run python scripts/run_repo2run.py \
  --planner llm \
  --model gpt-4o-20241120 \
  --max-repair-attempts 30 \
  --project-retries 3 \
  --limit 10
```

Use `single-ablation` for the expanded ablation branch. This is the branch that
currently contains the extra single-command ablation variants beyond `main`:

```bash
git fetch origin
git switch single-ablation
uv sync
uv run pheragent build --help
```

Additional modes on `single-ablation` include:

```text
single-command-forward-recovery
single-command-rollback-regenerate
block-rollback-regenerate
block-live-repair-no-patch
```

Use them through the same `--ablation` flag after switching branches:

```bash
uv run pheragent build-projects \
  --projects-file tests/projects/repo2run.txt \
  --projects-dir projects/repo2run-forward-recovery \
  --state-dir state/repo2run-forward-recovery \
  --base-dockerfile tests/dockerfile/Dockerfile.heragent-thin \
  --run-id-prefix repo2run-forward-recovery \
  --planner llm \
  --ablation single-command-forward-recovery \
  --limit 10 \
  --stream-logs
```

If your remote uses a branch named `ablation`, substitute that branch name for
`single-ablation`; always confirm the accepted modes with
`uv run pheragent build --help` on the branch you are about to run.

## Outputs

For single-repository builds, outputs are written under:

```text
<state-dir>/runs/<run-id>/
  context.json
  blocks/*.json
  scripts/*.sh
  logs/<block-id>/*.log
  executions.jsonl
  llm-usage.json
  manifest.json
```

For `build-projects`, batch-level logs include:

```text
<projects-dir>/llm-usage-projects.jsonl
<projects-dir>/failed-projects.log
<projects-dir>/no-repo-projects.log
<projects-dir>/version-mismatch-projects.log
```

When using `--oracles-dir`, quarantined CI/oracle data is written under:

```text
<oracles-dir>/<project-name>/.github/
```

The most important artifact is `scripts/*.sh`: those files are the final
block-by-block setup plan, including any repair snippets that were committed
back into a failed block.

`executions.jsonl` stores one record per Docker build, block, validation,
repair, finalization, clean replay, or oracle command. Each record points at a
full log file under `logs/`, so failures can be debugged with complete
stdout/stderr instead of only manifest tails.

`context.json` includes both static repository analysis and `runtime_notes` from
the container preflight. Those runtime notes are included in LLM planning and in
LLM-assisted block repair.

## Current Scope

- Repository context analysis is deterministic and file-based.
- Docker execution uses the Docker CLI directly.
- Checkpoints are Docker images created with `docker commit`.
- Successful blocks keep using the current container after committing a
  checkpoint; checkpoints are used for resume and failure/repair rollback.
- Block planning in build mode uses both repository context and container
  preflight runtime context.
- Repair is local to the failed block. When LLM support is active, the failed
  block, stdout/stderr tails, runtime context, probe results, and strategy hints
  are sent to the configured OpenAI SDK repair planner.
- LLM planning uses the OpenAI Python SDK and does not store API keys on disk.
  Transient LLM request failures are retried; `auto` mode falls back to
  deterministic rules if the LLM planner cannot produce a plan.
