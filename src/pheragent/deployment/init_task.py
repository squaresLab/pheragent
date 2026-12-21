"""Interactive task.yaml scaffolding with an LLM drafter, independent critic, and human review."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, ValidationError

from .console import console
from .llm import LLMClient, LLMError, check_credentials
from .runtime import probe_clean_target
from .serialization import write_json, write_yaml
from .sources import DeploymentSources
from .task import DeploymentTask

_SKIP_DIRS = frozenset({".git", "node_modules", ".venv", "__pycache__", "vendor", "dist", "build"})
_KEY_FILENAMES = (
    "docker-compose.yml",
    "docker-compose.yaml",
    "compose.yml",
    "compose.yaml",
    "Chart.yaml",
    "values.yaml",
    "kustomization.yaml",
    "helmfile.yaml",
)

_DRAFTER_INSTRUCTIONS = """You are a senior DevOps engineer drafting a HerAgent task.yaml.

Given the operator's goal, repositories, target details, and bounded repository snapshot, return a
valid `DeploymentTask` (`task`) plus concise `notes` following a strict external contract:
- `task.objective`: a clear, concrete deployment goal matching the repository's supported route.
- `inputs`: declare ONLY external operator-owned knobs (such as `host_port`, `domain`, external
  endpoint) with non-sensitive defaults when known. Do NOT declare internal DB/app passwords as
  plaintext defaults; the deployer generates internal secrets via `ensure_secret`.
- `task.check`: 1 to 3 short, human-readable POSIX `sh` **black-box** checks verifying the external
  observable contract (e.g., live HTTP status + app identity/body or API JSON, Kubernetes
  `readinessProbe` + `kubectl get --raw .../proxy/...`). Reference declared `inputs` via
  `${var:-default}` instead of hardcoding them. Do NOT couple checks to internal DB passwords,
  unscoped generic container labels, or long startup retry loops (readiness waiting belongs to the
  deployer and runbook.sh). Avoid weak checks like bare `-o /dev/null` or `condition=Available`.
- Keep `constraints.allow_new_infrastructure: false`, `allow_destructive_actions: false`, and
  preserve the operator's declared `sources.repositories`, `environment`, and `allowed_namespaces`.
- Choose realistic `budgets` (`max_cycles` 25-60, `max_runtime_minutes` 15-60)."""

_CRITIC_INSTRUCTIONS = """You are a strict SRE reviewer auditing a drafted HerAgent task.yaml.

Inspect the draft and repository snapshot for loopholes, white-box coupling, and safety gaps:
1. External black-box checks: reject bare `curl -o /dev/null` without content/health validation or
   Kubernetes `condition=Available` alone. Also remove white-box coupling to internal default
   passwords (e.g., `-proot`, hardcoded DB passwords) or unscoped generic container filters; checks
   must test the external contract and reference declared `inputs` via `${var:-default}`.
2. Input separation: keep only external operator knobs in `inputs`; never put internal secrets as
   plaintext defaults.
3. Safety constraints: ensure `allow_new_infrastructure: false`, `allow_destructive_actions: false`,
   and explicit `allowed_namespaces` for Kubernetes tasks.
4. Portability & syntax: ensure every `task.check` command is valid POSIX `sh` (no bashisms like
   `[[ ]]` or `pipefail`, no GNU-only `sed -i`) and fails fast on a clean target.
5. Fidelity: preserve the operator's declared repository locations, target type, and context.

Return concise `issues` describing what you fixed (or empty list if already solid) and the final
tightened `revised_task`."""


class TaskDraft(BaseModel):
    task: DeploymentTask
    notes: list[str] = Field(default_factory=list)


class TaskCritique(BaseModel):
    issues: list[str] = Field(default_factory=list)
    revised_task: DeploymentTask


def _available_kube_contexts() -> list[str]:
    if not shutil.which("kubectl"):
        return []
    try:
        completed = subprocess.run(
            ["kubectl", "config", "get-contexts", "-o", "name"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if completed.returncode != 0:
        return []
    return [line.strip() for line in completed.stdout.splitlines() if line.strip()]


def _summarize_repo_dir(repo_dir: Path, *, max_chars: int) -> str:
    sections: list[str] = [f"## Repository: {repo_dir.name}"]
    tree_lines: list[str] = []
    candidate_files: list[Path] = []
    readme_file: Path | None = None

    for root, dirs, files in os.walk(repo_dir):
        rel_root = Path(root).relative_to(repo_dir)
        depth = 0 if rel_root == Path(".") else len(rel_root.parts)
        dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS)
        if depth <= 2:
            for dname in dirs[:20]:
                tree_lines.append(f"  {rel_root / dname}/" if depth else f"  {dname}/")
            for fname in sorted(files)[:30]:
                fpath = Path(root) / fname
                rel = fpath.relative_to(repo_dir)
                tree_lines.append(f"  {rel}")
                if readme_file is None and depth == 0 and fname.lower().startswith("readme"):
                    readme_file = fpath
                if fname in _KEY_FILENAMES and len(candidate_files) < 5:
                    candidate_files.append(fpath)
        if depth >= 3:
            dirs[:] = []

    if tree_lines:
        sections.append("Files (depth <= 2):\n" + "\n".join(tree_lines[:60]))
    if readme_file is not None:
        text = readme_file.read_text(encoding="utf-8", errors="replace").strip()
        if text:
            sections.append(f"README ({readme_file.name}):\n{text[:2500]}")
    for path in candidate_files[:4]:
        rel = path.relative_to(repo_dir)
        text = path.read_text(encoding="utf-8", errors="replace").strip()
        if text:
            sections.append(f"File {rel}:\n{text[:1500]}")
    return "\n\n".join(sections)[:max_chars]


def collect_repo_context(
    repos: list[str],
    *,
    base: Path,
    max_chars: int = 12_000,
) -> tuple[str, list[str]]:
    """Shallow-fetch declared repositories read-only and extract bounded deployment signals."""
    warnings: list[str] = []
    probe = DeploymentTask.model_validate(
        {
            "task": {"objective": "Inspect repository for task scaffolding"},
            "sources": {"repositories": repos},
            "environment": {"type": "shell"},
        }
    )
    cache_dir = Path(".pheragent/.source-cache")
    tmp_root = Path(tempfile.mkdtemp(prefix="pheragent-init-"))
    try:
        acquired = DeploymentSources.acquire(
            probe,
            base=base,
            cache_dir=cache_dir,
            workspace=tmp_root,
        )
        per_repo = max(2000, max_chars // max(1, len(repos)))
        parts: list[str] = []
        for source_id in acquired.tools.sources:
            repo_path = tmp_root / source_id
            if repo_path.is_dir():
                parts.append(_summarize_repo_dir(repo_path, max_chars=per_repo))
        return "\n\n".join(parts)[:max_chars], warnings
    except Exception as exc:
        warnings.append(f"Could not inspect repository snapshot ({exc}); drafting from metadata only.")
        return "", warnings
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def validate_checks_syntax(task: DeploymentTask) -> list[str]:
    """Verify every acceptance check parses cleanly as POSIX sh."""
    errors: list[str] = []
    for idx, cmd in enumerate(task.task.check, start=1):
        completed = subprocess.run(
            ["sh", "-n"],
            input=f"set -eu\n{cmd}\n",
            text=True,
            capture_output=True,
            timeout=10,
            check=False,
        )
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or f"exit {completed.returncode}").strip()
            errors.append(f"check #{idx} POSIX sh syntax error: {detail}")
    return errors


def _init_history_dir(output: Path) -> Path:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", output.stem).strip("-") or "task"
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return Path(".pheragent/init-runs") / f"{stamp}-{slug}"


def draft_and_critique_task(
    *,
    repos: list[str],
    target_type: str,
    context: str | None,
    allowed_namespaces: list[str],
    objective: str,
    repo_context: str,
    model: str,
    critic_model: str | None = None,
    feedback: str | None = None,
    previous_task: DeploymentTask | None = None,
    history_dir: Path | None = None,
    round_number: int = 1,
) -> tuple[DeploymentTask, list[str], list[str]]:
    """Run one Drafter call followed by one independent Critic pass and POSIX check validation."""
    active_critic_model = critic_model or model
    drafter = LLMClient(model=model)
    critic = drafter if active_critic_model == model else LLMClient(model=active_critic_model)
    draft_payload: dict = {
        "repositories": repos,
        "target": {"type": target_type, **({"context": context} if context else {})},
        "allowed_namespaces": allowed_namespaces,
        "operator_goal": objective,
        "repo_snapshot": repo_context,
    }
    if feedback and previous_task is not None:
        draft_payload["previous_task"] = previous_task.model_dump(mode="json", exclude_none=True)
        draft_payload["operator_feedback"] = feedback

    draft, drafter_usage = drafter.complete(
        TaskDraft,
        instructions=_DRAFTER_INSTRUCTIONS,
        payload=draft_payload,
    )
    critique, critic_usage = critic.complete(
        TaskCritique,
        instructions=_CRITIC_INSTRUCTIONS,
        payload={
            "operator_goal": objective,
            "repositories": repos,
            "target": draft_payload["target"],
            "allowed_namespaces": allowed_namespaces,
            "draft_task": draft.task.model_dump(mode="json", exclude_none=True),
            "repo_snapshot": repo_context,
        },
    )
    final_task = critique.revised_task
    syntax_errors = validate_checks_syntax(final_task)
    issues = [*critique.issues, *syntax_errors]
    if history_dir is not None:
        history_dir.mkdir(parents=True, exist_ok=True)
        prefix = f"r{round_number}"
        (history_dir / f"{prefix}-draft.yaml").write_text(
            _render_task_yaml(draft.task), encoding="utf-8"
        )
        (history_dir / f"{prefix}-critic.yaml").write_text(
            _render_task_yaml(final_task), encoding="utf-8"
        )
        write_json(
            history_dir / f"{prefix}-review.json",
            {
                "round": round_number,
                "drafter_model": model,
                "critic_model": active_critic_model,
                "feedback": feedback,
                "drafter_notes": draft.notes,
                "critic_issues": critique.issues,
                "syntax_errors": syntax_errors,
                "usage": {"drafter": drafter_usage, "critic": critic_usage},
            },
        )
    return final_task, issues, draft.notes


def _render_task_yaml(task: DeploymentTask) -> str:
    data = task.model_dump(mode="json", exclude_none=True)
    # Strip empty defaults for cleaner human-readable YAML.
    if not data.get("inputs"):
        data.pop("inputs", None)
    if not data.get("sources", {}).get("documentation"):
        data.get("sources", {}).pop("documentation", None)
    return yaml.safe_dump(data, sort_keys=False)


def _edit_in_editor(task: DeploymentTask) -> DeploymentTask | None:
    editor = os.getenv("EDITOR") or os.getenv("VISUAL") or ("nano" if shutil.which("nano") else "vi")
    with tempfile.NamedTemporaryFile("w+", suffix=".yaml", delete=False, encoding="utf-8") as tmp:
        tmp.write(_render_task_yaml(task))
        tmp_path = Path(tmp.name)
    try:
        subprocess.run([editor, str(tmp_path)], check=False)
        edited = yaml.safe_load(tmp_path.read_text(encoding="utf-8"))
        return DeploymentTask.model_validate(edited)
    except (OSError, yaml.YAMLError, ValidationError) as exc:
        print(f"Validation failed after edit: {exc}", file=sys.stderr)
        return None
    finally:
        tmp_path.unlink(missing_ok=True)


def _gather_intake(args: argparse.Namespace) -> dict | None:
    repos: list[str] = list(args.repo or [])
    if not repos:
        raw = input("Repository URL(s) or local path(s) (comma-separated): ").strip()
        repos = [item.strip() for item in raw.split(",") if item.strip()]
    if not repos:
        print("init error: at least one repository is required", file=sys.stderr)
        return None

    target_type = args.target
    if not target_type:
        print("Target environment:\n  1) kubernetes\n  2) shell", flush=True)
        raw_t = input("Choose target [1]: ").strip().lower()
        target_type = "shell" if raw_t in {"2", "shell"} else "kubernetes"

    context = args.context
    allowed_namespaces: list[str] = list(args.namespace or [])
    if target_type == "kubernetes":
        if not context:
            contexts = _available_kube_contexts()
            if contexts:
                print("Detected Kubernetes contexts:", flush=True)
                for idx, ctx in enumerate(contexts, start=1):
                    print(f"  {idx}) {ctx}", flush=True)
                raw_c = input(f"Choose context [1 ({contexts[0]})]: ").strip()
                if not raw_c:
                    context = contexts[0]
                elif raw_c.isdigit() and 1 <= int(raw_c) <= len(contexts):
                    context = contexts[int(raw_c) - 1]
                else:
                    context = raw_c
            else:
                context = input("Kubernetes context name: ").strip()
        if not context:
            print("init error: Kubernetes target requires a context name", file=sys.stderr)
            return None
        if not allowed_namespaces:
            raw_ns = input("Allowed Kubernetes namespace(s) (comma-separated, e.g. app): ").strip()
            allowed_namespaces = [ns.strip() for ns in raw_ns.split(",") if ns.strip()]

    objective = args.objective
    if not objective:
        objective = input("Deployment objective (1 sentence): ").strip()
    if not objective:
        print("init error: objective is required", file=sys.stderr)
        return None

    output = args.output
    if output is None:
        raw_out = input("Output file [task.yaml]: ").strip()
        output = Path(raw_out or "task.yaml")

    return {
        "repos": repos,
        "target_type": target_type,
        "context": context,
        "allowed_namespaces": allowed_namespaces,
        "objective": objective,
        "output": output,
    }


def add_init_parser(subparsers) -> None:
    init_cmd = subparsers.add_parser(
        "init",
        help="Draft and critic-review a task.yaml from repository metadata.",
    )
    init_cmd.add_argument("--repo", action="append", help="Repository URL or local path (repeatable).")
    init_cmd.add_argument("--target", choices=("kubernetes", "shell"), default=None)
    init_cmd.add_argument("--context", default=None, help="Kubernetes context (for kubernetes target).")
    init_cmd.add_argument(
        "--namespace",
        action="append",
        help="Allowed Kubernetes namespace (repeatable).",
    )
    init_cmd.add_argument("--objective", default=None, help="Short plain-English deployment goal.")
    init_cmd.add_argument("--output", type=Path, default=None, help="Path to write task.yaml.")
    init_cmd.add_argument("--model", default="gpt-5.6-terra")
    init_cmd.add_argument(
        "--critic-model",
        default=None,
        help="Optional separate model for the Critic review pass (defaults to --model).",
    )
    init_cmd.add_argument("--yes", action="store_true", help="Save drafted task.yaml without review prompt.")


def run_init_command(args: argparse.Namespace) -> int:
    critic_model = getattr(args, "critic_model", None) or args.model
    try:
        check_credentials(args.model)
        if critic_model != args.model:
            check_credentials(critic_model)
    except LLMError as exc:
        print(f"init error: {exc}", file=sys.stderr)
        return 2

    try:
        intake = _gather_intake(args)
    except (EOFError, KeyboardInterrupt):
        print("\nCancelled.")
        return 1
    if intake is None:
        return 2

    with console.phase("Inspecting repository"):
        repo_context, warnings = collect_repo_context(intake["repos"], base=Path.cwd())
    for warn in warnings:
        print(f"warning: {warn}", file=sys.stderr)

    output: Path = intake["output"]
    history_dir = _init_history_dir(output)
    feedback: str | None = None
    current_task: DeploymentTask | None = None
    round_number = 0
    phase_label = (
        f"Drafting ({args.model}) & reviewing ({critic_model})"
        if critic_model != args.model
        else f"Drafting & reviewing task.yaml ({args.model})"
    )
    while True:
        round_number += 1
        try:
            with console.phase(phase_label):
                current_task, issues, notes = draft_and_critique_task(
                    repos=intake["repos"],
                    target_type=intake["target_type"],
                    context=intake["context"],
                    allowed_namespaces=intake["allowed_namespaces"],
                    objective=intake["objective"],
                    repo_context=repo_context,
                    model=args.model,
                    critic_model=critic_model,
                    feedback=feedback,
                    previous_task=current_task,
                    history_dir=history_dir,
                    round_number=round_number,
                )
        except (LLMError, ValidationError) as exc:
            print(f"init error: {exc}", file=sys.stderr)
            return 2

        print("\n--- Critic Review ---")
        if issues:
            for item in issues:
                print(f"  - {item}")
        else:
            print("  - Passed verification and safety audit with no issues.")
        if notes:
            print("\n--- Drafter Notes ---")
            for note in notes:
                print(f"  - {note}")
        print("\n--- Proposed task.yaml ---")
        print(_render_task_yaml(current_task))

        if args.yes or not sys.stdin.isatty():
            break

        probe_note: str | None = None
        while True:
            try:
                choice = (
                    input(
                        "Action: [s]ave / [t]est on target / [e]dit in $EDITOR / "
                        "[r]evise / [q]uit [s]: "
                    )
                    .strip()
                    .lower()
                )
            except (EOFError, KeyboardInterrupt):
                print("\nCancelled.")
                return 1
            if choice in {"", "s", "save"}:
                feedback = None
                break
            if choice in {"q", "quit"}:
                print("Cancelled without writing file.")
                return 0
            if choice in {"t", "test"}:
                if not current_task.task.check:
                    print("  No acceptance checks defined to test.")
                    continue
                already_passing, detail = probe_clean_target(
                    current_task, cwd=Path.cwd(), base=Path.cwd(), timeout=15
                )
                if already_passing:
                    probe_note = (
                        "Clean-target preflight probe FAILED: task.check already passed before "
                        "deployment. Tighten the check or scope it so it fails on an empty target."
                    )
                    print(f"  WARNING: {probe_note}", file=sys.stderr)
                else:
                    probe_note = None
                    print(
                        "  OK (clean-target invariant): task.check failed as expected "
                        f"before deployment ({detail})."
                    )
                continue
            if choice in {"e", "edit"}:
                edited = _edit_in_editor(current_task)
                if edited is not None:
                    syntax_issues = validate_checks_syntax(edited)
                    if syntax_issues:
                        for err in syntax_issues:
                            print(f"  ! {err}", file=sys.stderr)
                    else:
                        current_task = edited
                        feedback = None
                        break
                continue
            if choice in {"r", "revise"}:
                user_feedback = input("What should be changed? ").strip()
                feedback = "\n".join(part for part in (probe_note, user_feedback) if part) or None
                break
            print("  Enter s, t, e, r, or q.", file=sys.stderr)

        if feedback is None:
            break

    data = current_task.model_dump(mode="json", exclude_none=True)
    if not data.get("inputs"):
        data.pop("inputs", None)
    if not data.get("sources", {}).get("documentation"):
        data.get("sources", {}).pop("documentation", None)
    write_yaml(output, data)
    history_dir.mkdir(parents=True, exist_ok=True)
    write_yaml(history_dir / "final.yaml", data)
    print(f"Saved:   {output.resolve()}")
    print(f"History: {history_dir.resolve()}")
    print(f"Next:    pheragent deploy {output} --execute")
    return 0
