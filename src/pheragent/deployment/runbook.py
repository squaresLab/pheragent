"""Post-run synthesis of a clean, replayable POSIX runbook.sh."""

from __future__ import annotations

import re
import shlex
from pathlib import Path

from pydantic import BaseModel, Field

from .history import RunHistory, _is_plan_command
from .llm import LLMClient
from .redaction import redact_secrets
from .task import DeploymentTask

_RUNBOOK_INSTRUCTIONS = """You are a senior DevOps engineer distilling a verified deployment trace
into a clean, minimal, deterministic POSIX shell (`sh`) deployment body.

Context already provided BEFORE your script runs (do NOT repeat these):
- `#!/bin/sh` and `set -eu` are already set.
- `"$WORKSPACE"` already exists with every repository checked out at its exact pinned Git commit.
- For Kubernetes tasks, `KUBECONFIG` and the target context are already verified.
- All declared task inputs are already exported as environment variables.
- The final acceptance checks (`task.check`) are appended automatically AFTER your script.

Rules for `script`:
1. Emit ONLY the minimal deployment, configuration repair, and readiness-wait commands needed to
   reproduce the verified deployment on a clean target.
2. Omit read-only exploration (`ls`, `find`, `cat`, `sed -n`, `wc`), `plan.md` edits, and failed or
   superseded commands.
3. Always use `"$WORKSPACE"` (e.g., `(cd "$WORKSPACE"/repo && ...)`), never absolute per-run paths.
   Because `runbook.sh` starts in `"$WORKSPACE"` (not inside a repo), every repo-relative file
   edit (`python3 -c`, `sed`, `cat`) MUST also run inside `(cd "$WORKSPACE"/<repo> && ...)`.
4. Apply any required repository edits from `workspace_diff` cleanly (for example with `cat <<'EOF'`
   or `python3 -c`). Never hardcode secrets or placeholder passwords; generate random secrets at
   runtime if the deployment requires one (e.g., `openssl rand -hex 32` or `python3 -c`).
5. Include bounded readiness waits after starting services so zero-think-time replay never races
   container startup (e.g., `kubectl rollout status --timeout=180s`, `kubectl wait`,
   `docker compose up -d --wait`, or `curl -fsS --retry 20 --retry-delay 2 --retry-all-errors`).
6. Output plain POSIX `sh` commands only—no markdown fences and no `#!/bin/sh` shebang."""


class RunbookDraft(BaseModel):
    script: str = Field(min_length=1)


def _clean_script(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    lines = text.strip().splitlines()
    while lines and (
        lines[0].startswith("#!") or lines[0].strip() in {"set -eu", "set -euo pipefail"}
    ):
        lines.pop(0)
    return redact_secrets("\n".join(lines).strip())


def _compact_trace(history: RunHistory) -> list[dict]:
    events = history.events()
    decisions = {
        event["iteration"]: event["value"]
        for event in events
        if event["event"] == "decision" and "iteration" in event
    }
    steps: list[dict] = []
    for event in events:
        if event.get("event") != "shell_result" or event.get("exit_code") != 0:
            continue
        if _is_plan_command(event):
            continue
        command = event.get("command") or []
        if not command:
            continue
        steps.append(
            {
                "sequence": event.get("sequence"),
                "working_directory": event.get("working_directory") or ".",
                "state_changing": bool(event.get("state_changing")),
                "reason": decisions.get(event.get("iteration"), {}).get("reason", ""),
                "command": shlex.join(command),
            }
        )
    return steps


def synthesize_runbook(
    output: Path,
    history: RunHistory,
    task: DeploymentTask,
    *,
    model: str,
) -> str:
    """Synthesize a clean runbook body with one LLM call inside a deterministic envelope."""
    diff_path = output / "workspace.diff"
    if diff_path.is_file():
        with diff_path.open(encoding="utf-8", errors="replace") as handle:
            workspace_diff = redact_secrets(handle.read(16_000))
    else:
        workspace_diff = ""
    payload = {
        "objective": task.task.objective,
        "environment": task.environment.model_dump(exclude={"kubeconfig"}),
        "workspace_diff": workspace_diff,
        "successful_commands": _compact_trace(history),
        "acceptance_checks": task.task.check,
    }
    draft, usage = LLMClient(model=model).complete(
        RunbookDraft,
        instructions=_RUNBOOK_INSTRUCTIONS,
        payload=payload,
        max_output_tokens=2000,
    )
    history.append("runbook_synthesized", model=model, usage=usage)
    body = _clean_script(draft.script)
    lines, gaps = history.runbook_header(task)
    lines.extend(["", "# Deployment steps (synthesized from verified run)", body])
    lines.extend(history.runbook_footer(task))
    if gaps:
        warning = [f"# INCOMPLETE: {gap}" for gap in gaps]
        lines[4:4] = warning + ["exit 1  # Resolve runbook gaps before replaying changes."]
    return "\n".join(lines) + "\n"
