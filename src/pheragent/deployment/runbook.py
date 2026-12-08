"""Post-run synthesis and repair of a clean, replayable POSIX runbook.sh."""

from __future__ import annotations

import re
import shlex
import subprocess
from pathlib import Path

from pydantic import BaseModel, Field

from .history import RunHistory, _is_plan_command
from .llm import LLMClient
from .redaction import redact_secrets
from .task import DeploymentTask

DEFAULT_MAX_SYNTAX_REPAIRS = 2
_BODY_MARKER = "# Deployment steps (synthesized from verified run)"
_FOOTER_MARKER = "# Final acceptance check"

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
   Keep subshells and braces balanced across heredocs; prefer plain `cd "$WORKSPACE"/<repo>` inside
   a subshell with each closing `)` on its own line after any heredoc terminator.
4. Apply any required repository edits from `workspace_diff` cleanly (for example with `cat <<'EOF'`
   or `python3 -c`). Never hardcode secrets, placeholder passwords, or `[REDACTED]`; generate random
   secrets at runtime if required (e.g., `openssl rand -hex 32` or Python `secrets.token_hex`).
5. Include bounded readiness waits after starting services so zero-think-time replay never races
   container or operator startup (e.g., `kubectl wait`, `kubectl rollout status --timeout=180s`,
   `docker compose up -d --wait`, or `curl -fsS --max-time 5 --retry 20 --retry-delay 2`).
6. Output plain POSIX `sh` commands only—no markdown fences and no `#!/bin/sh` shebang."""

_REPAIR_INSTRUCTIONS = (
    _RUNBOOK_INSTRUCTIONS
    + "\n\nRepair mode:\n"
    + "The previous runbook body failed verification (`validation_error`). Return a complete, "
    + "corrected replacement `script` body that fixes the root cause while obeying all rules above."
)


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


def _base_payload(output: Path, history: RunHistory, task: DeploymentTask) -> dict:
    diff_path = output / "workspace.diff"
    if diff_path.is_file():
        with diff_path.open(encoding="utf-8", errors="replace") as handle:
            workspace_diff = redact_secrets(handle.read(16_000))
    else:
        workspace_diff = ""
    return {
        "objective": task.task.objective,
        "environment": task.environment.model_dump(exclude={"kubeconfig"}),
        "workspace_diff": workspace_diff,
        "successful_commands": _compact_trace(history),
        "acceptance_checks": task.task.check,
    }


def _assemble_runbook(history: RunHistory, task: DeploymentTask, body: str) -> str:
    lines, gaps = history.runbook_header(task)
    lines.extend(["", _BODY_MARKER, body])
    lines.extend(history.runbook_footer(task))
    if gaps:
        warning = [f"# INCOMPLETE: {gap}" for gap in gaps]
        lines[4:4] = warning + ["exit 1  # Resolve runbook gaps before replaying changes."]
    return "\n".join(lines) + "\n"


def _extract_body(runbook_text: str) -> str:
    body = runbook_text
    if _BODY_MARKER in body:
        body = body.split(_BODY_MARKER, 1)[1]
    if _FOOTER_MARKER in body:
        body = body.split(_FOOTER_MARKER, 1)[0]
    return body.strip()


def _validate_static(runbook_text: str, body: str) -> str | None:
    """Fast, side-effect-free POSIX syntax and secret-placeholder check."""
    if "[REDACTED]" in body:
        return (
            "Runbook body contains literal '[REDACTED]'. Generate secrets at runtime "
            "(e.g., openssl rand -hex 32) or reference environment variables instead."
        )
    completed = subprocess.run(
        ["sh", "-n"],
        input=runbook_text,
        text=True,
        capture_output=True,
        timeout=10,
        check=False,
    )
    if completed.returncode != 0:
        err = (
            completed.stderr or completed.stdout or f"sh -n exited {completed.returncode}"
        ).strip()
        return f"POSIX sh syntax error: {err}"
    return None


def _draft_valid_runbook(
    history: RunHistory,
    task: DeploymentTask,
    *,
    model: str,
    event_name: str,
    instructions: str,
    payload: dict,
    max_syntax_repairs: int,
) -> str:
    client = LLMClient(model=model)
    current_instructions = instructions
    current_payload = dict(payload)
    assembled = ""
    for attempt in range(max_syntax_repairs + 1):
        draft, usage = client.complete(
            RunbookDraft,
            instructions=current_instructions,
            payload=current_payload,
        )
        body = _clean_script(draft.script)
        assembled = _assemble_runbook(history, task, body)
        static_error = _validate_static(assembled, body)
        history.append(
            event_name,
            model=model,
            attempt=attempt + 1,
            syntax_ok=static_error is None,
            **({"syntax_error": static_error} if static_error else {}),
            usage=usage,
        )
        if static_error is None or attempt == max_syntax_repairs:
            return assembled
        current_instructions = _REPAIR_INSTRUCTIONS
        current_payload = {
            **payload,
            "previous_script": body,
            "validation_error": static_error,
        }
    return assembled


def synthesize_runbook(
    output: Path,
    history: RunHistory,
    task: DeploymentTask,
    *,
    model: str,
    max_syntax_repairs: int = DEFAULT_MAX_SYNTAX_REPAIRS,
) -> str:
    """Synthesize a syntax-checked runbook body inside a deterministic envelope."""
    return _draft_valid_runbook(
        history,
        task,
        model=model,
        event_name="runbook_synthesized",
        instructions=_RUNBOOK_INSTRUCTIONS,
        payload=_base_payload(output, history, task),
        max_syntax_repairs=max_syntax_repairs,
    )


def repair_runbook(
    output: Path,
    history: RunHistory,
    task: DeploymentTask,
    *,
    model: str,
    current_script: str,
    error: str,
    max_syntax_repairs: int = DEFAULT_MAX_SYNTAX_REPAIRS,
) -> str:
    """Repair a failing runbook.sh using the exact replay error and static syntax gate."""
    payload = {
        **_base_payload(output, history, task),
        "previous_script": _extract_body(current_script),
        "validation_error": redact_secrets(error),
    }
    return _draft_valid_runbook(
        history,
        task,
        model=model,
        event_name="runbook_repaired",
        instructions=_REPAIR_INSTRUCTIONS,
        payload=payload,
        max_syntax_repairs=max_syntax_repairs,
    )
