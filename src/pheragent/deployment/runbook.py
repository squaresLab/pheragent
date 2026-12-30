"""Post-run synthesis, repair, and operator handover generation on the agent's KV-cached session."""

from __future__ import annotations

import json
import re
import shlex
import subprocess
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel, Field

from .history import RunHistory, _is_plan_command
from .llm import LLMClient, LLMError, format_system_prompt
from .redaction import redact_secrets
from .task import Decision, DeploymentTask

DEFAULT_MAX_SYNTAX_REPAIRS = 2
_BODY_MARKER = "# Deployment steps (synthesized from verified run)"
_FOOTER_MARKER = "# Final acceptance check"

_CONTINUE_PROMPT = (
    "Deployment verified. For this final step, ignore the action schema above and return ONLY one "
    'JSON object: {"script": "<POSIX sh body>", "config_env": "<config.env.example text>"}.\n'
    'Reproduce this deployment cleanly on a fresh target inside "$WORKSPACE". '
    "Already handled outside your script: #!/bin/sh, set -eu, optional CONFIG_FILE sourcing, "
    'SECRETS_FILE with `ensure_secret VAR` (reuses or generates+saves 0600 secrets idempotently), '
    "shallow single-commit Git checkouts (no tags), KUBECONFIG/KUBE_CONTEXT, declared inputs, "
    "and final acceptance checks.\n"
    "Organize `script` into short numbered phases with brief `# WHY:` comments on non-obvious "
    'fixes/overrides, use `ensure_secret VAR` for generated secrets, and use `"$KUBE_CONTEXT"` for '
    "Kubernetes context flags. Wait for all deployed services and endpoints to become ready before "
    "exiting (readiness waiting belongs in the script, not the check). Keep edits macOS- and "
    "Linux-portable (avoid GNU-only `sed -i`; use `python3 -c` or a temp file). Put parameterized "
    "non-secret knobs with defaults in `config_env`, reusing declared task input variable names. "
    "Never hardcode secrets or [REDACTED]."
)

_FALLBACK_INSTRUCTIONS = (
    'Distill the deployment trace into JSON {"script": "<POSIX sh body>", '
    '"config_env": "<config.env.example text>"} reproducing this deployment cleanly on a fresh '
    'target inside "$WORKSPACE". Already handled outside your script: #!/bin/sh, set -eu, '
    "optional CONFIG_FILE and config.env.example default loading, SECRETS_FILE with "
    "`ensure_secret VAR` (reuses or generates+saves 0600 secrets idempotently), shallow "
    "single-commit Git checkouts (no tags), KUBECONFIG/KUBE_CONTEXT, declared inputs, and final "
    "acceptance checks. Group steps into numbered phases with `# WHY:` comments on non-obvious "
    "workarounds, call `ensure_secret VAR` for any generated/missing database or app secret "
    "(NEVER fail with `${VAR:?}` for generated secrets and never hardcode secrets or [REDACTED]), "
    'use `"$KUBE_CONTEXT"` for Kubernetes context flags, keep edits macOS- and Linux-portable '
    "(avoid GNU-only `sed -i`), wait for all deployed services and endpoints to become ready "
    "before exiting, and put parameterized non-secret knobs with defaults in `config_env`."
)

_HANDOVER_PROMPT = (
    'Now return ONLY one JSON object: {"markdown": "<concise 1-page HANDOVER.md>"} for a DevOps '
    "engineer operating and redeploying this system without an LLM. Include:\n"
    "1. Deployed services table (component, namespace/port, pinned image/commit, health check).\n"
    "2. Key deviations/fixes applied (chart workarounds, sizing overrides, workarounds).\n"
    "3. Credentials & secrets (where `.secrets.env` or Kubernetes Secrets live and safe retrieval "
    "commands—NEVER include raw secret values).\n"
    "4. Day-2 commands (verify health, inspect logs, redeploy to another target with "
    "`sh runbook.sh staging.env`, and teardown)."
)


class RunbookDraft(BaseModel):
    script: str = Field(min_length=1)
    config_env: str = ""


class HandoverDraft(BaseModel):
    markdown: str = Field(min_length=1)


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


def _clean_text(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return redact_secrets(text.strip())


def _read_workspace_diff(output: Path) -> str:
    diff_path = output / "workspace.diff"
    if not diff_path.is_file():
        return ""
    with diff_path.open(encoding="utf-8", errors="replace") as handle:
        return redact_secrets(handle.read(16_000))


def _write_config_env(output: Path, config_env: str) -> None:
    cleaned = _clean_text(config_env)
    if cleaned and "[REDACTED]" not in cleaned:
        (output / "config.env.example").write_text(cleaned + "\n", encoding="utf-8")


def _repair_prompt(error: str) -> str:
    return (
        f"Previous script failed verification:\n{redact_secrets(error)}\n\n"
        'Return corrected JSON {"script": "<POSIX sh body>", "config_env": "<config.env.example>"} '
        "fixing the root cause."
    )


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


def _validate_static(runbook_text: str, body: str, config_env: str = "") -> str | None:
    """Fast, side-effect-free POSIX syntax and secret-placeholder check."""
    if "[REDACTED]" in body or "[REDACTED]" in config_env:
        return (
            "Output contains literal '[REDACTED]'. Use `ensure_secret VAR` or environment "
            "variables instead of hardcoding secrets."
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


def _continuation_session(
    output: Path, history: RunHistory, task: DeploymentTask
) -> tuple[str, list[dict[str, str]]] | None:
    """Reconstruct the agent's exact KV-cached conversation prefix plus prior runbook turns."""
    events = history.events()
    last_request = next(
        (ev for ev in reversed(events) if ev.get("event") == "model_request"),
        None,
    )
    if last_request is None:
        return None
    instructions = last_request.get("instructions")
    raw_task = (last_request.get("payload") or {}).get("task")
    if not isinstance(instructions, str) or not isinstance(raw_task, dict):
        return None

    chat_task = {k: v for k, v in raw_task.items() if k != "workspace"}
    system_prompt = format_system_prompt(instructions, Decision)
    messages = history.conversation_messages(chat_task, max_cycles=task.budgets.max_cycles)

    synth_prompt = _CONTINUE_PROMPT
    workspace_diff = _read_workspace_diff(output).strip()
    if workspace_diff:
        synth_prompt += f"\n\nWorkspace diff:\n{workspace_diff}"
    messages[-1]["content"] = f"{messages[-1]['content']}\n\n{synth_prompt}"

    for ev in events:
        if ev.get("event") not in {"runbook_synthesized", "runbook_repaired"}:
            continue
        script = ev.get("script")
        if not isinstance(script, str) or not script:
            continue
        trigger_error = ev.get("trigger_error")
        if isinstance(trigger_error, str) and trigger_error:
            messages.append({"role": "user", "content": _repair_prompt(trigger_error)})
        draft_obj: dict[str, str] = {"script": script}
        if isinstance(ev.get("config_env"), str) and ev["config_env"]:
            draft_obj["config_env"] = ev["config_env"]
        messages.append(
            {"role": "assistant", "content": json.dumps(draft_obj, ensure_ascii=False)}
        )
        syntax_error = ev.get("syntax_error")
        if isinstance(syntax_error, str) and syntax_error:
            messages.append({"role": "user", "content": _repair_prompt(syntax_error)})
    return system_prompt, messages


def _state_changing_trace(history: RunHistory) -> list[dict]:
    """Compact fallback trace of state-changing commands only (omits read-only exploration)."""
    steps: list[dict] = []
    for event in history.events():
        if event.get("event") != "shell_result" or not event.get("state_changing"):
            continue
        if _is_plan_command(event):
            continue
        command = event.get("command") or []
        if not command:
            continue
        exit_code = event.get("exit_code")
        entry: dict = {
            "sequence": event.get("sequence"),
            "working_directory": event.get("working_directory") or ".",
            "command": shlex.join(command),
            "exit_code": exit_code,
        }
        if exit_code != 0:
            execution = (event.get("result") or {}).get("execution") or {}
            err_tail = (execution.get("stderr") or execution.get("stdout") or "").strip()
            if err_tail:
                entry["error_tail"] = redact_secrets(err_tail[-240:])
        steps.append(entry)
    return steps


def _fallback_payload(
    output: Path,
    history: RunHistory,
    task: DeploymentTask,
    *,
    previous_script: str | None = None,
    validation_error: str | None = None,
) -> dict:
    payload: dict = {
        "objective": task.task.objective,
        "environment": task.environment.model_dump(exclude={"kubeconfig"}),
        "workspace_diff": _read_workspace_diff(output),
        "state_changing_commands": _state_changing_trace(history),
        "acceptance_checks": task.task.check,
    }
    if previous_script is not None:
        payload["previous_script"] = previous_script
    if validation_error is not None:
        payload["validation_error"] = redact_secrets(validation_error)
    return payload


def _run_draft_loop(
    output: Path,
    history: RunHistory,
    task: DeploymentTask,
    *,
    model: str,
    event_name: str,
    mode: str,
    trigger_error: str | None,
    max_syntax_repairs: int,
    fetch_draft: Callable[[int, str | None, str, str | None], tuple[RunbookDraft, dict[str, int]]],
) -> str:
    """Shared draft cleaning, assembly, static validation, logging, and config-file writing."""
    assembled = ""
    prev_body: str | None = None
    prev_config_env = ""
    static_error: str | None = None
    for attempt in range(max_syntax_repairs + 1):
        draft, usage = fetch_draft(attempt, prev_body, prev_config_env, static_error)
        body = _clean_script(draft.script)
        config_env = _clean_text(draft.config_env)
        assembled = _assemble_runbook(history, task, body)
        static_error = _validate_static(assembled, body, config_env)
        history.append(
            event_name,
            model=model,
            attempt=attempt + 1,
            mode=mode,
            script=body,
            **({"config_env": config_env} if config_env else {}),
            syntax_ok=static_error is None,
            **(
                {"trigger_error": redact_secrets(trigger_error)}
                if trigger_error and attempt == 0
                else {}
            ),
            **({"syntax_error": static_error} if static_error else {}),
            usage=usage,
        )
        if static_error is None or attempt == max_syntax_repairs:
            if static_error is None:
                _write_config_env(output, config_env)
            return assembled
        prev_body = body
        prev_config_env = config_env
    return assembled


def _draft_via_continuation(
    output: Path,
    history: RunHistory,
    task: DeploymentTask,
    *,
    client: LLMClient,
    model: str,
    event_name: str,
    system_prompt: str,
    messages: list[dict[str, str]],
    trigger_error: str | None,
    max_syntax_repairs: int,
) -> str:
    thread = [dict(msg) for msg in messages]
    if trigger_error:
        thread.append({"role": "user", "content": _repair_prompt(trigger_error)})

    def _fetch(
        attempt: int, prev_body: str | None, prev_config_env: str, static_error: str | None
    ) -> tuple[RunbookDraft, dict[str, int]]:
        if attempt > 0 and prev_body is not None and static_error is not None:
            draft_obj: dict[str, str] = {"script": prev_body}
            if prev_config_env:
                draft_obj["config_env"] = prev_config_env
            thread.append({"role": "assistant", "content": json.dumps(draft_obj, ensure_ascii=False)})
            thread.append({"role": "user", "content": _repair_prompt(static_error)})
        return client.complete(RunbookDraft, system_prompt=system_prompt, messages=thread)

    return _run_draft_loop(
        output,
        history,
        task,
        model=model,
        event_name=event_name,
        mode="session",
        trigger_error=trigger_error,
        max_syntax_repairs=max_syntax_repairs,
        fetch_draft=_fetch,
    )


def _draft_via_fallback(
    output: Path,
    history: RunHistory,
    task: DeploymentTask,
    *,
    client: LLMClient,
    model: str,
    event_name: str,
    previous_script: str | None,
    validation_error: str | None,
    max_syntax_repairs: int,
) -> str:
    base = _fallback_payload(
        output,
        history,
        task,
        previous_script=previous_script,
        validation_error=validation_error,
    )

    def _fetch(
        attempt: int, prev_body: str | None, _prev_config_env: str, static_error: str | None
    ) -> tuple[RunbookDraft, dict[str, int]]:
        payload = (
            {**base, "previous_script": prev_body, "validation_error": static_error}
            if attempt > 0 and prev_body is not None and static_error is not None
            else dict(base)
        )
        return client.complete(RunbookDraft, instructions=_FALLBACK_INSTRUCTIONS, payload=payload)

    return _run_draft_loop(
        output,
        history,
        task,
        model=model,
        event_name=event_name,
        mode="fallback",
        trigger_error=validation_error,
        max_syntax_repairs=max_syntax_repairs,
        fetch_draft=_fetch,
    )


def synthesize_runbook(
    output: Path,
    history: RunHistory,
    task: DeploymentTask,
    *,
    model: str,
    max_syntax_repairs: int = DEFAULT_MAX_SYNTAX_REPAIRS,
) -> str:
    """Synthesize a syntax-checked runbook.sh (+ config.env.example) via the KV-cached session."""
    client = LLMClient(model=model)
    session = _continuation_session(output, history, task)
    if session is not None:
        system_prompt, messages = session
        try:
            return _draft_via_continuation(
                output,
                history,
                task,
                client=client,
                model=model,
                event_name="runbook_synthesized",
                system_prompt=system_prompt,
                messages=messages,
                trigger_error=None,
                max_syntax_repairs=max_syntax_repairs,
            )
        except LLMError:
            pass
    return _draft_via_fallback(
        output,
        history,
        task,
        client=client,
        model=model,
        event_name="runbook_synthesized",
        previous_script=None,
        validation_error=None,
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
    """Repair a failing runbook.sh on the same KV-cached session, keeping config.env in sync."""
    client = LLMClient(model=model)
    session = _continuation_session(output, history, task)
    if session is not None:
        system_prompt, messages = session
        if messages[-1]["role"] != "assistant":
            messages.append(
                {
                    "role": "assistant",
                    "content": json.dumps(
                        {"script": _extract_body(current_script)}, ensure_ascii=False
                    ),
                }
            )
        try:
            return _draft_via_continuation(
                output,
                history,
                task,
                client=client,
                model=model,
                event_name="runbook_repaired",
                system_prompt=system_prompt,
                messages=messages,
                trigger_error=error,
                max_syntax_repairs=max_syntax_repairs,
            )
        except LLMError:
            pass
    return _draft_via_fallback(
        output,
        history,
        task,
        client=client,
        model=model,
        event_name="runbook_repaired",
        previous_script=_extract_body(current_script),
        validation_error=error,
        max_syntax_repairs=max_syntax_repairs,
    )


def generate_handover(
    output: Path,
    history: RunHistory,
    task: DeploymentTask,
    *,
    model: str,
    replay_passed: bool | None = None,
    replay_duration_seconds: float | None = None,
) -> Path | None:
    """Generate a concise HANDOVER.md once after verification/replay on the same KV-cached session."""
    client = LLMClient(model=model)
    session = _continuation_session(output, history, task)
    draft: HandoverDraft | None = None
    usage: dict[str, int] = {}
    mode = "session"
    if session is not None:
        system_prompt, messages = session
        thread = [dict(msg) for msg in messages]
        if thread[-1]["role"] == "user":
            thread[-1]["content"] = f"{thread[-1]['content']}\n\n{_HANDOVER_PROMPT}"
        else:
            thread.append({"role": "user", "content": _HANDOVER_PROMPT})
        try:
            draft, usage = client.complete(
                HandoverDraft,
                system_prompt=system_prompt,
                messages=thread,
            )
        except LLMError:
            draft = None
    if draft is None:
        mode = "fallback"
        runbook_path = output / "runbook.sh"
        runbook_text = runbook_path.read_text(encoding="utf-8") if runbook_path.is_file() else ""
        payload = {
            "objective": task.task.objective,
            "environment": task.environment.model_dump(exclude={"kubeconfig"}),
            "runbook_body": _extract_body(runbook_text),
            "acceptance_checks": task.task.check,
        }
        try:
            draft, usage = client.complete(
                HandoverDraft,
                instructions=_HANDOVER_PROMPT,
                payload=payload,
            )
        except LLMError:
            return None
    markdown = _clean_text(draft.markdown)
    if replay_passed is not None:
        status_label = "PASS" if replay_passed else "FAIL"
        dur_note = f" in {replay_duration_seconds:.1f}s" if replay_duration_seconds is not None else ""
        markdown += (
            f"\n\n---\n**Replay Verification:** `{status_label}`{dur_note} "
            "(clean target, 0 LLM tokens)\n"
        )
    handover_path = output / "HANDOVER.md"
    handover_path.write_text(markdown.strip() + "\n", encoding="utf-8")
    history.append("handover_generated", model=model, mode=mode, usage=usage)
    return handover_path
