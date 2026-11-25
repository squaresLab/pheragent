"""A small, resumable deployment agent loop."""

from __future__ import annotations

import json
import os
import shlex
import time
from collections.abc import Sequence
from pathlib import Path

from .components import HarnessComponent, TurnContext, build_instructions, default_components
from .console import console, format_duration
from .history import RunHistory
from .interaction import input_state, input_value, missing_inputs, prompt_for_inputs
from .llm import LLMClient, LLMError
from .redaction import redact_secrets
from .runtime import execute_command
from .sandbox import Sandbox
from .serialization import load_yaml, write_json, write_yaml
from .sources import DeploymentSources
from .task import Decision, DeploymentTask

_BASE_INSTRUCTIONS = """You are a senior DevOps engineer progressively deploying a system.

The task objective is authoritative. The context supplies source workspace paths and prior
component records. Start by finding deployment entrypoints and observing the target.

Make one decision per turn.
CRITICAL: Output exactly ONE single JSON object representing your immediate next decision.
Do NOT output multiple JSON objects, a list of decisions, or future steps. Wait for the
execution result before making the next decision.
- shell: run one ordinary argv command such as ls, find, rg, wc, sed, git, docker, kubectl,
  helm, terraform, ansible, make, or a repository script. Commands are argv, not shell pipelines.
- ask: request one atomic external value. Use a stable input name and mark secrets sensitive.
- record: record one component or outcome as deployed or not deployed. A deployed record must
  cite every successful shell event needed to reproduce the change, including file repairs.
  Put actual post-install checks in verification_events and include them in evidence_events.
  A not-deployed record must state the exact human action needed. A record is a checkpoint,
  not a final report. Immediately after runtime evidence verifies or rules out an outcome, record
  it before more investigation. Cite relevant shell event sequence numbers.
- finish: use after no safe, independent deployment work remains and the current outcome has
  been recorded.

Source inspection: use normal file commands. Locate root guidance and follow relevant links.
Use ["wc", "-l", "file"] to learn a file's length and ["sed", "-n", "1,120p", "file"]
to read a range. Do not include shell quote characters in argv. A range is not the whole file.
If output is truncated, the feedback gives the full log path and omitted range;
read what is missing before deciding that information is absent. Prefer complete high-signal
files when practical, but do not reread unchanged sections without a new question. Original
sources remain untouched; commands run in a per-run workspace. working_directory is an ordinary
path inside it, such as repo-name/deploy, and defaults to the workspace root.

Verification must use executable checks whose success directly proves the required runtime
condition. A command that only lists or reports state is not proof merely because it exits zero;
interpret its output and prefer a predicate that exits nonzero when the condition is absent.
Before recording deployed, let transient starting, pending, or unknown states settle, verify each
required component is ready, and verify intended user-visible or health behavior when available.
For an aggregate outcome, verify every included component or record unverified components
separately. One healthy endpoint does not prove that an aggregate system is deployed.

Complete the task's deliverables; repository guidance explains how but does not replace the
task. Prefer repository-defined entrypoints. Preserve successful repairs as short reusable
patterns. If runtime behavior contradicts source, inspect the running artifact, then prefer
the smallest source-defined rebuild, reconfiguration, or redeployment.

A failed command is feedback. Diagnose it in the next turn, change the state or approach, and
continue. Once evidence establishes the root cause, stop investigating and attempt the smallest
safe source-supported repair. Make another observation only when one unresolved question could
change the next action. Before recording an outcome as not deployed, check for an analogous
successful repair, then check sources for a local build, configuration, or deployment action,
and attempt it when safe. Work is blocked only after an actual policy denial, missing required
input, failed repair, or confirmed absence of a source-supported action. A local build using a
repository-declared artifact name is not an external version-policy change. If one component
cannot progress, record it as not deployed and continue independent work. Do not stop merely
because one component is blocked. Unknown commands are permitted; destructive, host, cloud,
target, namespace, secret, and public-boundary changes may require human approval."""


def _restored_state(history: RunHistory) -> tuple[dict, dict, int]:
    components: dict[str, dict] = {}
    latest_feedback: dict = {}
    iteration = 0
    for event in history.events():
        iteration = max(iteration, event.get("iteration", 0))
        if event["event"] == "component_recorded":
            components[event["component"]] = {
                "name": event["component"],
                "deployed": event["deployed"],
                "reason": event["reason"],
                "evidence_events": event.get("evidence_events", []),
                "verification_events": event.get("verification_events", []),
                "human_action": event.get("human_action"),
            }
        elif event["event"] in {"shell_result", "input_result", "record_result"}:
            latest_feedback = event.get("result", {})
            if event["event"] == "shell_result":
                latest_feedback = {**latest_feedback, "event_sequence": event["sequence"]}
    return components, latest_feedback, iteration


def _successful_shell_events(history: RunHistory, sequences: list[int]) -> bool:
    successful = {
        event["sequence"]
        for event in history.events()
        if event["event"] == "shell_result" and event.get("exit_code") == 0
    }
    return bool(sequences) and set(sequences) <= successful


def _component_report(components: dict[str, dict]) -> list[dict]:
    return [components[name] for name in sorted(components)]


def _finished_status(components: dict[str, dict]) -> str:
    deployed = [item for item in components.values() if item["deployed"]]
    if not components:
        return "FAILED"
    if len(deployed) == len(components):
        return "SUCCESS"
    return "PARTIAL_SUCCESS" if deployed else "FAILED"


def _shared_source_cache(output: Path) -> Path:
    """Share one .source-cache under .pheragent when running there; keep tmp dirs isolated."""
    for ancestor in output.resolve().parents:
        if ancestor.name == ".pheragent":
            return ancestor / ".source-cache"
    return output.parent / ".source-cache"


def _report_shell_step(iteration: int, max_cycles: int, decision: Decision, result: dict) -> None:
    status = result.get("status", "")
    execution = result.get("execution", {})
    ok = status == "succeeded"
    warn = status in {"dry_run", "approval_required", "declined"}
    exit_code = execution.get("exit_code")
    meta = None
    if execution.get("timed_out"):
        meta = "timed out"
    elif not ok and exit_code is not None:
        meta = f"exit {exit_code}"
    elif not ok and status:
        meta = status.replace("_", " ")
    cmd_text = redact_secrets(shlex.join(result.get("command", decision.command)))
    summary = redact_secrets(decision.reason) or cmd_text
    detail = None
    if not ok:
        raw_err = next(
            (
                str(field)
                for field in (
                    execution.get("stderr"),
                    execution.get("stdout"),
                    result.get("reason"),
                )
                if field
            ),
            "",
        )
        tail_lines = [line for line in redact_secrets(raw_err).splitlines() if line.strip()][-5:]
        detail = "\n".join([f"$ {cmd_text}", *tail_lines])
    console.step(
        iteration,
        max_cycles,
        "shell",
        summary,
        ok=ok,
        warn=warn,
        duration=execution.get("duration_seconds"),
        meta=meta,
        detail=detail,
        log_path=execution.get("output_log"),
    )


def run_deployment_agent(
    task_path: Path,
    output: Path,
    *,
    model: str = "gpt-5.6-terra",
    execute: bool = False,
    resume: bool = False,
    decide=None,
    harness_components: Sequence[HarnessComponent] | None = None,
    sandbox: bool = False,
) -> dict:
    started = time.monotonic()
    task_path = task_path.resolve()
    task = DeploymentTask.model_validate(load_yaml(task_path))
    if decide is None and not os.getenv("OPENAI_API_KEY"):
        raise ValueError("OPENAI_API_KEY is required before acquiring deployment sources")
    if task.environment.kubeconfig:
        task.environment.kubeconfig = (task_path.parent / task.environment.kubeconfig).resolve()
        if not task.environment.kubeconfig.is_file():
            raise ValueError("environment.kubeconfig does not exist")
    if resume:
        if not (output / "events.jsonl").is_file():
            raise ValueError("--resume requires an existing run with events.jsonl")
        previous = DeploymentTask.model_validate(json.loads((output / "task.json").read_text()))
        task.inputs = {**previous.inputs, **task.inputs}
    else:
        output.mkdir(parents=True, exist_ok=False)

    active_components = (
        tuple(harness_components) if harness_components is not None else default_components()
    )
    harness_names = [component.name for component in active_components]
    instructions = build_instructions(_BASE_INSTRUCTIONS, active_components)

    write_json(output / "task.json", task)
    history = RunHistory(output)
    history.append(
        "run_resumed" if resume else "run_started",
        model=model,
        execute=execute,
        harness=harness_names,
        sandbox=sandbox,
    )
    target_label = task.environment.context or task.environment.type
    mode_label = "execute" if execute else "dry-run"
    sandbox_label = "sandbox" if sandbox else "unsandboxed"
    console.header(output.name, f"{model} · {target_label} · {mode_label} · {sandbox_label}")
    active_sandbox = Sandbox.for_run(output / "workspace", task) if sandbox else None
    for component in active_components:
        component.on_start(output, history)

    history.append("source_acquisition_started", sources=task.sources.model_dump(mode="json"))
    try:
        with console.phase("Preparing workspace"):
            acquired = DeploymentSources.acquire(
                task,
                base=task_path.parent,
                cache_dir=_shared_source_cache(output),
                workspace=output / "workspace",
            )
    except Exception as exc:
        history.append("source_acquisition_failed", reason=str(exc))
        raise
    write_json(output / "sources.json", acquired.manifest)
    if not resume:
        history.append("sources_acquired", sources=acquired.manifest.model_dump(mode="json"))
    sources = acquired.tools
    client = LLMClient(model=model)
    components, latest_feedback, start_iteration = _restored_state(history)
    inputs = input_state(task, task_path.parent)
    status, reason = "BUDGET_EXHAUSTED", "request budget exhausted"
    iteration = start_iteration

    for iteration in range(start_iteration + 1, task.budgets.max_cycles + 1):
        elapsed = time.monotonic() - started
        remaining_seconds = task.budgets.max_runtime_minutes * 60 - elapsed
        if remaining_seconds <= 0:
            reason = "runtime budget exhausted"
            break
        task_context = {
            "objective": task.task.objective,
            "target": task.environment.model_dump(exclude={"kubeconfig"}),
            "constraints": task.constraints.model_dump(),
            "available_inputs": inputs,
            "sources": list(sources.sources),
            "workspace": str(output / "workspace"),
            **({"check": task.task.check} if task.task.check else {}),
        }
        requests_left = task.budgets.max_cycles - iteration + 1
        ctx = TurnContext(
            output=output,
            history=history,
            iteration=iteration,
            requests_left=requests_left,
            remaining_seconds=remaining_seconds,
        )
        payload: dict = {
            "task": task_context,
            "recorded_components": {
                name: component["deployed"] for name, component in components.items()
            },
        }
        for component in active_components:
            component.before_turn(ctx, payload)

        history.append(
            "model_request",
            iteration=iteration,
            model=model,
            instructions=instructions,
            payload=payload,
        )
        try:
            with console.phase(f"Thinking ({model} · {iteration}/{task.budgets.max_cycles})"):
                decision, call_usage = (
                    decide(payload, iteration)
                    if decide
                    else client.complete(
                        Decision,
                        instructions=instructions,
                        payload=payload,
                        on_attempt=lambda attempt, _iteration=iteration: history.append(
                            "model_attempt",
                            iteration=_iteration,
                            **{key: value for key, value in attempt.items() if key != "usage"},
                            token_usage=attempt.get("usage", {}),
                        ),
                    )
                )
        except Exception as exc:
            history.append(
                "model_error",
                iteration=iteration,
                reason=str(exc),
                response=getattr(exc, "response", ""),
                usage=exc.usage if isinstance(exc, LLMError) else {},
            )
            console.step(
                iteration,
                task.budgets.max_cycles,
                "error",
                redact_secrets(str(exc)),
                ok=False,
            )
            status, reason = "FAILED", f"decision failed: {exc}"
            break
        history.append(
            "decision",
            iteration=iteration,
            value=decision.model_dump(),
            usage=call_usage,
        )
        if decision.action == "finish":
            status, reason = _finished_status(components), decision.reason
            console.step(
                iteration,
                task.budgets.max_cycles,
                "finish",
                redact_secrets(decision.reason),
                ok=status == "SUCCESS",
                warn=status == "PARTIAL_SUCCESS",
            )
            break

        if decision.action == "ask":
            history.append(
                "input_requested",
                iteration=iteration,
                inputs=[item.model_dump() for item in decision.required_inputs],
            )
            state = {"inputs": inputs}
            provided = prompt_for_inputs(task, state, decision)
            inputs = state["inputs"]
            missing = missing_inputs(state, decision.required_inputs)
            if provided:
                write_json(output / "task.json", task)
                history.append("human_input", iteration=iteration, inputs=provided)
            console.step(
                iteration,
                task.budgets.max_cycles,
                "ask",
                redact_secrets(decision.reason),
                ok=not missing,
                warn=bool(missing),
            )
            if missing:
                request = {
                    "status": "WAITING_FOR_INPUT",
                    "reason": decision.reason,
                    "required_inputs": [item.model_dump() for item in missing],
                }
                write_yaml(output / "human-request.yaml", request)
                status, reason, latest_feedback = "WAITING_FOR_INPUT", decision.reason, request
                history.append("input_result", iteration=iteration, result=request)
                break
            latest_feedback = {"status": "inputs_provided", "inputs": provided}
            history.append("input_result", iteration=iteration, result=latest_feedback)
            continue

        if decision.action == "record":
            valid_evidence = _successful_shell_events(history, decision.evidence_events)
            valid_checks = _successful_shell_events(history, decision.verification_events)
            if decision.deployed and (not valid_evidence or not valid_checks):
                latest_feedback = {
                    "status": "record_rejected",
                    "reason": "deployed requires successful shell evidence and verification events",
                }
            else:
                component = {
                    "name": decision.component,
                    "deployed": decision.deployed,
                    "reason": decision.reason,
                    "evidence_events": decision.evidence_events,
                    "verification_events": decision.verification_events,
                    "human_action": decision.human_action,
                }
                components[decision.component or ""] = component
                history.append(
                    "component_recorded",
                    iteration=iteration,
                    component=decision.component,
                    deployed=decision.deployed,
                    reason=decision.reason,
                    evidence_events=decision.evidence_events,
                    verification_events=decision.verification_events,
                    human_action=decision.human_action,
                )
                latest_feedback = {"status": "recorded", **component}
            history.append("record_result", iteration=iteration, result=latest_feedback)
            rejected = latest_feedback.get("status") == "record_rejected"
            record_label = (
                f"{decision.component}: rejected"
                if rejected
                else f"{decision.component}: {'deployed' if decision.deployed else 'not deployed'}"
            )
            console.step(
                iteration,
                task.budgets.max_cycles,
                "record",
                redact_secrets(record_label),
                ok=not rejected and bool(decision.deployed),
                warn=not rejected and not decision.deployed,
                detail=latest_feedback.get("reason") if rejected else None,
            )
            continue

        stdin_value = None
        stdin_sensitive = False
        if decision.stdin_input:
            if not inputs.get(decision.stdin_input, {}).get("available"):
                latest_feedback = {
                    "status": "needs_revision",
                    "reason": f"stdin input is unavailable: {decision.stdin_input}",
                }
                history.append("shell_result", iteration=iteration, result=latest_feedback)
                console.step(
                    iteration,
                    task.budgets.max_cycles,
                    "shell",
                    redact_secrets(latest_feedback["reason"]),
                    ok=False,
                )
                continue
            stdin_value, stdin_sensitive = input_value(task, decision.stdin_input, task_path.parent)

        for component in active_components:
            component.before_shell(ctx)
        result = execute_command(
            decision,
            task,
            sources,
            output / "workspace",
            enabled=execute,
            timeout=max(1, min(1800, int(remaining_seconds))),
            stdin_value=stdin_value,
            stdin_sensitive=stdin_sensitive,
            log_path=output / "actions" / f"{iteration:04d}.log",
            sandbox=active_sandbox,
            on_event=lambda event, data, _iteration=iteration: history.append(
                event, iteration=_iteration, **data
            ),
        )
        _report_shell_step(iteration, task.budgets.max_cycles, decision, result)
        extra_fields: dict = {}
        for component in active_components:
            component.after_shell(ctx, decision, result, extra_fields)

        execution = result.get("execution", {})
        event = history.append(
            "shell_result",
            iteration=iteration,
            command=result.get("command", decision.command),
            working_directory=result.get("working_directory", decision.working_directory),
            state_changing=result.get("state_changing", False),
            exit_code=execution.get("exit_code"),
            result=result,
            **extra_fields,
        )
        latest_feedback = {**result, "event_sequence": event["sequence"]}
        for component in active_components:
            component.after_shell_logged(ctx)

    workspace_diff = sources.workspace_diff(output / "workspace")
    if workspace_diff:
        (output / "workspace.diff").write_text(workspace_diff, encoding="utf-8")
    report = {
        "status": status,
        "reason": reason,
        "cycles": iteration,
        "duration_seconds": round(time.monotonic() - started, 2),
        "usage": history.usage(),
        "model": model,
        "harness": harness_names,
        "components": _component_report(components),
        "latest_feedback": latest_feedback,
        **({"workspace_diff": "workspace.diff"} if workspace_diff else {}),
    }
    for component in active_components:
        component.on_report(report)
    write_json(output / "final-report.json", report)
    history.append("stop", result=report)
    runbook = output / "runbook.sh"
    runbook.write_text(history.runbook(task), encoding="utf-8")
    runbook.chmod(0o755)
    usage = report["usage"]
    console.summary(
        status,
        {
            "cycles": f"{iteration}/{task.budgets.max_cycles}",
            "time": format_duration(report["duration_seconds"]),
            "tokens": f"{usage.get('total_tokens', 0):,}",
        },
    )
    return report
