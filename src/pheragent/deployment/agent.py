"""A small, resumable deployment agent loop."""

from __future__ import annotations

import json
import os
import shlex
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path

from .components import HarnessComponent, TurnContext, build_instructions, default_components
from .console import console, format_duration
from .history import RunHistory
from .interaction import (
    InputProvider,
    input_feedback_values,
    input_state,
    missing_inputs,
    prompt_for_inputs,
)
from .llm import LLMClient, LLMError, check_credentials
from .redaction import redact_secrets
from .runbook import generate_handover, synthesize_runbook
from .runtime import (
    execute_command,
    is_state_changing,
    probe_clean_target,
    run_acceptance_checks,
)
from .sandbox import Sandbox
from .serialization import load_yaml, write_json, write_yaml
from .sources import DeploymentSources
from .task import MAX_COMMANDS_PER_TURN, Decision, DeploymentTask

_BASE_INSTRUCTIONS = f"""You are a senior DevOps engineer deploying a system to the declared target.

Follow the task objective and constraints. Output ONE JSON object per turn:
- shell: run 1 to {MAX_COMMANDS_PER_TURN} argv commands in commands (e.g., [["ls"], ["pwd"]]).
  All commands run in order and every output is returned. Commands execute directly as argv (no
  implicit shell parsing of |, >, or <<); prefer concise flags (rg -n, --format, --tail 40) over
  dumping huge files or raw JSON. Set working_directory to a short relative workspace path
  (e.g., "repo-name") or null for workspace root.
- ask: request external user-owned values that cannot be generated locally (mark secrets sensitive;
  generate local secrets yourself instead of asking).
- finish: set deployed=true with verification_events citing passing verification shell event
  numbers once required services are running and the task's acceptance checks pass.

Start by locating deployment entrypoints and observing target state. Prefer repository-defined
entrypoints and minimal source-supported repairs. Respect all task constraints, and finish
immediately once the acceptance checks pass without extra unrequested edits."""


_INTERACTIVE_GUIDANCE = (
    "\n\nHuman collaboration: Before mutating the target, inspect the repo and target first. "
    "If external operator decisions are required (domain/Ingress, external DB, KMS/private "
    "credentials, persistence mode), batch them into one concise ask with kind "
    "(text/choice/confirm/file/secret), choices, and sensible defaults; only ask again later "
    "if a new external requirement arises."
)

_AUTONOMOUS_GUIDANCE = (
    "\n\nAutonomous mode: No operator is available. Do not call ask; install missing local tools "
    "yourself and use pre-supplied task inputs, safe local defaults, or generated secrets."
)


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
        elif event["event"] in {"shell_result", "input_result", "record_result", "finish_result"}:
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


def _shared_source_cache(output: Path) -> Path:
    """Share one .source-cache under .pheragent when running there; keep tmp dirs isolated."""
    for ancestor in output.resolve().parents:
        if ancestor.name == ".pheragent":
            return ancestor / ".source-cache"
    return output.parent / ".source-cache"


def _report_shell_step(
    iteration: int,
    max_cycles: int,
    decision: Decision,
    result: dict,
    *,
    command: list[str] | None = None,
    batched: bool = False,
) -> None:
    status = result.get("status", "")
    execution = result.get("execution", {})
    ok = status == "succeeded"
    warn = status in {"dry_run", "approval_required", "declined"}
    exit_code = execution.get("exit_code")
    meta = (
        "timed out"
        if execution.get("timed_out")
        else (
            f"exit {exit_code}"
            if not ok and exit_code is not None
            else (status.replace("_", " ") if not ok and status else None)
        )
    )
    cmd_text = redact_secrets(shlex.join(result.get("command") or command or decision.command))
    summary = f"$ {cmd_text}" if batched else (redact_secrets(decision.reason) or cmd_text)
    detail = None
    if not ok:
        raw_err = str(
            execution.get("stderr") or execution.get("stdout") or result.get("reason") or ""
        )
        tail = [line for line in redact_secrets(raw_err).splitlines() if line.strip()][-5:]
        detail = "\n".join(tail if batched else [f"$ {cmd_text}", *tail]) or None
    console.step(
        iteration,
        max_cycles,
        "shell",
        summary,
        ok=ok,
        warn=warn,
        substep=batched,
        duration=execution.get("duration_seconds"),
        meta=meta,
        detail=detail,
        log_path=execution.get("output_log"),
    )


def _request_decision(
    client: LLMClient,
    history: RunHistory,
    *,
    instructions: str,
    task_context: dict,
    payload: dict,
    max_cycles: int,
    iteration: int,
    decide=None,
) -> tuple[Decision, dict[str, int]]:
    if decide is not None:
        return decide(payload, iteration)
    chat_task = {k: v for k, v in task_context.items() if k != "workspace"}
    tail_notes = {
        k: v
        for k, v in payload.items()
        if k not in {"task", "recent_history", "remaining_budget"}
    }

    def on_attempt(attempt: dict) -> None:
        history.append(
            "model_attempt",
            iteration=iteration,
            **{key: value for key, value in attempt.items() if key != "usage"},
            token_usage=attempt.get("usage", {}),
        )

    messages = history.conversation_messages(
        chat_task, max_cycles=max_cycles, tail_notes=tail_notes
    )
    try:
        return client.complete(
            Decision,
            instructions=instructions,
            messages=messages,
            on_attempt=on_attempt,
        )
    except LLMError as exc:
        if exc.status != "content_policy":
            raise
        history.append("model_retry", iteration=iteration, reason="content_policy_compaction")
        compact_messages = history.conversation_messages(
            chat_task,
            max_cycles=max_cycles,
            tail_notes=tail_notes,
            compact_outputs=True,
        )
        return client.complete(
            Decision,
            instructions=instructions,
            messages=compact_messages,
            on_attempt=on_attempt,
        )


def _execute_shell_turn(
    decision: Decision,
    task: DeploymentTask,
    sources,
    *,
    ctx: TurnContext,
    active_components: Sequence[HarnessComponent],
    execute: bool,
    deadline: float,
    sandbox: Sandbox | None,
    task_base: Path | None = None,
) -> dict:
    """Run every validated argv command in one shell turn and return all outputs."""
    commands = decision.shell_commands()
    for component in active_components:
        component.before_shell(ctx)

    batched = len(commands) > 1
    if batched and decision.reason:
        console.step(
            ctx.iteration,
            task.budgets.max_cycles,
            "shell",
            redact_secrets(decision.reason),
            info=True,
        )

    latest_feedback: dict = {}
    for step_index, cmd in enumerate(commands, start=1):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        log_name = (
            f"{ctx.iteration:04d}.log"
            if not batched
            else f"{ctx.iteration:04d}-{step_index:02d}.log"
        )
        result = execute_command(
            decision,
            task,
            sources,
            ctx.output / "workspace",
            command=cmd,
            enabled=execute,
            timeout=max(1, int(remaining)),
            log_path=ctx.output / "actions" / log_name,
            sandbox=sandbox,
            task_base=task_base,
            on_event=lambda event, data, _iteration=ctx.iteration: ctx.history.append(
                event, iteration=_iteration, **data
            ),
        )
        _report_shell_step(
            ctx.iteration,
            task.budgets.max_cycles,
            decision,
            result,
            command=cmd,
            batched=batched,
        )
        extra_fields: dict = {}
        for component in active_components:
            component.after_shell(ctx, decision, result, extra_fields)

        execution = result.get("execution", {})
        event = ctx.history.append(
            "shell_result",
            iteration=ctx.iteration,
            command=result.get("command", cmd),
            working_directory=result.get("working_directory", decision.working_directory),
            state_changing=result.get("state_changing", False),
            exit_code=execution.get("exit_code"),
            result=result,
            **extra_fields,
        )
        latest_feedback = {**result, "event_sequence": event["sequence"]}

    for component in active_components:
        component.after_shell_logged(ctx)
    return latest_feedback


StepHandler = Callable[[Decision, list[list[str]]], tuple[str, str]]
InterruptHandler = Callable[[], tuple[str, str]]
PreflightHandler = Callable[[], bool]


def _prompt_preflight_continue() -> bool:
    """Confirm whether to continue when task.check already passes before deployment."""
    try:
        choice = input("Continue deploying anyway? [c] continue / [q] abort [q]: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return False
    return choice in {"c", "continue", "y", "yes"}


def _prompt_step_action(decision: Decision, commands: list[list[str]]) -> tuple[str, str]:
    """Ask the operator whether to run, skip, steer, or pause a state-changing shell turn."""
    print(file=sys.stderr)
    reason = redact_secrets(decision.reason)
    if reason:
        print(f"Proposed write turn: {reason}", file=sys.stderr)
    if decision.working_directory:
        print(f"  cwd: {decision.working_directory}", file=sys.stderr)
    for cmd in commands:
        tag = "[write]" if is_state_changing(cmd) else "[read]"
        print(f"  {tag} $ {redact_secrets(shlex.join(cmd))}", file=sys.stderr)
    while True:
        try:
            choice = (
                input("Action [y] run / [s] skip / [m] message agent / [q] pause & save [y]: ")
                .strip()
                .lower()
            )
        except (EOFError, KeyboardInterrupt):
            return ("pause", "")
        if choice in {"", "y", "yes", "run"}:
            return ("run", "")
        if choice in {"s", "skip"}:
            return ("skip", "")
        if choice in {"q", "quit", "pause"}:
            return ("pause", "")
        if choice in {"m", "msg", "message"}:
            try:
                note = input("Guidance for agent: ").strip()
            except (EOFError, KeyboardInterrupt):
                return ("pause", "")
            if note:
                return ("message", note)
            print("  (empty guidance; pick an action again)", file=sys.stderr)
            continue
        print("  Enter y, s, m, or q.", file=sys.stderr)


def _prompt_interrupt_action() -> tuple[str, str]:
    """Ask the operator how to handle Ctrl+C between or during turns."""
    print("\nPaused by Ctrl+C.", file=sys.stderr)
    while True:
        try:
            choice = (
                input("Action [c] continue / [m] guide agent / [q] save & exit (--resume) [q]: ")
                .strip()
                .lower()
            )
        except (EOFError, KeyboardInterrupt):
            return ("pause", "")
        if choice in {"", "q", "quit", "pause"}:
            return ("pause", "")
        if choice in {"c", "continue"}:
            return ("continue", "")
        if choice in {"m", "msg", "message"}:
            try:
                note = input("Guidance for agent: ").strip()
            except (EOFError, KeyboardInterrupt):
                return ("pause", "")
            if note:
                return ("message", note)
            print("  (empty guidance; pick an action again)", file=sys.stderr)
            continue
        print("  Enter c, m, or q.", file=sys.stderr)


def _record_operator_shell_outcome(
    history: RunHistory,
    *,
    iteration: int,
    decision: Decision,
    commands: list[list[str]],
    status: str,
    reason: str,
) -> dict:
    """Append one synthetic shell_result when the operator skips, steers, or pauses a turn."""
    first_cmd = commands[0] if commands else decision.command
    result = {"status": status, "reason": reason, "command": first_cmd}
    event = history.append(
        "shell_result",
        iteration=iteration,
        command=first_cmd,
        working_directory=decision.working_directory,
        state_changing=any(is_state_changing(cmd) for cmd in commands),
        exit_code=None,
        result=result,
    )
    return {**result, "event_sequence": event["sequence"]}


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
    interactive: bool = True,
    input_provider: InputProvider | None = None,
    write_handover: bool = True,
    step: bool = False,
    step_handler: StepHandler | None = None,
    interrupt_handler: InterruptHandler | None = None,
    preflight_handler: PreflightHandler | None = None,
) -> dict:
    started = time.monotonic()
    task_path = task_path.resolve()
    task = DeploymentTask.model_validate(load_yaml(task_path))
    if decide is None:
        check_credentials(model)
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
    non_interactive_env = os.getenv("PHERAGENT_NON_INTERACTIVE", "").lower() in {
        "1",
        "true",
        "yes",
    }
    effective_interactive = interactive and not non_interactive_env
    mode_guidance = (
        _INTERACTIVE_GUIDANCE
        if (effective_interactive or input_provider is not None)
        else _AUTONOMOUS_GUIDANCE
    )
    instructions = build_instructions(_BASE_INSTRUCTIONS + mode_guidance, active_components)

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
    initial_inputs = json.loads(json.dumps(inputs))
    status, reason = "BUDGET_EXHAUSTED", "request budget exhausted"
    iteration = start_iteration
    preflight_passed = False

    if execute and not resume and task.task.check:
        already_passing, detail = probe_clean_target(
            task, cwd=output / "workspace", base=task_path.parent, timeout=15
        )
        if already_passing:
            preflight_passed = True
            history.append("preflight_check_passed", detail=detail)
            print(
                "Warning: task.check already passed before deployment "
                "(target may already be running this service or checks are vacuous).",
                file=sys.stderr,
            )
            should_prompt = preflight_handler is not None or (
                effective_interactive and sys.stdin.isatty()
            )
            if should_prompt and not (preflight_handler or _prompt_preflight_continue)():
                status = "ABORTED"
                reason = "aborted: task.check already passed before deployment"

    deadline = started + task.budgets.max_runtime_minutes * 60
    for iteration in range(
        start_iteration + 1,
        start_iteration + 1 if status == "ABORTED" else task.budgets.max_cycles + 1,
    ):
        remaining_seconds = deadline - time.monotonic()
        if remaining_seconds <= 0:
            reason = "runtime budget exhausted"
            break
        decision: Decision | None = None
        turn_recorded = False
        try:
            task_context = {
                "objective": task.task.objective,
                "target": task.environment.model_dump(exclude={"kubeconfig"}),
                "constraints": task.constraints.model_dump(),
                "available_inputs": initial_inputs,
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
            payload: dict = {"task": task_context}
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
                    decision, call_usage = _request_decision(
                        client,
                        history,
                        instructions=instructions,
                        task_context=task_context,
                        payload=payload,
                        max_cycles=task.budgets.max_cycles,
                        iteration=iteration,
                        decide=decide,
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
                deployed = bool(decision.deployed)
                reject_reason: str | None = None
                if deployed:
                    if not _successful_shell_events(history, decision.verification_events):
                        reject_reason = (
                            "finish with deployed=true requires successful verification_events"
                        )
                    elif execute and task.task.check:
                        check_timeout = max(15, min(180, int(remaining_seconds)))
                        checks_ok, detail = run_acceptance_checks(
                            task,
                            cwd=output / "workspace",
                            base=task_path.parent,
                            timeout=check_timeout,
                        )
                        if not checks_ok:
                            reject_reason = f"acceptance check failed: {detail}"
                if reject_reason is not None:
                    latest_feedback = {"status": "finish_rejected", "reason": reject_reason}
                    history.append("finish_result", iteration=iteration, result=latest_feedback)
                    turn_recorded = True
                    console.step(
                        iteration,
                        task.budgets.max_cycles,
                        "finish",
                        f"rejected: {reject_reason}",
                        ok=False,
                        detail=reject_reason,
                    )
                    continue
                outcome = {
                    "name": "deployment",
                    "deployed": deployed,
                    "reason": decision.reason,
                    "evidence_events": decision.verification_events,
                    "verification_events": decision.verification_events,
                }
                components["deployment"] = outcome
                history.append(
                    "component_recorded",
                    iteration=iteration,
                    component="deployment",
                    deployed=deployed,
                    reason=decision.reason,
                    evidence_events=decision.verification_events,
                    verification_events=decision.verification_events,
                )
                history.append(
                    "finish_result", iteration=iteration, result={"status": "finished", **outcome}
                )
                turn_recorded = True
                status, reason = ("SUCCESS" if deployed else "FAILED"), decision.reason
                console.step(
                    iteration,
                    task.budgets.max_cycles,
                    "finish",
                    redact_secrets(decision.reason),
                    ok=deployed,
                )
                break

            if decision.action == "ask":
                history.append(
                    "input_requested",
                    iteration=iteration,
                    inputs=[item.model_dump() for item in decision.required_inputs],
                )
                state = {"inputs": inputs}
                if input_provider is not None:
                    provided = input_provider(task, state, decision)
                else:
                    provided = prompt_for_inputs(
                        task, state, decision, interactive=effective_interactive
                    )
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
                    if not effective_interactive and input_provider is None:
                        latest_feedback = {
                            "status": "autonomous_mode_no_operator",
                            "reason": (
                                "No operator is available in autonomous mode. Install missing "
                                "local tools yourself and use safe local defaults or generated "
                                "secrets; only finish with deployed=false if genuinely blocked "
                                "by a missing external credential."
                            ),
                            "missing_inputs": [item.name for item in missing],
                            **({"provided": provided} if provided else {}),
                        }
                        history.append("input_result", iteration=iteration, result=latest_feedback)
                        turn_recorded = True
                        continue
                    request = {
                        "status": "WAITING_FOR_INPUT",
                        "reason": decision.reason,
                        "required_inputs": [item.model_dump() for item in missing],
                    }
                    write_yaml(output / "human-request.yaml", request)
                    status, reason, latest_feedback = "WAITING_FOR_INPUT", decision.reason, request
                    history.append("input_result", iteration=iteration, result=request)
                    turn_recorded = True
                    break
                latest_feedback = {
                    "status": "inputs_provided",
                    "inputs": provided,
                    "values": input_feedback_values(task, provided),
                }
                history.append("input_result", iteration=iteration, result=latest_feedback)
                turn_recorded = True
                continue

            commands = decision.shell_commands()
            if (
                step
                and execute
                and (effective_interactive or step_handler is not None)
                and any(is_state_changing(cmd) for cmd in commands)
            ):
                action, note = (step_handler or _prompt_step_action)(decision, commands)
                if action == "skip":
                    latest_feedback = _record_operator_shell_outcome(
                        history,
                        iteration=iteration,
                        decision=decision,
                        commands=commands,
                        status="skipped_by_operator",
                        reason="Operator skipped this state-changing shell turn.",
                    )
                    turn_recorded = True
                    console.step(
                        iteration,
                        task.budgets.max_cycles,
                        "shell",
                        redact_secrets(decision.reason),
                        ok=False,
                        warn=True,
                        meta="skipped",
                    )
                    continue
                if action == "message":
                    latest_feedback = _record_operator_shell_outcome(
                        history,
                        iteration=iteration,
                        decision=decision,
                        commands=commands,
                        status="skipped_by_operator",
                        reason="Operator declined execution and sent guidance.",
                    )
                    if note:
                        history.append("operator_note", iteration=iteration, message=note)
                    turn_recorded = True
                    console.step(
                        iteration,
                        task.budgets.max_cycles,
                        "shell",
                        redact_secrets(decision.reason),
                        ok=False,
                        warn=True,
                        meta="operator guidance",
                    )
                    continue
                if action == "pause":
                    latest_feedback = _record_operator_shell_outcome(
                        history,
                        iteration=iteration,
                        decision=decision,
                        commands=commands,
                        status="paused_by_operator",
                        reason="Operator paused before executing this turn.",
                    )
                    turn_recorded = True
                    status, reason = "PAUSED", "paused by operator (resume with --resume)"
                    break

            latest_feedback = _execute_shell_turn(
                decision,
                task,
                sources,
                ctx=ctx,
                active_components=active_components,
                execute=execute,
                deadline=deadline,
                sandbox=active_sandbox,
                task_base=task_path.parent,
            )
            turn_recorded = True
        except KeyboardInterrupt:
            if decision is not None and not turn_recorded:
                if decision.action == "shell":
                    latest_feedback = _record_operator_shell_outcome(
                        history,
                        iteration=iteration,
                        decision=decision,
                        commands=decision.shell_commands(),
                        status="interrupted_by_operator",
                        reason="Operator interrupted command execution with Ctrl+C.",
                    )
                else:
                    latest_feedback = {
                        "status": "interrupted_by_operator",
                        "reason": "Operator interrupted turn with Ctrl+C.",
                    }
                    event_name = "input_result" if decision.action == "ask" else "finish_result"
                    history.append(event_name, iteration=iteration, result=latest_feedback)
            if not effective_interactive and interrupt_handler is None:
                status, reason = "PAUSED", "interrupted by operator (resume with --resume)"
                if decision is None:
                    iteration -= 1
                break
            action, note = (interrupt_handler or _prompt_interrupt_action)()
            if action == "continue":
                continue
            if action == "message":
                if note:
                    history.append("operator_note", iteration=iteration, message=note)
                continue
            status, reason = "PAUSED", "paused by operator (resume with --resume)"
            if decision is None:
                iteration -= 1
            break

    workspace_diff = sources.workspace_diff(output / "workspace")
    if workspace_diff:
        (output / "workspace.diff").write_text(workspace_diff, encoding="utf-8")
    runbook_text = None
    if status == "SUCCESS" and decide is None:
        try:
            with console.phase("Synthesizing runbook.sh"):
                runbook_text = synthesize_runbook(output, history, task, model=model)
        except LLMError:
            runbook_text = None
    if runbook_text is None:
        runbook_text = history.runbook(task)
    runbook = output / "runbook.sh"
    runbook.write_text(runbook_text, encoding="utf-8")
    runbook.chmod(0o755)
    if status == "SUCCESS" and decide is None and write_handover:
        with console.phase("Writing HANDOVER.md"):
            generate_handover(output, history, task, model=model)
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
        **({"preflight_passed": True} if preflight_passed else {}),
        **({"workspace_diff": "workspace.diff"} if workspace_diff else {}),
    }
    for component in active_components:
        component.on_report(report)
    write_json(output / "final-report.json", report)
    history.append("stop", result=report)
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
