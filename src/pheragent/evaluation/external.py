"""External open-source coding agent adapters for fair head-to-head evaluation.

Keeps external agents (mini-SWE-agent, OpenHands) isolated as subprocess CLIs so
``pyproject.toml`` and ``src/pheragent/deployment/`` remain untouched, while reusing
HerAgent's pinned workspace acquisition, teardown/setup, external verification,
resumable suite execution, and unified metric aggregation.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from ..deployment.history import RunHistory
from ..deployment.llm import _resolve_model
from ..deployment.redaction import redact_secrets
from ..deployment.serialization import load_yaml, write_json
from ..deployment.sources import DeploymentSources
from ..deployment.task import DeploymentTask

_EXTERNAL_PREFIX = "external:"
_RETURN_CODE_RE = re.compile(r"<returncode>\s*(-?\d+)\s*</returncode>")
_DEFAULT_COMMAND_TIMEOUT = 600


@dataclass(frozen=True, slots=True)
class ExternalAdapter:
    name: str
    binary: str
    install_hint: str
    build_command: Callable[
        [DeploymentTask, Path, Path, str, str, Path | None],
        tuple[list[str], dict[str, str]],
    ]
    parse_result: Callable[[Path, int | None, bool, str, str], dict[str, Any]]


def parse_external_variant(specs: list[str]) -> str | None:
    """Return adapter name if variant specs request an external agent, else None."""
    external = [spec for spec in specs if spec.strip().startswith(_EXTERNAL_PREFIX)]
    if not external:
        return None
    if len(specs) != 1:
        raise ValueError(
            f"external agent variant cannot be mixed with harness components: {specs}"
        )
    adapter = external[0].strip()[len(_EXTERNAL_PREFIX) :].strip()
    if adapter not in _ADAPTERS:
        supported = ", ".join(sorted(_ADAPTERS))
        raise ValueError(f"unknown external agent '{adapter}'; supported: {supported}")
    return adapter


def check_external_binary(adapter_name: str) -> str:
    """Fail fast before teardown if the external CLI binary is not on PATH."""
    adapter = _ADAPTERS[adapter_name]
    resolved = shutil.which(adapter.binary)
    if not resolved:
        raise FileNotFoundError(
            f"External agent '{adapter.name}' requires '{adapter.binary}' on PATH. "
            f"Install it with: {adapter.install_hint}"
        )
    return resolved


def run_external_agent(
    adapter_name: str,
    task_path: Path,
    output: Path,
    *,
    model: str,
    timeout: int | None = None,
) -> dict[str, Any]:
    """Run an external CLI agent on the identical pinned workspace and normalize artifacts."""
    adapter = _ADAPTERS[adapter_name]
    check_external_binary(adapter_name)

    started = time.monotonic()
    task_path = task_path.resolve()
    task = DeploymentTask.model_validate(load_yaml(task_path))
    if task.environment.kubeconfig:
        task.environment.kubeconfig = (task_path.parent / task.environment.kubeconfig).resolve()
        if not task.environment.kubeconfig.is_file():
            raise ValueError("environment.kubeconfig does not exist")

    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "task.json", task)

    history = RunHistory(output)
    history.append(
        "run_started",
        model=model,
        execute=True,
        harness=[f"external:{adapter.name}"],
        sandbox=False,
    )
    history.append("source_acquisition_started", sources=task.sources.model_dump(mode="json"))
    try:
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
    history.append("sources_acquired", sources=acquired.manifest.model_dump(mode="json"))

    workspace = (output / "workspace").resolve()
    prompt = _build_external_prompt(task, workspace, list(acquired.tools.sources))
    (output / "external-prompt.txt").write_text(prompt, encoding="utf-8")

    cmd, extra_env = adapter.build_command(task, workspace, output, model, prompt, task_path)
    env = _build_subprocess_env(task, task_path.parent, extra_env)
    wall_timeout = max(
        60,
        timeout if timeout is not None else int(task.budgets.max_runtime_minutes * 60),
    )
    returncode, timed_out, stdout_text, stderr_text = _run_subprocess(
        cmd, cwd=workspace, env=env, timeout=wall_timeout
    )
    duration = round(time.monotonic() - started, 2)

    (output / "external-stdout.log").write_text(redact_secrets(stdout_text), encoding="utf-8")
    if stderr_text:
        (output / "external-stderr.log").write_text(redact_secrets(stderr_text), encoding="utf-8")

    parsed = adapter.parse_result(output, returncode, timed_out, stdout_text, stderr_text)
    _record_normalized_events(history, parsed)

    diff_text = acquired.tools.workspace_diff(workspace)
    if diff_text:
        (output / "workspace.diff").write_text(diff_text, encoding="utf-8")

    status = str(parsed.get("status") or "FAILED")
    reason = redact_secrets(str(parsed.get("reason") or ""))
    usage = parsed.get("usage") or {}
    report: dict[str, Any] = {
        "status": status,
        "reason": reason,
        "cycles": int(parsed.get("cycles") or 0),
        "duration_seconds": duration,
        "usage": {
            "requests": int(usage.get("requests") or 0),
            "input_tokens": int(usage.get("input_tokens") or 0),
            "cached_tokens": int(usage.get("cached_tokens") or 0),
            "output_tokens": int(usage.get("output_tokens") or 0),
            "reasoning_tokens": int(usage.get("reasoning_tokens") or 0),
            "total_tokens": int(usage.get("total_tokens") or 0),
        },
        "cost_usd": parsed.get("cost_usd"),
        "model": model,
        "harness": [f"external:{adapter.name}"],
        "components": [
            {
                "name": "deployment",
                "deployed": status == "SUCCESS",
                "reason": reason,
                "evidence_events": [],
                "verification_events": [],
            }
        ],
        "workspace_diff": "workspace.diff" if diff_text else None,
    }
    history.append("stop", result=report)
    write_json(output / "final-report.json", report)
    return report


def _shared_source_cache(output: Path) -> Path:
    for ancestor in output.resolve().parents:
        if ancestor.name == ".pheragent":
            return ancestor / ".source-cache"
    return output.parent / ".source-cache"


def _build_external_prompt(
    task: DeploymentTask, workspace: Path, source_names: list[str]
) -> str:
    """Provide the exact task context HerAgent sees, with neutral operational guidance."""
    env_info = task.environment.model_dump(exclude={"kubeconfig"})
    constraints = task.constraints.model_dump()
    lines = [
        f"Objective:\n{task.task.objective}",
        f"\nWorkspace directory (cloned repositories are already here): {workspace}",
        f"Available sources under workspace: {', '.join(source_names)}",
        f"Target environment: {json.dumps(env_info)}",
        f"Constraints: {json.dumps(constraints)}",
    ]
    if task.task.check:
        checks = "\n".join(f"  - {cmd}" for cmd in task.task.check)
        lines.append(f"\nAcceptance checks that will verify your deployment:\n{checks}")
    lines.append(
        "\nOperational notes:\n"
        "- Work inside the workspace directory above and keep changes minimal and clean.\n"
        "- Start long-running services detached so commands do not hang.\n"
        "- Run and verify all acceptance checks before finishing."
    )
    return "\n".join(lines) + "\n"


def _build_subprocess_env(
    task: DeploymentTask, task_base: Path, extra_env: dict[str, str]
) -> dict[str, str]:
    env = os.environ.copy()
    if task.environment.kubeconfig:
        env["KUBECONFIG"] = str(task.environment.kubeconfig.resolve())
    for name, item in task.inputs.items():
        if item.value is not None:
            env.setdefault(name, item.value)
        elif item.from_file is not None:
            path = item.from_file if item.from_file.is_absolute() else task_base / item.from_file
            if path.is_file():
                env.setdefault(f"{name}_FILE", str(path.resolve()))
    env.update(extra_env)
    return env


def _run_subprocess(
    cmd: list[str], *, cwd: Path, env: dict[str, str], timeout: int
) -> tuple[int | None, bool, str, str]:
    """Execute external agent in its own process group and kill the whole group on timeout."""
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
        return proc.returncode, False, stdout, stderr
    except subprocess.TimeoutExpired:
        _terminate_process_group(proc)
        stdout, stderr = proc.communicate()
        return None, True, stdout, stderr


def _terminate_process_group(proc: subprocess.Popen[str]) -> None:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        with suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)


def _record_normalized_events(history: RunHistory, parsed: dict[str, Any]) -> None:
    """Emit standard decision and shell_result events so evaluate_run() works identically."""
    for turn in parsed.get("turns") or []:
        iteration = int(turn.get("iteration") or 0)
        history.append(
            "decision",
            iteration=iteration,
            value={"action": "shell", "command": turn.get("command") or []},
            usage=turn.get("usage") or {},
        )
    for step in parsed.get("shells") or []:
        history.append(
            "shell_result",
            iteration=int(step.get("iteration") or 0),
            command=step.get("command") or [],
            working_directory=step.get("working_directory") or ".",
            state_changing=bool(step.get("state_changing", True)),
            exit_code=step.get("exit_code"),
            result={
                "status": "succeeded" if step.get("exit_code") == 0 else "command_failed",
                "command": step.get("command") or [],
            },
        )


def _litellm_model_name(model: str) -> str:
    return _resolve_model(model, os.getenv("OPENAI_BASE_URL"))


def _build_mini_swe_agent_cmd(
    task: DeploymentTask,
    workspace: Path,
    output: Path,
    model: str,
    prompt: str,
    _task_path: Path | None = None,
) -> tuple[list[str], dict[str, str]]:
    traj_path = output / "raw-trajectory.json"
    cfg_dir = output / ".config"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    # Use mini_textbased.yaml + LitellmTextbasedModel (fenced bash blocks) so models that don't
    # emit Chat Completions tool_calls (e.g. gpt-5.6-terra) work reliably, and override 30s timeout.
    cmd_timeout = min(_DEFAULT_COMMAND_TIMEOUT, max(60, int(task.budgets.max_runtime_minutes * 30)))
    cmd = [
        "mini",
        "--agent-class",
        "default",
        "--model-class",
        "minisweagent.models.litellm_textbased_model.LitellmTextbasedModel",
        "-m",
        _litellm_model_name(model),
        "-c",
        "mini_textbased.yaml",
        "-c",
        f"agent.step_limit={task.budgets.max_cycles}",
        "-c",
        f"environment.cwd={workspace}",
        "-c",
        f"environment.timeout={cmd_timeout}",
        "-y",
        "--exit-immediately",
        "-l",
        "0",
        "-o",
        str(traj_path),
        "-t",
        prompt,
    ]
    api_base = os.getenv("OPENAI_BASE_URL")
    if api_base:
        cmd.extend(["-c", f"model.model_kwargs.api_base={api_base}"])
    extra_env = {
        "XDG_CONFIG_HOME": str(cfg_dir),
        "MSWEA_CONFIGURED": "true",
        "MSWEA_COST_TRACKING": "ignore_errors",
    }
    if api_base:
        extra_env["OPENAI_API_BASE"] = api_base
    return cmd, extra_env


def _parse_mini_swe_agent_result(
    output: Path,
    returncode: int | None,
    timed_out: bool,
    stdout_text: str,
    stderr_text: str,
) -> dict[str, Any]:
    traj_path = output / "raw-trajectory.json"
    if not traj_path.is_file():
        status = "BUDGET_EXHAUSTED" if timed_out else "FAILED"
        detail = stderr_text.strip() or stdout_text.strip() or f"exit code {returncode}"
        return {
            "status": status,
            "reason": "runtime budget exhausted" if timed_out else detail[-400:],
            "cycles": 0,
            "usage": {},
            "cost_usd": None,
            "turns": [],
            "shells": [],
        }

    data = json.loads(traj_path.read_text(encoding="utf-8"))
    info = data.get("info") or {}
    stats = info.get("model_stats") or {}
    exit_status = str(info.get("exit_status") or "")
    messages = data.get("messages") or []

    turns: list[dict[str, Any]] = []
    shells: list[dict[str, Any]] = []
    totals = {
        "requests": 0,
        "input_tokens": 0,
        "cached_tokens": 0,
        "output_tokens": 0,
        "reasoning_tokens": 0,
        "total_tokens": 0,
    }
    pending_commands: list[tuple[int, str]] = []
    turn_idx = 0

    for msg in messages:
        role = msg.get("role")
        extra = msg.get("extra") if isinstance(msg.get("extra"), dict) else {}
        raw_usage = _extract_usage_dict(extra.get("response"))
        if role == "assistant" or raw_usage["total_tokens"] > 0:
            turn_idx += 1
            for key in (
                "input_tokens",
                "cached_tokens",
                "output_tokens",
                "reasoning_tokens",
                "total_tokens",
            ):
                totals[key] += raw_usage[key]
            totals["requests"] += 1
            actions = extra.get("actions") if isinstance(extra.get("actions"), list) else []
            first_cmd = ""
            for act in actions:
                cmd_str = str(act.get("command") or "").strip() if isinstance(act, dict) else ""
                if cmd_str:
                    if not first_cmd:
                        first_cmd = cmd_str
                    pending_commands.append((turn_idx, cmd_str))
            turns.append(
                {
                    "iteration": turn_idx,
                    "command": ["bash", "-c", first_cmd] if first_cmd else [],
                    "usage": raw_usage,
                }
            )
        if role in {"tool", "user"} and pending_commands:
            content = _message_text(msg.get("content"))
            rc_match = _RETURN_CODE_RE.search(content)
            if rc_match is not None:
                it, cmd_str = pending_commands.pop(0)
                shells.append(
                    {
                        "iteration": it,
                        "command": _split_shell_cmd(cmd_str),
                        "exit_code": int(rc_match.group(1)),
                        "state_changing": _guess_state_changing(cmd_str),
                    }
                )

    for it, cmd_str in pending_commands:
        shells.append(
            {
                "iteration": it,
                "command": _split_shell_cmd(cmd_str),
                "exit_code": 0 if exit_status == "Submitted" else None,
                "state_changing": _guess_state_changing(cmd_str),
            }
        )

    api_calls = int(stats.get("api_calls") or totals["requests"])
    if api_calls > totals["requests"]:
        totals["requests"] = api_calls
    raw_cost = stats.get("instance_cost")
    cost_usd = (
        round(float(raw_cost), 6) if isinstance(raw_cost, int | float) and raw_cost > 0 else None
    )

    if timed_out or exit_status in {"LimitsExceeded", "StepLimitExceeded", "CostLimitExceeded"}:
        status = "BUDGET_EXHAUSTED"
        reason = "runtime budget exhausted" if timed_out else f"mini-swe-agent {exit_status}"
    elif exit_status == "Submitted":
        status = "SUCCESS"
        submission = str(info.get("submission") or "").strip()
        reason = submission[:300] if submission else "mini-swe-agent submitted completion"
    else:
        status = "FAILED"
        reason = exit_status or stderr_text.strip()[-300:] or f"exit code {returncode}"

    return {
        "status": status,
        "reason": reason,
        "cycles": api_calls or turn_idx,
        "usage": totals,
        "cost_usd": cost_usd,
        "turns": turns,
        "shells": shells,
    }


def _build_openhands_cmd(
    task: DeploymentTask,
    workspace: Path,
    output: Path,
    model: str,
    prompt: str,
    _task_path: Path | None = None,
) -> tuple[list[str], dict[str, str]]:
    cfg_dir = output / ".config"
    conv_dir = output / "openhands-conversations"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    conv_dir.mkdir(parents=True, exist_ok=True)
    resolved_model = _litellm_model_name(model)
    if "/" not in resolved_model:
        resolved_model = f"openai/{resolved_model}"
    # OpenHands CLI uses OPENHANDS_WORK_DIR / cwd (no --workspace-dir flag).
    cmd = [
        "openhands",
        "--headless",
        "--json",
        "--override-with-envs",
        "--always-approve",
        "--exit-without-confirmation",
        "-t",
        prompt,
    ]
    extra_env = {
        "LLM_MODEL": resolved_model,
        "LLM_API_KEY": os.getenv("OPENAI_API_KEY", ""),
        "MAX_ITERATIONS": str(task.budgets.max_cycles),
        "OPENHANDS_WORK_DIR": str(workspace),
        "OPENHANDS_PERSISTENCE_DIR": str(cfg_dir),
        "OPENHANDS_CONVERSATIONS_DIR": str(conv_dir),
    }
    api_base = os.getenv("OPENAI_BASE_URL")
    if api_base:
        extra_env["LLM_BASE_URL"] = api_base
    return cmd, extra_env


def _parse_openhands_result(
    output: Path,
    returncode: int | None,
    timed_out: bool,
    stdout_text: str,
    stderr_text: str,
) -> dict[str, Any]:
    raw_path = output / "raw-events.jsonl"
    raw_path.write_text(redact_secrets(stdout_text), encoding="utf-8")

    turns: list[dict[str, Any]] = []
    shells: list[dict[str, Any]] = []
    acc_usage = {
        "requests": 0,
        "input_tokens": 0,
        "cached_tokens": 0,
        "output_tokens": 0,
        "reasoning_tokens": 0,
        "total_tokens": 0,
    }
    step_usage_sum = dict(acc_usage)
    cost_usd: float | None = None
    finished = False
    hit_limit = False
    last_reason = ""
    turn_idx = 0

    for line in stdout_text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue

        metrics = event.get("llm_metrics") or event.get("metrics") or {}
        if isinstance(metrics, dict):
            acc = metrics.get("accumulated_token_usage")
            if isinstance(acc, dict):
                acc_usage["input_tokens"] = max(
                    acc_usage["input_tokens"], int(acc.get("prompt_tokens") or 0)
                )
                acc_usage["output_tokens"] = max(
                    acc_usage["output_tokens"], int(acc.get("completion_tokens") or 0)
                )
                acc_usage["reasoning_tokens"] = max(
                    acc_usage["reasoning_tokens"], int(acc.get("reasoning_tokens") or 0)
                )
                acc_usage["total_tokens"] = max(
                    acc_usage["total_tokens"],
                    acc_usage["input_tokens"] + acc_usage["output_tokens"],
                )
            raw_cost = metrics.get("accumulated_cost")
            if isinstance(raw_cost, int | float) and raw_cost > 0:
                cost_usd = round(float(raw_cost), 6)

        step_u = _extract_usage_dict(event)
        if step_u["total_tokens"] > 0:
            turn_idx += 1
            for k in (
                "input_tokens",
                "cached_tokens",
                "output_tokens",
                "reasoning_tokens",
                "total_tokens",
            ):
                step_usage_sum[k] += step_u[k]
            step_usage_sum["requests"] += 1
            turns.append({"iteration": turn_idx, "command": [], "usage": step_u})

        action = str(event.get("action") or event.get("kind") or "").casefold()
        args = event.get("args") if isinstance(event.get("args"), dict) else {}
        if action in {"run", "execute_bash", "cmdrunaction"} or (
            isinstance(args.get("command"), str) and args.get("command")
        ):
            cmd_str = str(args.get("command") or event.get("command") or "").strip()
            if cmd_str:
                if turn_idx == 0 or not turns or turns[-1]["iteration"] != turn_idx:
                    turn_idx += 1
                    turns.append(
                        {
                            "iteration": turn_idx,
                            "command": _split_shell_cmd(cmd_str),
                            "usage": {},
                        }
                    )
                shells.append(
                    {
                        "iteration": turn_idx,
                        "command": _split_shell_cmd(cmd_str),
                        "exit_code": None,
                        "state_changing": _guess_state_changing(cmd_str),
                    }
                )
        elif action in {"run_observation", "cmdoutputobservation", "observation"} and shells:
            extras = event.get("extras") if isinstance(event.get("extras"), dict) else {}
            code = extras.get("exit_code", event.get("exit_code"))
            if code is not None and shells[-1]["exit_code"] is None:
                shells[-1]["exit_code"] = int(code)
        elif action in {"finish", "agentfinishaction"}:
            finished = True
            last_reason = str(args.get("final_thought") or event.get("message") or "")
        else:
            event_low = json.dumps(event).casefold()
            if "max_iterations" in event_low or "maximum iteration" in event_low:
                hit_limit = True

    # Harvest exact token, cost, request, and terminal-command stats from OpenHands SDK files.
    # OpenHands rolls sub-agent usage into the root conversation's base_state.json, so pick the
    # root conversation (by stdout Conversation ID, else highest-token base_state.json) to avoid
    # double-counting delegated sub-agent folders.
    conv_dir = output / "openhands-conversations"
    if conv_dir.is_dir():
        root_conv = _pick_openhands_root_conversation(conv_dir, stdout_text)
        if root_conv is not None:
            sdk_usage, sdk_cost = _parse_openhands_base_state(root_conv / "base_state.json")
            if sdk_usage["total_tokens"] > acc_usage["total_tokens"]:
                acc_usage = sdk_usage
            if sdk_cost is not None:
                cost_usd = sdk_cost
        sdk_shells = _parse_openhands_event_files(conv_dir)
        if sdk_shells and not shells:
            shells = sdk_shells

    usage = (
        acc_usage
        if acc_usage["total_tokens"] >= step_usage_sum["total_tokens"]
        else step_usage_sum
    )
    usage["requests"] = max(usage["requests"], turn_idx, len(turns))

    combined_err = f"{stderr_text}\n{stdout_text}".casefold()
    if timed_out or hit_limit or "maximum iteration" in combined_err:
        status = "BUDGET_EXHAUSTED"
        reason = "runtime budget exhausted" if timed_out else "openhands reached max_iterations"
    elif finished or returncode == 0:
        status = "SUCCESS"
        reason = last_reason[:300] or "openhands completed"
    else:
        status = "FAILED"
        reason = stderr_text.strip()[-300:] or f"openhands exited with code {returncode}"

    return {
        "status": status,
        "reason": reason,
        "cycles": max(usage["requests"], turn_idx, len(turns), len(shells)),
        "usage": usage,
        "cost_usd": cost_usd,
        "turns": turns,
        "shells": shells,
    }


def _pick_openhands_root_conversation(conv_dir: Path, stdout_text: str) -> Path | None:
    match = re.search(r"Conversation ID:\s*([0-9a-fA-F-]+)", stdout_text)
    if match:
        cid = match.group(1).replace("-", "")
        candidate = conv_dir / cid
        if (candidate / "base_state.json").is_file():
            return candidate
    best_dir: Path | None = None
    best_tokens = -1
    for state_path in sorted(conv_dir.rglob("base_state.json")):
        usage, _ = _parse_openhands_base_state(state_path)
        if usage["total_tokens"] > best_tokens:
            best_tokens = usage["total_tokens"]
            best_dir = state_path.parent
    return best_dir


def _parse_openhands_base_state(state_path: Path) -> tuple[dict[str, int], float | None]:
    totals = {
        "requests": 0,
        "input_tokens": 0,
        "cached_tokens": 0,
        "output_tokens": 0,
        "reasoning_tokens": 0,
        "total_tokens": 0,
    }
    if not state_path.is_file():
        return totals, None
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return totals, None
    usage_map = (state.get("stats") or {}).get("usage_to_metrics") or {}
    if not isinstance(usage_map, dict):
        return totals, None
    cost_sum = 0.0
    for entry in usage_map.values():
        if not isinstance(entry, dict):
            continue
        acc = entry.get("accumulated_token_usage")
        if isinstance(acc, dict):
            inp = int(acc.get("prompt_tokens") or 0)
            out = int(acc.get("completion_tokens") or 0)
            totals["input_tokens"] += inp
            totals["cached_tokens"] += int(acc.get("cache_read_tokens") or 0)
            totals["output_tokens"] += out
            totals["reasoning_tokens"] += int(acc.get("reasoning_tokens") or 0)
            totals["total_tokens"] += inp + out
        costs = entry.get("costs")
        if isinstance(costs, list):
            totals["requests"] += len(costs)
        raw_cost = entry.get("accumulated_cost")
        if isinstance(raw_cost, int | float) and raw_cost > 0:
            cost_sum += float(raw_cost)
    return totals, round(cost_sum, 6) if cost_sum > 0 else None


def _parse_openhands_event_files(conv_dir: Path) -> list[dict[str, Any]]:
    shells: list[dict[str, Any]] = []
    by_call_id: dict[str, dict[str, Any]] = {}
    step_idx = 0
    for ev_path in sorted(conv_dir.rglob("events/event-*.json")):
        try:
            event = json.loads(ev_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(event, dict) or event.get("tool_name") != "terminal":
            continue
        kind = event.get("kind")
        call_id = str(event.get("tool_call_id") or "")
        if kind == "ActionEvent":
            action = event.get("action") or {}
            cmd_str = str(action.get("command") or "").strip() if isinstance(action, dict) else ""
            if not cmd_str:
                continue
            step_idx += 1
            entry = {
                "iteration": step_idx,
                "command": _split_shell_cmd(cmd_str),
                "exit_code": None,
                "state_changing": _guess_state_changing(cmd_str),
            }
            shells.append(entry)
            if call_id:
                by_call_id[call_id] = entry
        elif kind == "ObservationEvent":
            obs = event.get("observation") or {}
            if not isinstance(obs, dict):
                continue
            meta = obs.get("metadata") if isinstance(obs.get("metadata"), dict) else {}
            raw_code = obs.get("exit_code", meta.get("exit_code"))
            exit_code = (
                int(raw_code) if raw_code is not None else (1 if obs.get("is_error") else 0)
            )
            target = by_call_id.get(call_id) or (shells[-1] if shells else None)
            if target is not None and target["exit_code"] is None:
                target["exit_code"] = exit_code
    return shells


def _extract_usage_dict(obj: Any) -> dict[str, int]:
    empty = {
        "input_tokens": 0,
        "cached_tokens": 0,
        "output_tokens": 0,
        "reasoning_tokens": 0,
        "total_tokens": 0,
    }
    if not isinstance(obj, dict):
        return empty
    usage = obj.get("usage") or obj.get("token_usage")
    if not isinstance(usage, dict):
        return empty
    inp = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
    out = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
    in_details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
    cached = int(
        usage.get("cached_tokens")
        or usage.get("cache_read_tokens")
        or (in_details.get("cached_tokens") if isinstance(in_details, dict) else 0)
        or 0
    )
    details = usage.get("completion_tokens_details") or usage.get("output_tokens_details") or {}
    reasoning = int(
        usage.get("reasoning_tokens")
        or (details.get("reasoning_tokens") if isinstance(details, dict) else 0)
        or 0
    )
    total = int(usage.get("total_tokens") or (inp + out))
    return {
        "input_tokens": inp,
        "cached_tokens": cached,
        "output_tokens": out,
        "reasoning_tokens": reasoning,
        "total_tokens": total,
    }


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(part.get("text") or "") for part in content if isinstance(part, dict)
        )
    return str(content or "")


def _split_shell_cmd(command: str) -> list[str]:
    try:
        parts = shlex.split(command)
        return parts if parts else [command]
    except ValueError:
        return ["bash", "-c", command]


_READ_ONLY_PREFIXES = (
    "ls",
    "find",
    "cat",
    "sed -n",
    "head",
    "tail",
    "rg",
    "grep",
    "wc",
    "pwd",
    "ps",
    "stat",
)


def _guess_state_changing(command: str) -> bool:
    stripped = command.strip()
    if any(tok in stripped for tok in (">", "| tee", "sed -i", "rm ", "mv ", "cp ", "mkdir ")):
        return True
    return not any(
        stripped == prefix or stripped.startswith(prefix + " ") for prefix in _READ_ONLY_PREFIXES
    )


def _build_codex_cmd(
    _task: DeploymentTask,
    _workspace: Path,
    _output: Path,
    model: str,
    prompt: str,
    _task_path: Path | None = None,
) -> tuple[list[str], dict[str, str]]:
    cmd = [
        "codex",
        "exec",
        "--json",
        "--model",
        model,
        "--dangerously-bypass-approvals-and-sandbox",
        "--skip-git-repo-check",
        prompt,
    ]
    extra_env: dict[str, str] = {}
    api_key = os.environ.get("CODEX_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if api_key:
        extra_env["CODEX_API_KEY"] = api_key
    return cmd, extra_env


def _parse_codex_result(
    output: Path, returncode: int | None, timed_out: bool, stdout_text: str, stderr_text: str
) -> dict[str, Any]:
    raw_path = output / "raw-events.jsonl"
    raw_path.write_text(redact_secrets(stdout_text), encoding="utf-8")

    turns: list[dict[str, Any]] = []
    shells: list[dict[str, Any]] = []
    usage = {
        "requests": 0,
        "input_tokens": 0,
        "cached_tokens": 0,
        "output_tokens": 0,
        "reasoning_tokens": 0,
        "total_tokens": 0,
    }
    turn_idx = 0
    failed = False
    last_reason = ""

    for line in stdout_text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("{"):
            continue
        try:
            event = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue

        ev_type = str(event.get("type") or "")
        if ev_type == "turn.started":
            turn_idx += 1
        elif ev_type == "item.completed":
            item = event.get("item")
            if not isinstance(item, dict):
                continue
            item_type = str(item.get("type") or "")
            if item_type == "command_execution":
                cmd_str = str(item.get("command") or "").strip()
                if cmd_str:
                    raw_code = item.get("exit_code")
                    shells.append(
                        {
                            "iteration": max(1, turn_idx),
                            "command": _split_shell_cmd(cmd_str),
                            "exit_code": int(raw_code) if raw_code is not None else None,
                            "state_changing": _guess_state_changing(cmd_str),
                        }
                    )
            elif item_type in {"agent_message", "message"}:
                text = str(item.get("text") or _message_text(item.get("content"))).strip()
                if text:
                    last_reason = text
        elif ev_type == "turn.completed":
            raw_u = event.get("usage")
            if isinstance(raw_u, dict):
                inp = int(raw_u.get("input_tokens") or 0)
                cached = int(
                    raw_u.get("cached_input_tokens") or raw_u.get("cached_tokens") or 0
                )
                out = int(raw_u.get("output_tokens") or 0)
                reasoning = int(
                    raw_u.get("reasoning_output_tokens") or raw_u.get("reasoning_tokens") or 0
                )
                step_u = {
                    "input_tokens": inp,
                    "cached_tokens": cached,
                    "output_tokens": out,
                    "reasoning_tokens": reasoning,
                    "total_tokens": inp + out,
                }
                for key, val in step_u.items():
                    usage[key] += val
                usage["requests"] += 1
                turns.append({"iteration": max(1, turn_idx), "command": [], "usage": step_u})
        elif ev_type in {"turn.failed", "error"}:
            failed = True
            err_obj = event.get("error")
            msg = err_obj.get("message") if isinstance(err_obj, dict) else event.get("message")
            if msg:
                last_reason = str(msg)

    if timed_out:
        status = "FAILED"
        reason = "codex timed out before finishing"
    elif returncode == 0 and not failed:
        status = "SUCCESS"
        reason = last_reason or "codex completed"
    else:
        status = "FAILED"
        tail = (stderr_text.strip().splitlines() or [f"exit code {returncode}"])[-1]
        reason = last_reason or f"codex failed: {tail}"

    return {
        "status": status,
        "reason": reason[:1000],
        "cycles": max(turn_idx, len(turns), len(shells)),
        "usage": usage,
        "cost_usd": None,
        "turns": turns,
        "shells": shells,
    }


def _build_claude_code_cmd(
    _task: DeploymentTask,
    _workspace: Path,
    _output: Path,
    model: str,
    prompt: str,
    _task_path: Path | None = None,
) -> tuple[list[str], dict[str, str]]:
    cmd = [
        "claude",
        "-p",
        prompt,
        "--model",
        model,
        "--output-format",
        "stream-json",
        "--verbose",
        "--dangerously-skip-permissions",
    ]
    extra_env: dict[str, str] = {}
    openrouter_key = os.environ.get("OPENROUTER_API_KEY")
    direct_anthropic = os.environ.get("ANTHROPIC_API_KEY")
    if openrouter_key and (not direct_anthropic or "/" in model):
        extra_env["ANTHROPIC_BASE_URL"] = os.environ.get(
            "ANTHROPIC_BASE_URL", "https://openrouter.ai/api"
        )
        extra_env["ANTHROPIC_AUTH_TOKEN"] = openrouter_key
        extra_env["ANTHROPIC_API_KEY"] = ""
        extra_env["ANTHROPIC_MODEL"] = model
        extra_env["ANTHROPIC_DEFAULT_SONNET_MODEL"] = model
    return cmd, extra_env


def _anthropic_usage_dict(raw_u: Any) -> dict[str, int]:
    """Normalize Anthropic usage so input_tokens includes cache read/write (matching OpenAI)."""
    if not isinstance(raw_u, dict):
        return {
            "input_tokens": 0,
            "cached_tokens": 0,
            "output_tokens": 0,
            "reasoning_tokens": 0,
            "total_tokens": 0,
        }
    base_in = int(raw_u.get("input_tokens") or 0)
    cache_read = int(raw_u.get("cache_read_input_tokens") or 0)
    cache_write = int(raw_u.get("cache_creation_input_tokens") or 0)
    gross_in = base_in + cache_read + cache_write
    out = int(raw_u.get("output_tokens") or 0)
    out_details = raw_u.get("output_tokens_details")
    reasoning = int(
        (out_details.get("thinking_tokens") if isinstance(out_details, dict) else 0) or 0
    )
    return {
        "input_tokens": gross_in,
        "cached_tokens": cache_read,
        "output_tokens": out,
        "reasoning_tokens": reasoning,
        "total_tokens": gross_in + out,
    }


def _parse_claude_code_result(
    output: Path, returncode: int | None, timed_out: bool, stdout_text: str, stderr_text: str
) -> dict[str, Any]:
    raw_path = output / "raw-events.jsonl"
    raw_path.write_text(redact_secrets(stdout_text), encoding="utf-8")

    turns: list[dict[str, Any]] = []
    shells: list[dict[str, Any]] = []
    by_tool_id: dict[str, dict[str, Any]] = {}
    by_msg_id: dict[str, dict[str, Any]] = {}
    result_usage: dict[str, int] | None = None
    cost_usd: float | None = None
    num_turns = 0
    turn_idx = 0
    result_event: dict[str, Any] | None = None
    last_reason = ""

    for line in stdout_text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("{"):
            continue
        try:
            event = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue

        ev_type = str(event.get("type") or "")
        if ev_type == "assistant":
            msg = event.get("message") if isinstance(event.get("message"), dict) else {}
            msg_id = str(msg.get("id") or "")
            step_u = _anthropic_usage_dict(msg.get("usage"))
            # Stream-JSON emits multiple assistant events per message id (one per content block),
            # repeating the same prompt usage; deduplicate by message id to prevent double-counting.
            if msg_id and msg_id in by_msg_id:
                existing = by_msg_id[msg_id]
                if step_u["total_tokens"] >= existing["usage"].get("total_tokens", 0):
                    existing["usage"] = step_u
                active_iter = int(existing["iteration"])
            else:
                turn_idx += 1
                active_iter = turn_idx
                turn_rec = {"iteration": active_iter, "command": [], "usage": step_u}
                turns.append(turn_rec)
                if msg_id:
                    by_msg_id[msg_id] = turn_rec
            for block in msg.get("content") or []:
                if not isinstance(block, dict):
                    continue
                btype = block.get("type")
                if btype == "tool_use" and str(block.get("name") or "") in {
                    "Bash",
                    "bash",
                    "execute_bash",
                }:
                    inp = block.get("input") if isinstance(block.get("input"), dict) else {}
                    cmd_str = str(inp.get("command") or "").strip()
                    if cmd_str:
                        entry = {
                            "iteration": active_iter,
                            "command": _split_shell_cmd(cmd_str),
                            "exit_code": None,
                            "state_changing": _guess_state_changing(cmd_str),
                        }
                        shells.append(entry)
                        tool_id = str(block.get("id") or "")
                        if tool_id:
                            by_tool_id[tool_id] = entry
                elif btype == "text" and block.get("text"):
                    last_reason = str(block["text"]).strip()
        elif ev_type == "user":
            msg = event.get("message") if isinstance(event.get("message"), dict) else {}
            for block in msg.get("content") or []:
                if not isinstance(block, dict) or block.get("type") != "tool_result":
                    continue
                target = by_tool_id.get(str(block.get("tool_use_id") or ""))
                if target is not None and target["exit_code"] is None:
                    target["exit_code"] = 1 if block.get("is_error") else 0
        elif ev_type == "result":
            result_event = event
            num_turns = int(event.get("num_turns") or 0)
            raw_cost = event.get("total_cost_usd")
            if isinstance(raw_cost, int | float) and raw_cost > 0:
                cost_usd = round(float(raw_cost), 6)
            res_u = _anthropic_usage_dict(event.get("usage"))
            if res_u["total_tokens"] > 0:
                result_usage = {
                    "requests": max(len(turns), num_turns, 1),
                    **res_u,
                }
            if event.get("result"):
                last_reason = str(event["result"]).strip()

    step_usage_sum = {
        "requests": sum(1 for t in turns if t["usage"].get("total_tokens", 0) > 0),
        "input_tokens": sum(t["usage"].get("input_tokens", 0) for t in turns),
        "cached_tokens": sum(t["usage"].get("cached_tokens", 0) for t in turns),
        "output_tokens": sum(t["usage"].get("output_tokens", 0) for t in turns),
        "reasoning_tokens": sum(t["usage"].get("reasoning_tokens", 0) for t in turns),
        "total_tokens": sum(t["usage"].get("total_tokens", 0) for t in turns),
    }
    usage = result_usage if result_usage is not None else step_usage_sum
    if result_usage is not None:
        # Keep turn count intact while storing authoritative aggregate usage once so
        # RunHistory.usage() matches final-report.json without partial-block inflation.
        for t in turns:
            t["usage"] = {}
        agg_u = {k: v for k, v in result_usage.items() if k != "requests"}
        if turns:
            turns[-1]["usage"] = agg_u
        else:
            turns.append({"iteration": max(1, num_turns), "command": [], "usage": agg_u})

    if timed_out:
        status = "FAILED"
        reason = "claude-code timed out before finishing"
    elif result_event is not None:
        is_err = bool(result_event.get("is_error"))
        subtype = str(result_event.get("subtype") or "")
        if not is_err and not subtype.startswith("error"):
            status = "SUCCESS"
            reason = last_reason or "claude-code completed"
        else:
            status = "FAILED"
            reason = last_reason or f"claude-code failed ({subtype or 'error'})"
    elif returncode == 0:
        status = "SUCCESS"
        reason = last_reason or "claude-code completed"
    else:
        status = "FAILED"
        tail = (stderr_text.strip().splitlines() or [f"exit code {returncode}"])[-1]
        reason = last_reason or f"claude-code failed: {tail}"

    return {
        "status": status,
        "reason": reason[:1000],
        "cycles": max(num_turns, turn_idx, len(shells)),
        "usage": usage,
        "cost_usd": cost_usd,
        "turns": turns,
        "shells": shells,
    }


_STATIC_DOCS_PATH = Path(__file__).with_name("static_docs.yaml")


@lru_cache(maxsize=1)
def _load_static_docs() -> dict[str, dict[str, str]]:
    data = load_yaml(_STATIC_DOCS_PATH)
    if not isinstance(data, dict):
        raise ValueError(f"invalid static docs catalog: {_STATIC_DOCS_PATH}")
    return data


def _build_static_docs_cmd(
    _task: DeploymentTask,
    workspace: Path,
    output: Path,
    _model: str,
    _prompt: str,
    task_path: Path | None = None,
) -> tuple[list[str], dict[str, str]]:
    task_id = task_path.parent.name if task_path is not None else ""
    entry = _load_static_docs().get(task_id)
    if not entry or not str(entry.get("script", "")).strip():
        raise ValueError(f"no static-docs baseline entry for task '{task_id}'")
    target_dir = workspace / str(entry.get("cwd") or ".")
    source = str(entry.get("source") or "upstream README")
    script_body = str(entry["script"]).strip()
    script_path = output / "static-docs.sh"
    script_path.write_text(
        f"#!/bin/sh\nset -eu\n# Source: {source}\ncd {shlex.quote(str(target_dir))}\n"
        f"{script_body}\n",
        encoding="utf-8",
    )
    script_path.chmod(0o755)
    return ["sh", str(script_path)], {}


def _parse_static_docs_result(
    output: Path, returncode: int | None, timed_out: bool, stdout_text: str, stderr_text: str
) -> dict[str, Any]:
    script_path = output / "static-docs.sh"
    if timed_out:
        status, reason = "BUDGET_EXHAUSTED", "static-docs script timed out"
    elif returncode == 0:
        status, reason = "SUCCESS", "static-docs script exited 0"
    else:
        tail = (stderr_text.strip().splitlines() or [f"exit code {returncode}"])[-1]
        status, reason = "FAILED", f"static-docs script failed: {tail}"
    return {
        "status": status,
        "reason": reason[:1000],
        "cycles": 1,
        "usage": {},
        "cost_usd": 0.0,
        "turns": [],
        "shells": [
            {
                "iteration": 1,
                "command": ["sh", str(script_path)],
                "exit_code": returncode,
                "stdout": stdout_text[-4000:],
                "stderr": stderr_text[-4000:],
                "state_changing": True,
            }
        ],
    }


_ADAPTERS: dict[str, ExternalAdapter] = {
    "mini-swe-agent": ExternalAdapter(
        name="mini-swe-agent",
        binary="mini",
        install_hint="uv tool install mini-swe-agent",
        build_command=_build_mini_swe_agent_cmd,
        parse_result=_parse_mini_swe_agent_result,
    ),
    "openhands": ExternalAdapter(
        name="openhands",
        binary="openhands",
        install_hint="uv tool install --with authlib openhands --python 3.12",
        build_command=_build_openhands_cmd,
        parse_result=_parse_openhands_result,
    ),
    "codex": ExternalAdapter(
        name="codex",
        binary="codex",
        install_hint="npm install -g @openai/codex",
        build_command=_build_codex_cmd,
        parse_result=_parse_codex_result,
    ),
    "claude-code": ExternalAdapter(
        name="claude-code",
        binary="claude",
        install_hint="npm install -g @anthropic-ai/claude-code",
        build_command=_build_claude_code_cmd,
        parse_result=_parse_claude_code_result,
    ),
    "static-docs": ExternalAdapter(
        name="static-docs",
        binary="sh",
        install_hint="POSIX sh is required",
        build_command=_build_static_docs_cmd,
        parse_result=_parse_static_docs_result,
    ),
}
