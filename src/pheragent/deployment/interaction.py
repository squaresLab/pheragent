"""Resolve deployment inputs and sequential typed terminal prompts."""

from __future__ import annotations

import os
import sys
from collections.abc import Callable, Mapping
from getpass import getpass
from pathlib import Path

from ..env import parse_env_file
from .task import Decision, DeploymentTask, InputRequest, TaskInput

InputProvider = Callable[[DeploymentTask, dict, Decision], list[str]]


def input_state(task: DeploymentTask, base: Path) -> dict[str, dict]:
    result = {}
    for name, item in task.inputs.items():
        if item.value is not None:
            available, source = True, "task"
        elif item.from_env is not None:
            available, source = bool(os.getenv(item.from_env)), f"env:{item.from_env}"
        else:
            path = item.from_file or Path()
            path = path if path.is_absolute() else base / path
            available, source = path.is_file(), f"file:{path}"
        result[name] = {
            "available": available,
            "sensitive": item.sensitive,
            "source": source,
        }
        if item.value is not None and not item.sensitive:
            result[name]["value"] = item.value
    return result


def resolved_input_env(
    task: DeploymentTask, base: Path | None = None
) -> tuple[dict[str, str], tuple[Path, ...]]:
    """Return declared task input env vars and read-only file paths for shell/sandbox execution."""
    env_vars: dict[str, str] = {}
    ro_files: list[Path] = []
    for name, item in task.inputs.items():
        if item.value is not None:
            env_vars[name] = item.value
        elif item.from_env is not None:
            value = os.getenv(item.from_env)
            if value is not None:
                env_vars[item.from_env] = value
                env_vars[name] = value
        elif item.from_file is not None:
            path = item.from_file
            if not path.is_absolute() and base is not None:
                path = base / path
            resolved = path.resolve()
            if resolved.is_file():
                env_vars[f"{name}_FILE"] = str(resolved)
                ro_files.append(resolved)
    return env_vars, tuple(dict.fromkeys(ro_files))


def task_environment(
    task: DeploymentTask,
    *,
    base: Path | None = None,
    config_env: Path | None = None,
    extra_env: Mapping[str, str] | None = None,
    base_env: Mapping[str, str] | None = None,
) -> tuple[dict[str, str], tuple[Path, ...], tuple[str, ...]]:
    """Build the canonical shell environment shared by agent commands, runbooks, and checks.

    Precedence (lowest to highest):
      1. base_env (defaults to os.environ)
      2. task.environment.kubeconfig (KUBECONFIG) and context (KUBE_CONTEXT)
      3. resolved_input_env(task, base) (declared task.inputs)
      4. config_env file overrides (e.g. staging.env)
      5. extra_env caller overrides
    """
    env = dict(os.environ if base_env is None else base_env)
    if task.environment.kubeconfig:
        env["KUBECONFIG"] = str(task.environment.kubeconfig.resolve())
    if task.environment.type == "kubernetes" and task.environment.context:
        env.setdefault("KUBE_CONTEXT", task.environment.context)
    input_env, ro_files = resolved_input_env(task, base)
    env.update(input_env)
    if config_env is not None:
        env.update(parse_env_file(config_env))
    if extra_env:
        env.update(extra_env)
    return env, ro_files, tuple(input_env)


def input_feedback_values(task: DeploymentTask, names: list[str]) -> dict[str, str]:
    """Return safe agent-facing values/references for newly provided inputs (never raw secrets)."""
    values: dict[str, str] = {}
    for name in names:
        item = task.inputs.get(name)
        if item is None:
            continue
        if item.from_file is not None:
            values[name] = f"${name}_FILE"
        elif item.sensitive or item.from_env is not None:
            var = item.from_env or name
            values[name] = f"${var} (set in environment)"
        elif item.value is not None:
            values[name] = item.value
    return values


def missing_input_names(state: dict, names: list[str]) -> list[str]:
    return sorted(name for name in names if not state["inputs"].get(name, {}).get("available"))


def missing_inputs(state: dict, requests: list[InputRequest]) -> list[InputRequest]:
    missing = set(missing_input_names(state, [request.name for request in requests]))
    return [request for request in requests if request.name in missing]


def _record_value(
    task: DeploymentTask,
    state: dict,
    request: InputRequest,
    raw_value: str,
    *,
    source: str,
) -> bool:
    name = request.name
    configured = task.inputs.get(name)
    sensitive = (
        request.sensitive
        or request.kind == "secret"
        or bool(configured and configured.sensitive)
    )
    if request.kind == "file":
        candidate = Path(raw_value).expanduser()
        if not candidate.is_file():
            return False
        resolved = candidate.resolve()
        task.inputs[name] = TaskInput(from_file=resolved, sensitive=sensitive)
        state["inputs"][name] = {
            "available": True,
            "sensitive": sensitive,
            "source": f"file:{resolved}",
        }
        return True
    if sensitive:
        variable = configured.from_env if configured and configured.from_env else name
        os.environ[variable] = raw_value
        task.inputs[name] = TaskInput(from_env=variable, sensitive=True)
        state["inputs"][name] = {
            "available": True,
            "sensitive": True,
            "source": f"env:{variable}",
        }
        return True
    task.inputs[name] = TaskInput(value=raw_value)
    state["inputs"][name] = {
        "available": True,
        "sensitive": False,
        "source": source,
        "value": raw_value,
    }
    return True


def _prompt_single(request: InputRequest, *, sensitive: bool) -> str | None:
    name = request.name
    default = request.default
    suffix = f" [default: {default}]" if default is not None and default != "" else (
        " [default: none]" if default == "" else ""
    )
    if sensitive or request.kind == "secret":
        value = getpass(f"{request.prompt} [{name}] (hidden): ")
        return value if value else None

    if request.kind == "choice":
        print(f"{request.prompt} [{name}]{suffix}:", flush=True)
        for idx, option in enumerate(request.choices, start=1):
            marker = " (default)" if option == default else ""
            print(f"  {idx}) {option}{marker}", flush=True)
        raw = input("Choose option number or value: ").strip()
        if not raw:
            return default
        if raw.isdigit():
            pos = int(raw) - 1
            if 0 <= pos < len(request.choices):
                return request.choices[pos]
        return raw if raw in request.choices else None

    if request.kind == "confirm":
        hint = "Y/n" if default == "true" else ("y/N" if default == "false" else "y/n")
        raw = input(f"{request.prompt} [{name}] ({hint}): ").strip().lower()
        if not raw:
            return default
        if raw in {"y", "yes", "true", "1"}:
            return "true"
        if raw in {"n", "no", "false", "0"}:
            return "false"
        return None

    raw = input(f"{request.prompt} [{name}]{suffix}: ").strip()
    if raw == "":
        return default
    return raw


def resolve_defaults(task: DeploymentTask, state: dict, decision: Decision) -> list[str]:
    """Auto-apply declared non-sensitive defaults without blocking on stdin (autonomous mode)."""
    provided: list[str] = []
    for request in missing_inputs(state, decision.required_inputs):
        if request.default is None or request.sensitive or request.kind == "secret":
            continue
        if _record_value(task, state, request, request.default, source="default"):
            provided.append(request.name)
    return provided


def prompt_for_inputs(
    task: DeploymentTask,
    state: dict,
    decision: Decision,
    *,
    interactive: bool = True,
) -> list[str]:
    if not interactive or not sys.stdin.isatty():
        return resolve_defaults(task, state, decision)
    provided: list[str] = []
    print(decision.reason, flush=True)
    for request in missing_inputs(state, decision.required_inputs):
        configured = task.inputs.get(request.name)
        sensitive = (
            request.sensitive
            or request.kind == "secret"
            or bool(configured and configured.sensitive)
        )
        try:
            value = _prompt_single(request, sensitive=sensitive)
        except (EOFError, KeyboardInterrupt):
            value = None
        if value is None:
            continue
        if _record_value(task, state, request, value, source="interactive"):
            provided.append(request.name)
    return provided
