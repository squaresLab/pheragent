"""Resolve deployment inputs and terminal responses."""

from __future__ import annotations

import os
import sys
from getpass import getpass
from pathlib import Path

from .task import Decision, DeploymentTask, InputRequest, TaskInput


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


def missing_input_names(state: dict, names: list[str]) -> list[str]:
    return sorted(name for name in names if not state["inputs"].get(name, {}).get("available"))


def missing_inputs(state: dict, requests: list[InputRequest]) -> list[InputRequest]:
    missing = set(missing_input_names(state, [request.name for request in requests]))
    return [request for request in requests if request.name in missing]


def prompt_for_inputs(
    task: DeploymentTask,
    state: dict,
    decision: Decision,
) -> list[str]:
    if not sys.stdin.isatty():
        return []
    provided = []
    print(decision.reason, flush=True)
    for request in missing_inputs(state, decision.required_inputs):
        name = request.name
        configured = task.inputs.get(name)
        sensitive = request.sensitive or bool(configured and configured.sensitive)
        try:
            prompt = f"{request.prompt} [{name}]"
            value = getpass(f"{prompt} (hidden): ") if sensitive else input(f"{prompt}: ").strip()
        except (EOFError, KeyboardInterrupt):
            value = ""
        if not value:
            continue
        if sensitive:
            variable = configured.from_env if configured and configured.from_env else name
            os.environ[variable] = value
            task.inputs[name] = TaskInput(from_env=variable, sensitive=True)
            state["inputs"][name] = {
                "available": True,
                "sensitive": True,
                "source": f"env:{variable}",
            }
        else:
            task.inputs[name] = TaskInput(value=value)
            state["inputs"][name] = {
                "available": True,
                "sensitive": False,
                "source": "interactive",
                "value": value,
            }
        provided.append(name)
    return provided
