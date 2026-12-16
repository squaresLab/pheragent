"""Deterministic extraction of append-only training episodes and repair spans."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from ..deployment.history import RunHistory
from ..deployment.redaction import redact_secrets
from .metrics import is_verified_success

_FORBIDDEN_SPLITS = {"val", "test"}
_EXCERPT_LIMIT = 600
_DIFF_LIMIT = 8_000


class ActionStep(BaseModel):
    iteration: int | None = None
    sequence: int
    command: list[str]
    working_directory: str = "."
    exit_code: int | None = None
    state_changing: bool = False
    timed_out: bool = False
    output_excerpt: str = ""


class Episode(BaseModel):
    episode_id: str
    split: Literal["train"]
    task_name: str
    environment: str
    outcome: Literal["verified_success", "agent_failure", "infra_failure"]
    check_pass: bool | None = None
    runbook_replay_pass: bool | None = None
    cycles: int = 0
    total_tokens: int = 0
    tools_used: list[str] = []
    action_trace: list[ActionStep] = []
    workspace_diff: str = ""
    raw_run_dir: str


def extract_episode(run_dir: Path) -> Episode:
    """Convert one completed training run directory into a compact Episode record.

    Enforces a strict train-only contract so val and test trajectories can never
    enter the experiential learning pool.
    """
    run_dir = run_dir.resolve()
    metrics = _load_json(run_dir / "eval-metrics.json")
    split = metrics.get("split")
    if split != "train" or (_FORBIDDEN_SPLITS & set(run_dir.parts)):
        raise ValueError(
            f"refusing to extract non-train trajectory ({split!r}): {run_dir}"
        )

    events = RunHistory(run_dir).events()
    task_data = _load_json(run_dir / "task.json")
    action_trace = _build_action_trace(events)
    outcome = _classify_outcome(metrics, events, action_trace)
    tools = sorted({Path(step.command[0]).name for step in action_trace if step.command})
    task_name = str(metrics.get("task_name") or _infer_task_name(run_dir.name))
    environment = str((task_data.get("environment") or {}).get("type") or "shell")
    diff_path = run_dir / "workspace.diff"
    workspace_diff = _read_bounded_diff(diff_path)

    return Episode(
        episode_id=f"{run_dir.parent.name}/{run_dir.name}",
        split="train",
        task_name=task_name,
        environment=environment,
        outcome=outcome,
        check_pass=metrics.get("check_pass"),
        runbook_replay_pass=metrics.get("runbook_replay_pass"),
        cycles=int(metrics.get("cycles") or 0),
        total_tokens=int(metrics.get("total_tokens") or 0),
        tools_used=tools,
        action_trace=action_trace,
        workspace_diff=workspace_diff,
        raw_run_dir=str(run_dir),
    )


def sync_episodes(trajectories_dir: Path, output_path: Path) -> int:
    """Append any newly completed training runs under trajectories_dir to episodes.jsonl."""
    trajectories_dir = trajectories_dir.resolve()
    if _FORBIDDEN_SPLITS & set(trajectories_dir.parts):
        raise ValueError(f"refusing to sync from non-train directory: {trajectories_dir}")

    seen_ids = _load_seen_ids(output_path)
    run_dirs = sorted(
        path.parent
        for path in trajectories_dir.rglob("eval-metrics.json")
        if (path.parent / "events.jsonl").is_file()
    )
    new_episodes: list[Episode] = []
    for run_dir in run_dirs:
        episode_id = f"{run_dir.parent.name}/{run_dir.name}"
        if episode_id in seen_ids:
            continue
        episode = extract_episode(run_dir)
        new_episodes.append(episode)
        seen_ids.add(episode.episode_id)

    if new_episodes:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("a", encoding="utf-8") as handle:
            for episode in new_episodes:
                handle.write(episode.model_dump_json() + "\n")
    return len(new_episodes)


def extract_repair_spans(
    action_trace: Sequence[ActionStep], *, window: int = 6
) -> list[list[ActionStep]]:
    """Slice fixed post-failure windows from action_trace, merging overlapping spans.

    Uses a fixed step window rather than stopping at exit_code == 0 so read-only
    diagnosis commands (ls, cat, docker logs) do not cut off the actual fix.
    """
    if window < 0:
        raise ValueError("window must be non-negative")
    ranges: list[tuple[int, int]] = []
    total = len(action_trace)
    for idx, step in enumerate(action_trace):
        if step.exit_code is None or step.exit_code == 0:
            continue
        end = min(total, idx + window + 1)
        if ranges and idx <= ranges[-1][1]:
            ranges[-1] = (ranges[-1][0], max(ranges[-1][1], end))
        else:
            ranges.append((idx, end))
    return [list(action_trace[start:end]) for start, end in ranges]


def _build_action_trace(events: Sequence[dict]) -> list[ActionStep]:
    steps: list[ActionStep] = []
    for event in events:
        if event.get("event") != "shell_result":
            continue
        result = event.get("result") or {}
        execution = result.get("execution") or {}
        command = list(event.get("command") or result.get("command") or [])
        if not command:
            continue
        raw_output = execution.get("stderr") or execution.get("stdout") or ""
        if execution.get("stderr") and execution.get("stdout"):
            raw_output = f"{execution['stdout']}\n{execution['stderr']}"
        steps.append(
            ActionStep(
                iteration=event.get("iteration"),
                sequence=int(event["sequence"]),
                command=command,
                working_directory=str(event.get("working_directory") or "."),
                exit_code=_exit_code(event, execution),
                state_changing=bool(
                    event.get("state_changing", result.get("state_changing", False))
                ),
                timed_out=bool(execution.get("timed_out", False)),
                output_excerpt=_excerpt(raw_output),
            )
        )
    return steps


def _classify_outcome(
    metrics: dict, events: Sequence[dict], action_trace: Sequence[ActionStep]
) -> Literal["verified_success", "agent_failure", "infra_failure"]:
    if is_verified_success(metrics.get("status"), metrics.get("check_pass")):
        return "verified_success"
    event_types = {event.get("event") for event in events}
    if event_types & {"model_error", "source_acquisition_failed"}:
        return "infra_failure"
    if action_trace:
        last = action_trace[-1]
        if (metrics.get("status") == "BUDGET_EXHAUSTED" and last.timed_out) or (
            last.exit_code == 137 or "no space left on device" in last.output_excerpt.lower()
        ):
            return "infra_failure"
    return "agent_failure"


def _exit_code(event: dict, execution: dict) -> int | None:
    raw = event.get("exit_code")
    if raw is None:
        raw = execution.get("exit_code")
    return int(raw) if raw is not None else None


def _excerpt(text: str) -> str:
    clean = redact_secrets(text).strip()
    if len(clean) <= _EXCERPT_LIMIT:
        return clean
    half = _EXCERPT_LIMIT // 2
    return f"{clean[:half]}\n...\n{clean[-half:]}"


def _infer_task_name(run_name: str) -> str:
    parts = run_name.split("__")
    return parts[1] if len(parts) == 3 else run_name


def _load_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _read_bounded_diff(path: Path, *, limit: int = _DIFF_LIMIT) -> str:
    if not path.is_file():
        return ""
    with path.open(encoding="utf-8", errors="replace") as handle:
        raw = handle.read(limit + 1)
    clean = redact_secrets(raw)
    if len(clean) <= limit:
        return clean
    return clean[:limit] + f"\n[workspace diff truncated at {limit:,} chars]\n"


def _load_seen_ids(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    seen: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                seen.add(json.loads(line)["episode_id"])
    return seen
