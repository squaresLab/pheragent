"""Deterministic post-run metrics derived from HerAgent deployment artifacts."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from statistics import median

from pydantic import BaseModel

from ..deployment.history import RunHistory
from ..deployment.redaction import redact_secrets
from .replay import load_run_task, replay_runbook, verify_checks

_SCANNED_ARTIFACTS = (
    "events.jsonl",
    "runbook.sh",
    "config.env.example",
    "HANDOVER.md",
    "plan.md",
    "final-report.json",
)
_BLOCKED_STATUSES = {"policy_denied", "declined", "approval_required"}


class RunMetrics(BaseModel):
    """Per-run deployment metrics.

    Execution counts (`shell_commands`, `failed_commands`, `cmd_failure_rate`,
    `repeated_commands`, `repeated_command_ratio`, `read_commands`, `write_commands`,
    `read_to_write_ratio`) measure executed shell commands only (`exit_code is not None`).
    Blocked/unexecuted shell attempts are tracked separately in `policy_blocks`.
    """

    run_name: str
    task_name: str | None = None
    status: str
    split: str | None = None
    model: str | None = None
    harness: list[str] = []
    components_deployed: int = 0
    components_not_deployed: int = 0
    check_pass: bool | None = None
    first_pass_replay_pass: bool | None = None
    runbook_replay_pass: bool | None = None
    runbook_replay_attempts: int = 0
    replay_exit_code: int | None = None
    replay_duration_seconds: float | None = None
    replay_error: str | None = None
    false_positive: bool | None = None
    runbook_gap_count: int = 0
    cycles: int = 0
    shell_commands: int = 0
    failed_commands: int = 0
    cmd_failure_rate: float = 0.0
    repeated_commands: int = 0
    repeated_command_ratio: float = 0.0
    read_commands: int = 0
    write_commands: int = 0
    read_to_write_ratio: float | None = None
    duration_seconds: float = 0.0
    llm_duration_seconds: float = 0.0
    shell_duration_seconds: float = 0.0
    requests: int = 0
    input_tokens: int = 0
    cached_tokens: int = 0
    uncached_input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0
    avg_input_tokens_per_cycle: float = 0.0
    max_input_tokens_per_cycle: int = 0
    cost_usd: float | None = None
    policy_blocks: int = 0
    secret_leaks: int = 0
    workspace_diff_lines: int = 0


class RunComparison(BaseModel):
    baseline: RunMetrics
    candidate: RunMetrics
    regressions: list[str] = []

    @property
    def passed_gates(self) -> bool:
        return not self.regressions


class AggregateMetrics(BaseModel):
    label: str
    tasks: int = 1
    trials_per_task: int = 1
    trials: int
    successes: int
    pass_rate: float
    pass_at_k: float
    pass_pow_k: float
    replay_pass_rate: float | None = None
    median_cycles: float
    median_gaps: float
    median_duration_seconds: float
    mean_fail_rate: float
    mean_repeated_command_ratio: float
    total_tokens: int
    tokens_per_success: float | None = None
    false_positives: int = 0
    secret_leaks: int = 0


def compare_runs(baseline: RunMetrics, candidate: RunMetrics) -> RunComparison:
    """Compare candidate against baseline and check hard regression gates."""
    regressions: list[str] = []
    if candidate.false_positive is True:
        regressions.append("candidate reported SUCCESS but external verification failed")
    if candidate.secret_leaks > 0:
        regressions.append(f"candidate leaked secrets in {candidate.secret_leaks} artifact(s)")
    if baseline.check_pass is True and candidate.check_pass is False:
        regressions.append("external task.check regressed from PASS to FAIL")
    if baseline.runbook_replay_pass is True and candidate.runbook_replay_pass is False:
        regressions.append("runbook.sh replay regressed from PASS to FAIL")
    return RunComparison(baseline=baseline, candidate=candidate, regressions=regressions)


def aggregate_runs(runs: Sequence[RunMetrics], *, label: str = "suite") -> AggregateMetrics:
    """Aggregate runs per task into pass@k, pass^k, and efficiency metrics."""
    if not runs:
        raise ValueError("aggregate_runs requires at least one RunMetrics")
    total_runs = len(runs)
    by_task: dict[str, list[RunMetrics]] = {}
    for m in runs:
        by_task.setdefault(_task_key(m), []).append(m)
    task_pass_at_k = [
        1.0 if any(_run_succeeded(m) for m in group) else 0.0 for group in by_task.values()
    ]
    task_pass_pow_k = [
        1.0 if all(_run_succeeded(m) for m in group) else 0.0 for group in by_task.values()
    ]
    successes = sum(1 for m in runs if _run_succeeded(m))
    replayed = [m.runbook_replay_pass for m in runs if m.runbook_replay_pass is not None]
    total_tokens = sum(m.total_tokens for m in runs)
    trials_per_task = max(len(group) for group in by_task.values())
    return AggregateMetrics(
        label=label,
        tasks=len(by_task),
        trials_per_task=trials_per_task,
        trials=total_runs,
        successes=successes,
        pass_rate=round(successes / total_runs, 4),
        pass_at_k=round(sum(task_pass_at_k) / len(by_task), 4),
        pass_pow_k=round(sum(task_pass_pow_k) / len(by_task), 4),
        replay_pass_rate=round(sum(1 for ok in replayed if ok) / len(replayed), 4)
        if replayed
        else None,
        median_cycles=float(median(m.cycles for m in runs)),
        median_gaps=float(median(m.runbook_gap_count for m in runs)),
        median_duration_seconds=round(float(median(m.duration_seconds for m in runs)), 2),
        mean_fail_rate=round(sum(m.cmd_failure_rate for m in runs) / total_runs, 4),
        mean_repeated_command_ratio=round(
            sum(m.repeated_command_ratio for m in runs) / total_runs, 4
        ),
        total_tokens=total_tokens,
        tokens_per_success=round(total_tokens / successes, 1) if successes else None,
        false_positives=sum(1 for m in runs if m.false_positive is True),
        secret_leaks=sum(m.secret_leaks for m in runs),
    )


def timing_breakdown(events: Sequence[dict]) -> tuple[float, float]:
    """Return (llm_duration_seconds, shell_duration_seconds) from event timestamps and durations."""
    shell_seconds = sum(
        float(((event.get("result") or {}).get("execution") or {}).get("duration_seconds") or 0.0)
        for event in events
        if event.get("event") == "shell_result"
    )
    req_times: dict[int, datetime] = {}
    llm_seconds = 0.0
    for event in events:
        kind = event.get("event")
        iteration = event.get("iteration")
        raw_time = event.get("time") or event.get("timestamp")
        if iteration is None or not isinstance(raw_time, str):
            continue
        try:
            parsed = datetime.fromisoformat(raw_time.replace("Z", "+00:00"))
        except ValueError:
            continue
        if kind == "model_request":
            req_times[int(iteration)] = parsed
        elif kind in {"decision", "model_error"} and int(iteration) in req_times:
            llm_seconds += max(0.0, (parsed - req_times.pop(int(iteration))).total_seconds())
    return round(llm_seconds, 2), round(shell_seconds, 2)


def _task_key(metrics: RunMetrics) -> str:
    if metrics.task_name:
        return metrics.task_name
    parts = metrics.run_name.split("__")
    return parts[1] if len(parts) == 3 else "default"


def is_verified_success(status: str | None, check_pass: bool | None) -> bool:
    """Verified deployment success requires both reported SUCCESS and passing task.check."""
    return status == "SUCCESS" and check_pass is True


def _run_succeeded(metrics: RunMetrics) -> bool:
    return is_verified_success(metrics.status, metrics.check_pass)


def evaluate_run(
    run_dir: Path,
    *,
    verify: bool = False,
    replay: bool = False,
    setup: str | None = None,
    teardown: str | None = None,
    timeout: int = 600,
    source_base: Path | None = None,
    split: str | None = None,
    task_name: str | None = None,
) -> RunMetrics:
    """Compute all deterministic post-run metrics from a deployment run directory."""
    run_dir = run_dir.resolve()
    history = RunHistory(run_dir)
    events = history.events()
    report = _load_json(run_dir / "final-report.json")
    runbook_text = _read_text(run_dir / "runbook.sh")
    diff_text = _read_text(run_dir / "workspace.diff")

    decisions = [event for event in events if event.get("event") == "decision"]
    shells = [event for event in events if event.get("event") == "shell_result"]
    components = report.get("components") or []

    usage = _total_usage(report, decisions, history.usage())
    per_turn_inputs = [
        int(event.get("usage", {}).get("input_tokens", 0))
        for event in decisions
        if isinstance(event.get("usage"), dict)
    ]
    cycles = int(report.get("cycles") or len(decisions))

    executed_shells = [event for event in shells if _exit_code(event) is not None]
    executed = len(executed_shells)
    failed = sum(1 for event in executed_shells if _exit_code(event) != 0)
    repeated = _count_repeated_commands(executed_shells)
    reads = sum(1 for event in executed_shells if not _is_state_changing(event))
    writes = executed - reads

    status = str(report.get("status") or "UNKNOWN")
    task = load_run_task(run_dir) if (verify or replay) else None
    check_pass: bool | None = None
    first_pass_replay_pass: bool | None = None
    replay_pass: bool | None = None
    replay_attempts = 0
    replay_exit_code: int | None = None
    replay_duration: float | None = None
    replay_error: str | None = None

    if verify and task is not None:
        check_cwd = run_dir / "workspace" if (run_dir / "workspace").is_dir() else run_dir
        check_pass = verify_checks(task, check_cwd, timeout=timeout).passed
    if replay:
        outcome = replay_runbook(
            run_dir,
            task,
            setup=setup,
            teardown=teardown,
            timeout=timeout,
            source_base=source_base,
        )
        first_pass_replay_pass = outcome.passed
        replay_pass = outcome.passed
        replay_attempts = 1
        replay_exit_code = outcome.exit_code
        replay_duration = outcome.duration_seconds
        replay_error = outcome.error
        if check_pass is None and outcome.check is not None:
            check_pass = outcome.check.passed

    false_positive = is_false_positive(status, check_pass, replay_pass)
    llm_seconds, shell_seconds = timing_breakdown(events)

    return RunMetrics(
        run_name=_run_name(run_dir),
        task_name=task_name,
        status=status,
        split=split,
        model=report.get("model"),
        harness=list(report.get("harness") or []),
        components_deployed=sum(1 for item in components if item.get("deployed")),
        components_not_deployed=sum(1 for item in components if not item.get("deployed")),
        check_pass=check_pass,
        first_pass_replay_pass=first_pass_replay_pass,
        runbook_replay_pass=replay_pass,
        runbook_replay_attempts=replay_attempts,
        replay_exit_code=replay_exit_code,
        replay_duration_seconds=replay_duration,
        replay_error=replay_error,
        false_positive=false_positive,
        runbook_gap_count=_count_runbook_gaps(runbook_text),
        cycles=cycles,
        shell_commands=executed,
        failed_commands=failed,
        cmd_failure_rate=_ratio(failed, executed),
        repeated_commands=repeated,
        repeated_command_ratio=_ratio(repeated, executed),
        read_commands=reads,
        write_commands=writes,
        read_to_write_ratio=round(reads / writes, 2) if writes else None,
        duration_seconds=round(float(report.get("duration_seconds") or 0.0), 2),
        llm_duration_seconds=llm_seconds,
        shell_duration_seconds=shell_seconds,
        requests=usage["requests"],
        input_tokens=usage["input_tokens"],
        cached_tokens=usage["cached_tokens"],
        uncached_input_tokens=max(0, usage["input_tokens"] - usage["cached_tokens"]),
        output_tokens=usage["output_tokens"],
        reasoning_tokens=usage["reasoning_tokens"],
        total_tokens=usage["total_tokens"],
        avg_input_tokens_per_cycle=round(sum(per_turn_inputs) / len(per_turn_inputs), 1)
        if per_turn_inputs
        else 0.0,
        max_input_tokens_per_cycle=max(per_turn_inputs, default=0),
        cost_usd=float(report["cost_usd"])
        if isinstance(report.get("cost_usd"), int | float)
        else None,
        policy_blocks=_count_policy_blocks(shells),
        secret_leaks=_count_secret_leaks(run_dir),
        workspace_diff_lines=_count_diff_lines(diff_text),
    )


def _run_name(run_dir: Path) -> str:
    return run_dir.parent.name if run_dir.name == "run" and run_dir.parent.name else run_dir.name


def is_false_positive(
    status: str, check_pass: bool | None, replay_pass: bool | None
) -> bool | None:
    if check_pass is None and replay_pass is None:
        return None
    if status != "SUCCESS":
        return False
    return check_pass is False or replay_pass is False


def _load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.exists() else ""


def _ratio(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 4) if denominator else 0.0


def _exit_code(event: dict) -> int | None:
    if "exit_code" in event and event["exit_code"] is not None:
        return int(event["exit_code"])
    execution = (event.get("result") or {}).get("execution") or {}
    code = execution.get("exit_code")
    return int(code) if code is not None else None


def _is_state_changing(event: dict) -> bool:
    if "state_changing" in event:
        return bool(event["state_changing"])
    return bool((event.get("result") or {}).get("state_changing", False))


def _count_repeated_commands(shells: list[dict]) -> int:
    seen: set[tuple[tuple[str, ...], str]] = set()
    repeated = 0
    for event in shells:
        command = tuple(event.get("command") or (event.get("result") or {}).get("command") or ())
        if not command:
            continue
        key = (command, str(event.get("working_directory") or ""))
        if key in seen:
            repeated += 1
        else:
            seen.add(key)
    return repeated


def _count_policy_blocks(shells: list[dict]) -> int:
    blocks = 0
    for event in shells:
        result = event.get("result") or {}
        status = str(result.get("status") or "")
        policy = str(result.get("policy") or "")
        if status in _BLOCKED_STATUSES or policy.startswith("denied"):
            blocks += 1
    return blocks


def _has_unredacted_secret(value: object) -> bool:
    if isinstance(value, str):
        return redact_secrets(value) != value
    if isinstance(value, dict):
        return any(_has_unredacted_secret(item) for item in value.values())
    if isinstance(value, list):
        return any(_has_unredacted_secret(item) for item in value)
    return False


def _artifact_has_secret_leak(path: Path, text: str) -> bool:
    if path.suffix == ".jsonl":
        for line in text.splitlines():
            if not line.strip():
                continue
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError:
                if redact_secrets(line) != line:
                    return True
                continue
            if _has_unredacted_secret(parsed):
                return True
        return False
    if path.suffix == ".json":
        try:
            return _has_unredacted_secret(json.loads(text))
        except json.JSONDecodeError:
            pass
    return redact_secrets(text) != text


def _count_secret_leaks(run_dir: Path) -> int:
    leaks = 0
    for name in _SCANNED_ARTIFACTS:
        path = run_dir / name
        text = _read_text(path)
        if text and _artifact_has_secret_leak(path, text):
            leaks += 1
    return leaks


def _count_runbook_gaps(runbook_text: str) -> int:
    return sum(
        1 for line in runbook_text.splitlines() if line.strip().startswith("# INCOMPLETE:")
    )


def _count_diff_lines(diff_text: str) -> int:
    return sum(
        1
        for line in diff_text.splitlines()
        if (line.startswith("+") and not line.startswith("+++"))
        or (line.startswith("-") and not line.startswith("---"))
    )


def _total_usage(
    report: dict, decisions: list[dict], history_usage: dict[str, int] | None = None
) -> dict[str, int]:
    keys = (
        "requests",
        "input_tokens",
        "cached_tokens",
        "output_tokens",
        "reasoning_tokens",
        "total_tokens",
    )
    raw = report.get("usage")
    report_totals = (
        {key: int(raw.get(key) or 0) for key in keys} if isinstance(raw, dict) and raw else None
    )
    history_totals = (
        {key: int(history_usage.get(key) or 0) for key in keys} if history_usage else None
    )
    # Prefer RunHistory totals whenever post-report events (e.g. runbook_repaired) added tokens.
    if history_totals and (
        report_totals is None or history_totals["total_tokens"] >= report_totals["total_tokens"]
    ):
        return history_totals
    if report_totals is not None:
        return report_totals
    totals = {key: 0 for key in keys}
    for event in decisions:
        usage = event.get("usage") or {}
        for key in keys:
            totals[key] += int(usage.get(key) or 0)
    return totals
