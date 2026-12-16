"""Declarative evaluation and ablation suite runner for HerAgent."""

from __future__ import annotations

import json
import os
import re
import shlex
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field

from ..deployment.agent import run_deployment_agent
from ..deployment.components import ReflectionComponent, resolve_components
from ..deployment.console import console
from ..deployment.history import RunHistory
from ..deployment.llm import LLMError
from ..deployment.runbook import generate_handover, repair_runbook
from ..deployment.serialization import load_yaml
from ..deployment.task import DeploymentTask
from .external import check_external_binary, parse_external_variant, run_external_agent
from .metrics import (
    AggregateMetrics,
    RunMetrics,
    aggregate_runs,
    evaluate_run,
    is_false_positive,
    is_verified_success,
)
from .reflexion import reflect_on_run
from .replay import _run_shell, force_rmtree, load_run_task, replay_runbook, verify_checks
from .report import render_aggregate, render_summary, write_evaluation


class SuiteTaskSpec(BaseModel):
    name: str
    task: Path
    setup: str | None = None
    teardown: str | None = None


class EvalSuite(BaseModel):
    name: str
    model: str = "gpt-5.6-terra"
    trials: int = Field(default=1, gt=0)
    replay: bool = True
    replay_repairs: int = Field(default=2, ge=0)
    sandbox: bool = True
    reflexion: bool = False
    timeout: int = Field(default=600, gt=0)
    tasks: list[SuiteTaskSpec] = Field(min_length=1)
    variants: dict[str, list[str]] = Field(min_length=1)


_KNOWN_SPLITS = {"train", "val", "test", "synthetic"}


class SuiteResult(BaseModel):
    suite_name: str
    split: str = "custom"
    model: str
    trials: int
    aggregates: list[AggregateMetrics]
    runs: list[RunMetrics]


def run_suite(
    suite_path: Path,
    output_dir: Path | None = None,
    *,
    model: str | None = None,
    trials: int | None = None,
    replay: bool | None = None,
    sandbox: bool | None = None,
    execute: bool = True,
    decide=None,
    reflector=None,
    repair=None,
) -> SuiteResult:
    """Execute every variant x task x trial in a suite YAML and emit paper-ready reports."""
    suite_path = suite_path.resolve()
    suite = EvalSuite.model_validate(load_yaml(suite_path))
    active_model = model or suite.model
    active_trials = trials or suite.trials
    active_replay = suite.replay if replay is None else replay
    active_sandbox = suite.sandbox if sandbox is None else sandbox

    resolved_tasks = [_resolve_task_path(suite_path.parent, spec.task) for spec in suite.tasks]
    suite_split = _suite_split(resolved_tasks)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    root = (
        output_dir or Path(".pheragent/trajectories") / suite_split / f"{suite.name}-{stamp}"
    ).resolve()
    root.mkdir(parents=True, exist_ok=True)

    all_runs: list[RunMetrics] = []
    aggregates: list[AggregateMetrics] = []
    stop_reason: str | None = None
    console.header(
        f"Suite: {suite.name}",
        f"{active_model} · {len(suite.tasks)} task(s) · {active_trials} trial(s) · {suite_split}",
    )

    for variant_name, component_specs in suite.variants.items():
        if stop_reason:
            break
        external_adapter = parse_external_variant(component_specs)
        if external_adapter is not None:
            check_external_binary(external_adapter)
        variant_runs: list[RunMetrics] = []
        for task_idx, (task_spec, task_path) in enumerate(
            zip(suite.tasks, resolved_tasks, strict=True), start=1
        ):
            if stop_reason:
                break
            task_split = _infer_split(task_path)
            setup = _resolve_script(task_spec.setup, task_path, "setup.sh")
            teardown = _resolve_script(task_spec.teardown, task_path, "teardown.sh")
            reflections: list[str] = []
            for trial in range(1, active_trials + 1):
                run_name = f"{variant_name}__{task_spec.name}__t{trial}"
                run_dir = root / run_name
                cached = _load_completed_run(run_dir)
                if cached is not None:
                    console.notice("info", f"Skipping completed {run_name} ({cached.status})")
                    variant_runs.append(cached)
                    all_runs.append(cached)
                    if suite.reflexion:
                        if cached.status == "SUCCESS" and cached.check_pass is True:
                            break
                        refl_path = run_dir / "reflection.txt"
                        if refl_path.is_file():
                            note = refl_path.read_text(encoding="utf-8").strip()
                            if note:
                                reflections.append(note)
                    continue
                if run_dir.exists():
                    force_rmtree(run_dir)
                console.notice(
                    "info",
                    (
                        f"Task {task_idx}/{len(suite.tasks)} · {task_spec.name} · "
                        f"Trial {trial}/{active_trials} ({variant_name})"
                    ),
                )
                if teardown:
                    with console.phase(f"Cleaning up {task_spec.name}"):
                        code, err = _run_shell(
                            teardown, cwd=suite_path.parent, env=os.environ, timeout=180
                        )
                    if code != 0:
                        raise RuntimeError(
                            f"pre-trial teardown failed for {task_spec.name}: {err or code}"
                        )
                if setup:
                    with console.phase(f"Setting up {task_spec.name}"):
                        code, err = _run_shell(
                            setup,
                            cwd=suite_path.parent,
                            env=os.environ,
                            timeout=max(300, suite.timeout),
                        )
                    if code != 0:
                        raise RuntimeError(
                            f"pre-trial setup failed for {task_spec.name}: {err or code}"
                        )
                if teardown or setup:
                    _assert_clean_target(task_path, task_spec.name, cwd=suite_path.parent)
                trial_failed = False
                try:
                    if external_adapter is not None:
                        report = run_external_agent(
                            external_adapter,
                            task_path,
                            run_dir,
                            model=active_model,
                            timeout=suite.timeout,
                        )
                        should_replay = False
                    else:
                        components = resolve_components(component_specs)
                        if suite.reflexion and reflections:
                            components = (*components, ReflectionComponent(reflections))
                        report = run_deployment_agent(
                            task_path,
                            run_dir,
                            model=active_model,
                            execute=execute,
                            decide=decide,
                            harness_components=components,
                            sandbox=active_sandbox,
                            interactive=False,
                            write_handover=False,
                        )
                        should_replay = active_replay and report.get("status") == "SUCCESS"
                    eval_label = (
                        "Verifying + replaying runbook"
                        if should_replay
                        else "Verifying deployment"
                    )
                    with console.phase(eval_label):
                        metrics = evaluate_run(
                            run_dir,
                            verify=True,
                            replay=should_replay,
                            setup=setup,
                            teardown=teardown,
                            timeout=suite.timeout,
                            source_base=task_path.parent,
                            split=task_split,
                            task_name=task_spec.name,
                        )
                    repair_fn = repair if repair is not None else (
                        repair_runbook if decide is None else None
                    )
                    if (
                        should_replay
                        and metrics.runbook_replay_pass is False
                        and suite.replay_repairs > 0
                        and repair_fn is not None
                    ):
                        metrics = _repair_failed_replay(
                            run_dir,
                            metrics,
                            model=active_model,
                            max_repairs=suite.replay_repairs,
                            setup=setup,
                            teardown=teardown,
                            timeout=suite.timeout,
                            source_base=task_path.parent,
                            repair_fn=repair_fn,
                        )
                    if (
                        external_adapter is None
                        and decide is None
                        and report.get("status") == "SUCCESS"
                        and (metrics.runbook_replay_pass is True or (not should_replay and metrics.check_pass is True))
                    ):
                        with console.phase("Writing HANDOVER.md"):
                            generate_handover(
                                run_dir,
                                RunHistory(run_dir),
                                load_run_task(run_dir) or DeploymentTask.model_validate(load_yaml(task_path)),
                                model=active_model,
                                replay_passed=metrics.runbook_replay_pass,
                                replay_duration_seconds=metrics.replay_duration_seconds,
                            )
                    write_evaluation(run_dir, metrics)
                    _report_eval_summary(task_spec.name, metrics)
                except BaseException:
                    trial_failed = True
                    raise
                finally:
                    force_rmtree(run_dir / "workspace")
                    force_rmtree(run_dir / ".sandbox")
                    force_rmtree(run_dir / ".config")
                    if teardown:
                        with console.phase(f"Cleaning up {task_spec.name}"):
                            code, err = _run_shell(
                                teardown, cwd=suite_path.parent, env=os.environ, timeout=180
                            )
                        if code != 0 and not trial_failed:
                            raise RuntimeError(
                                f"post-trial teardown failed for {task_spec.name}: {err or code}"
                            )
                variant_runs.append(metrics)
                all_runs.append(metrics)
                if _is_credit_exhausted(report):
                    stop_reason = (
                        f"API credit balance exhausted during {run_name}; "
                        f"saved {len(all_runs)} completed run(s) to {root}"
                    )
                    console.notice(
                        "error",
                        f"suite stopped early: {stop_reason}",
                        hint=f"Top up API credits, then resume with --output {root}",
                    )
                    break
                if suite.reflexion:
                    if is_verified_success(metrics.status, metrics.check_pass):
                        break
                    if trial < active_trials:
                        with console.phase(f"Reflecting on trial {trial}"):
                            note = (
                                reflector(run_dir, tuple(reflections))
                                if reflector is not None
                                else reflect_on_run(run_dir, reflections, model=active_model)
                            )
                        if note:
                            (run_dir / "reflection.txt").write_text(note + "\n", encoding="utf-8")
                            reflections.append(note)
        if variant_runs:
            aggregates.append(aggregate_runs(variant_runs, label=variant_name))

    result = SuiteResult(
        suite_name=suite.name,
        split=suite_split,
        model=active_model,
        trials=active_trials,
        aggregates=aggregates,
        runs=all_runs,
    )
    (root / "suite-metrics.json").write_text(
        json.dumps(result.model_dump(), indent=2) + "\n", encoding="utf-8"
    )
    summary = (
        f"# {suite.name} ({active_model}, k={active_trials})\n\n"
        "## Variant Summary\n\n"
        f"{render_aggregate(aggregates)}\n"
        "## Per-Run Breakdown\n\n"
        f"{render_summary(all_runs)}"
    )
    (root / "suite-summary.md").write_text(summary, encoding="utf-8")
    return result


def _report_eval_summary(task_name: str, metrics: RunMetrics) -> None:
    check_label = (
        "PASS" if metrics.check_pass is True else "FAIL" if metrics.check_pass is False else "N/A"
    )
    replay_label = (
        "PASS"
        if metrics.runbook_replay_pass is True
        else "FAIL"
        if metrics.runbook_replay_pass is False
        else "SKIP"
    )
    verified = metrics.status == "SUCCESS" and metrics.check_pass is True
    console.summary(
        "VERIFIED PASS" if verified else "FAIL",
        {"task": task_name, "check": check_label, "replay": replay_label},
    )


def _load_completed_run(run_dir: Path) -> RunMetrics | None:
    """Return persisted metrics for a finished trial, or None if not yet evaluated."""
    metrics_path = run_dir / "eval-metrics.json"
    if not metrics_path.is_file():
        return None
    return RunMetrics.model_validate_json(metrics_path.read_text(encoding="utf-8"))


def _is_infra_replay_error(error: str | None) -> bool:
    return bool(error and error.startswith(("teardown failed:", "setup failed:")))


def _repair_failed_replay(
    run_dir: Path,
    metrics: RunMetrics,
    *,
    model: str,
    max_repairs: int,
    setup: str | None,
    teardown: str | None,
    timeout: int,
    source_base: Path | None,
    repair_fn,
) -> RunMetrics:
    """Retry runbook repair and replay up to max_repairs times, stopping on first pass."""
    if _is_infra_replay_error(metrics.replay_error):
        return metrics
    task = load_run_task(run_dir)
    runbook_path = run_dir / "runbook.sh"
    if task is None or not runbook_path.is_file():
        return metrics

    history = RunHistory(run_dir)
    last_error = metrics.replay_error or f"runbook exited with code {metrics.replay_exit_code}"
    attempts = metrics.runbook_replay_attempts or 1
    outcome = None
    for repair_idx in range(1, max_repairs + 1):
        with console.phase(f"Repairing + replaying runbook ({repair_idx}/{max_repairs})"):
            try:
                repaired = repair_fn(
                    run_dir,
                    history,
                    task,
                    model=model,
                    current_script=runbook_path.read_text(encoding="utf-8"),
                    error=last_error,
                )
            except LLMError:
                break
            runbook_path.write_text(repaired, encoding="utf-8")
            runbook_path.chmod(0o755)
            outcome = replay_runbook(
                run_dir,
                task,
                setup=setup,
                teardown=teardown,
                timeout=timeout,
                source_base=source_base,
            )
            attempts += 1
            if outcome.passed or _is_infra_replay_error(outcome.error):
                break
            last_error = outcome.error or f"runbook exited with code {outcome.exit_code}"

    if outcome is None:
        return metrics
    usage = history.usage()
    usage_update: dict[str, int] = {}
    if usage.get("total_tokens", 0) >= metrics.total_tokens:
        inp = int(usage.get("input_tokens", 0))
        cached = int(usage.get("cached_tokens", 0))
        usage_update = {
            "requests": int(usage.get("requests", 0)),
            "input_tokens": inp,
            "cached_tokens": cached,
            "uncached_input_tokens": max(0, inp - cached),
            "output_tokens": int(usage.get("output_tokens", 0)),
            "reasoning_tokens": int(usage.get("reasoning_tokens", 0)),
            "total_tokens": int(usage.get("total_tokens", 0)),
        }
    return metrics.model_copy(
        update={
            "runbook_replay_pass": outcome.passed,
            "runbook_replay_attempts": attempts,
            "replay_exit_code": outcome.exit_code,
            "replay_duration_seconds": outcome.duration_seconds,
            "replay_error": outcome.error,
            "false_positive": is_false_positive(
                metrics.status, metrics.check_pass, outcome.passed
            ),
            **usage_update,
        }
    )


def _assert_clean_target(task_path: Path, task_name: str, *, cwd: Path) -> None:
    """Fail fast if task.check already passes on a supposedly clean target before the trial."""
    task = DeploymentTask.model_validate(load_yaml(task_path))
    if not task.task.check:
        return
    fast_checks = [
        re.sub(r"--retry\s+\d+", "--retry 0 --max-time 3", cmd) for cmd in task.task.check
    ]
    probe_task = task.model_copy(
        update={"task": task.task.model_copy(update={"check": fast_checks})}
    )
    if verify_checks(probe_task, cwd, timeout=15).passed:
        raise RuntimeError(
            f"dirty target for {task_name}: task.check already passed before trial started"
        )


def _is_credit_exhausted(report: dict) -> bool:
    reason = str(report.get("reason") or "").casefold()
    return report.get("status") == "FAILED" and any(
        marker in reason for marker in ("credit_balance_exhausted", "insufficient_quota")
    )


def _infer_split(task_path: Path) -> str | None:
    """Infer train/val/test/synthetic from a canonical tasks/<split>/<name>/task.yaml path."""
    parent_split = task_path.resolve().parent.parent.name
    return parent_split if parent_split in _KNOWN_SPLITS else None


def _suite_split(task_paths: list[Path]) -> str:
    found = {_infer_split(path) for path in task_paths} - {None}
    if len(found) == 1:
        return next(iter(found))  # type: ignore[return-value]
    return "mixed" if len(found) > 1 else "custom"


def _resolve_task_path(suite_dir: Path, task_path: Path) -> Path:
    if task_path.is_absolute():
        return task_path
    candidate = (suite_dir / task_path).resolve()
    return candidate if candidate.exists() else task_path.resolve()


def _resolve_script(explicit: str | None, task_path: Path, filename: str) -> str | None:
    if explicit:
        return explicit
    script = task_path.parent / filename
    return f"sh {shlex.quote(str(script))}" if script.is_file() else None
