"""Declarative evaluation and ablation suite runner for HerAgent."""

from __future__ import annotations

import json
import os
import shlex
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field

from ..deployment.agent import run_deployment_agent
from ..deployment.components import resolve_components
from ..deployment.serialization import load_yaml
from .metrics import AggregateMetrics, RunMetrics, aggregate_runs, evaluate_run
from .replay import _run_shell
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
    timeout: int = Field(default=600, gt=0)
    tasks: list[SuiteTaskSpec] = Field(min_length=1)
    variants: dict[str, list[str]] = Field(min_length=1)


class SuiteResult(BaseModel):
    suite_name: str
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
    execute: bool = True,
    decide=None,
) -> SuiteResult:
    """Execute every variant x task x trial in a suite YAML and emit paper-ready reports."""
    suite_path = suite_path.resolve()
    suite = EvalSuite.model_validate(load_yaml(suite_path))
    active_model = model or suite.model
    active_trials = trials or suite.trials
    active_replay = suite.replay if replay is None else replay

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    root = (output_dir or Path(".pheragent/evals") / f"{suite.name}-{stamp}").resolve()
    root.mkdir(parents=True, exist_ok=True)

    all_runs: list[RunMetrics] = []
    aggregates: list[AggregateMetrics] = []

    for variant_name, component_specs in suite.variants.items():
        variant_runs: list[RunMetrics] = []
        for task_spec in suite.tasks:
            task_path = _resolve_task_path(suite_path.parent, task_spec.task)
            setup = _resolve_script(task_spec.setup, task_path, "setup.sh")
            teardown = _resolve_script(task_spec.teardown, task_path, "teardown.sh")
            for trial in range(1, active_trials + 1):
                if teardown:
                    code, err = _run_shell(
                        teardown, cwd=suite_path.parent, env=os.environ, timeout=180
                    )
                    if code != 0:
                        raise RuntimeError(
                            f"pre-trial teardown failed for {task_spec.name}: {err or code}"
                        )
                if setup:
                    code, err = _run_shell(
                        setup, cwd=suite_path.parent, env=os.environ, timeout=300
                    )
                    if code != 0:
                        raise RuntimeError(
                            f"pre-trial setup failed for {task_spec.name}: {err or code}"
                        )
                run_name = f"{variant_name}__{task_spec.name}__t{trial}"
                run_dir = root / run_name
                components = resolve_components(component_specs)
                run_deployment_agent(
                    task_path,
                    run_dir,
                    model=active_model,
                    execute=execute,
                    decide=decide,
                    harness_components=components,
                )
                metrics = evaluate_run(
                    run_dir,
                    verify=True,
                    replay=active_replay,
                    setup=setup,
                    teardown=teardown,
                    timeout=suite.timeout,
                    source_base=task_path.parent,
                )
                write_evaluation(run_dir, metrics)
                if teardown:
                    _run_shell(teardown, cwd=suite_path.parent, env=os.environ, timeout=180)
                variant_runs.append(metrics)
                all_runs.append(metrics)
        aggregates.append(aggregate_runs(variant_runs, label=variant_name))

    result = SuiteResult(
        suite_name=suite.name,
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
