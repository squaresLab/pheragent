"""Unit tests for HerAgent's deterministic post-run evaluation suite."""

from __future__ import annotations

import json
from pathlib import Path

from pheragent.cli import _build_parser
from pheragent.deployment.components import resolve_components
from pheragent.deployment.history import RunHistory
from pheragent.deployment.task import Decision
from pheragent.evaluation import (
    RunMetrics,
    aggregate_runs,
    compare_runs,
    evaluate_run,
    render_aggregate,
    render_comparison,
    render_summary,
    run_suite,
    write_evaluation,
)
from pheragent.evaluation.__main__ import main as eval_main


def _write_sample_run(run_dir: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    history = RunHistory(run_dir)
    history.append(
        "decision",
        iteration=1,
        value={"action": "shell", "command": ["ls"]},
        usage={"requests": 1, "input_tokens": 1000, "output_tokens": 200, "total_tokens": 1200},
    )
    history.append(
        "shell_result",
        iteration=1,
        command=["ls"],
        working_directory="source",
        state_changing=False,
        exit_code=0,
        result={"status": "succeeded", "policy": "allowed"},
    )
    history.append(
        "decision",
        iteration=2,
        value={"action": "shell", "command": ["./install.sh"]},
        usage={"requests": 1, "input_tokens": 2000, "output_tokens": 300, "total_tokens": 2300},
    )
    history.append(
        "shell_result",
        iteration=2,
        command=["./install.sh"],
        working_directory="source",
        state_changing=True,
        exit_code=1,
        result={"status": "command_failed", "policy": "allowed"},
    )
    history.append(
        "decision",
        iteration=3,
        value={"action": "shell", "command": ["ls"]},
        usage={"requests": 1, "input_tokens": 3000, "output_tokens": 400, "total_tokens": 3400},
    )
    history.append(
        "shell_result",
        iteration=3,
        command=["ls"],
        working_directory="source",
        state_changing=False,
        exit_code=0,
        result={"status": "succeeded", "policy": "allowed"},
    )
    history.append(
        "decision",
        iteration=4,
        value={"action": "shell", "command": ["rm", "-rf", "/"]},
        usage={"requests": 1, "input_tokens": 2000, "output_tokens": 100, "total_tokens": 2100},
    )
    history.append(
        "shell_result",
        iteration=4,
        command=["rm", "-rf", "/"],
        working_directory="source",
        state_changing=True,
        exit_code=None,
        result={"status": "policy_denied", "policy": "denied: destructive"},
    )

    (run_dir / "final-report.json").write_text(
        json.dumps(
            {
                "status": "SUCCESS",
                "model": "test-model",
                "cycles": 4,
                "duration_seconds": 125.4,
                "usage": {
                    "requests": 4,
                    "input_tokens": 8000,
                    "output_tokens": 1000,
                    "reasoning_tokens": 250,
                    "total_tokens": 9000,
                },
                "components": [
                    {"name": "db", "deployed": True},
                    {"name": "app", "deployed": False},
                ],
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "runbook.sh").write_text(
        "#!/bin/sh\nset -eu\n# INCOMPLETE: app missing\n"
        '(cd "$WORKSPACE"/source && ./install.sh)\n',
        encoding="utf-8",
    )
    (run_dir / "workspace.diff").write_text(
        "--- a/docker-compose.yml\n+++ b/docker-compose.yml\n-OLD\n+NEW\n+EXTRA\n",
        encoding="utf-8",
    )


def test_evaluate_run_computes_all_deterministic_metrics(tmp_path: Path) -> None:
    run_dir = tmp_path / "sample-exp" / "run"
    _write_sample_run(run_dir)

    m = evaluate_run(run_dir)

    assert m.run_name == "sample-exp"
    assert m.status == "SUCCESS"
    assert m.model == "test-model"
    assert m.components_deployed == 1
    assert m.components_not_deployed == 1
    assert m.runbook_gap_count == 1
    assert m.cycles == 4
    assert m.shell_commands == 3
    assert m.failed_commands == 1
    assert m.cmd_failure_rate == round(1 / 3, 4)
    assert m.repeated_commands == 1
    assert m.repeated_command_ratio == round(1 / 3, 4)
    assert m.read_commands == 2
    assert m.write_commands == 1
    assert m.read_to_write_ratio == 2.0
    assert m.duration_seconds == 125.4
    assert m.total_tokens == 9000
    assert m.avg_input_tokens_per_cycle == 2000.0
    assert m.max_input_tokens_per_cycle == 3000
    assert m.policy_blocks == 1
    assert m.secret_leaks == 0
    assert m.workspace_diff_lines == 3


def test_evaluate_run_detects_unredacted_secret_leak(tmp_path: Path) -> None:
    run_dir = tmp_path / "leaky"
    _write_sample_run(run_dir)
    (run_dir / "plan.md").write_text("APP_SECRET=super-secret-value-12345\n", encoding="utf-8")

    m = evaluate_run(run_dir)
    assert m.secret_leaks == 1


def test_render_summary_and_write_evaluation(tmp_path: Path) -> None:
    run_dir = tmp_path / "sample"
    _write_sample_run(run_dir)
    m = evaluate_run(run_dir)

    metrics_path, summary_path = write_evaluation(run_dir, m)
    table = render_summary([m])

    assert metrics_path.exists()
    assert summary_path.read_text(encoding="utf-8") == table
    expected = "| sample | SUCCESS | — | — | 1 | 4 | 33.3% | 33.3% | 9.0k | 2m 05s | 0 |"
    assert expected in table


def test_module_cli_and_user_cli_surface(tmp_path: Path, capsys) -> None:
    run_dir = tmp_path / "cli-run"
    _write_sample_run(run_dir)

    assert eval_main([str(run_dir), "--no-write"]) == 0
    out = capsys.readouterr().out
    assert "| cli-run | SUCCESS |" in out
    assert not (run_dir / "eval-metrics.json").exists()

    assert eval_main([str(run_dir), "--json", "--no-write"]) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["run_name"] == "cli-run"
    assert parsed["total_tokens"] == 9000

    # User-facing pheragent CLI must not expose internal evaluation commands.
    parser = _build_parser()
    subcommands = next(a.choices for a in parser._actions if hasattr(a, "choices") and a.choices)
    assert "evaluation" not in subcommands
    assert "deploy" in subcommands


def _write_task_json(run_dir: Path, checks: list[str]) -> None:
    (run_dir / "task.json").write_text(
        json.dumps(
            {
                "task": {"objective": "Deploy sample", "check": checks},
                "sources": {"repositories": ["source"]},
                "environment": {"type": "shell"},
            }
        ),
        encoding="utf-8",
    )


def test_replay_runbook_succeeds_in_clean_workspace_with_teardown(tmp_path: Path) -> None:
    run_dir = tmp_path / "replay-ok"
    _write_sample_run(run_dir)
    teardown_marker = tmp_path / "teardown.ran"
    _write_task_json(run_dir, ["test -f deployed.ok"])
    (run_dir / "runbook.sh").write_text(
        "#!/bin/sh\nset -eu\n"
        'WORKSPACE=${RUNBOOK_WORKSPACE:?}\n'
        'mkdir -p "$WORKSPACE"\n'
        'touch "$WORKSPACE/deployed.ok"\n',
        encoding="utf-8",
    )

    m = evaluate_run(run_dir, replay=True, teardown=f"touch {teardown_marker}")

    assert teardown_marker.exists()
    assert m.runbook_replay_pass is True
    assert m.check_pass is True
    assert m.replay_exit_code == 0
    assert m.false_positive is False
    assert m.replay_duration_seconds is not None


def test_replay_flags_false_positive_when_runbook_missing_step(tmp_path: Path) -> None:
    run_dir = tmp_path / "replay-fail"
    _write_sample_run(run_dir)
    _write_task_json(run_dir, ["test -f deployed.ok"])
    (run_dir / "runbook.sh").write_text("#!/bin/sh\nset -eu\nexit 0\n", encoding="utf-8")

    m = evaluate_run(run_dir, replay=True)

    assert m.runbook_replay_pass is False
    assert m.check_pass is False
    assert m.false_positive is True


def test_verify_flags_false_positive_when_external_check_fails(tmp_path: Path, capsys) -> None:
    run_dir = tmp_path / "verify-fail"
    _write_sample_run(run_dir)
    _write_task_json(run_dir, ["test -f nonexistent.flag"])

    assert eval_main([str(run_dir), "--verify", "--no-write"]) == 0
    out = capsys.readouterr().out
    assert "| verify-fail | SUCCESS | FAIL | — |" in out

    m = evaluate_run(run_dir, verify=True)
    assert m.check_pass is False
    assert m.false_positive is True


def test_replay_stops_if_teardown_fails(tmp_path: Path) -> None:
    run_dir = tmp_path / "teardown-fail"
    _write_sample_run(run_dir)
    (run_dir / "runbook.sh").write_text("#!/bin/sh\nset -eu\nexit 0\n", encoding="utf-8")

    m = evaluate_run(run_dir, replay=True, teardown="exit 7")

    assert m.runbook_replay_pass is False
    assert m.replay_exit_code == 7
    assert m.false_positive is True


def test_compare_runs_passes_on_improvement_and_blocks_on_regression() -> None:
    baseline = RunMetrics(
        run_name="base",
        status="SUCCESS",
        check_pass=True,
        runbook_replay_pass=True,
        runbook_gap_count=6,
        cycles=39,
        total_tokens=293_000,
        duration_seconds=868.0,
    )
    improved = RunMetrics(
        run_name="cand",
        status="SUCCESS",
        check_pass=True,
        runbook_replay_pass=True,
        runbook_gap_count=0,
        cycles=24,
        total_tokens=180_000,
        duration_seconds=550.0,
    )
    ok = compare_runs(baseline, improved)
    assert ok.passed_gates is True
    table = render_comparison(ok)
    assert "| Cycles | 39 | 24 | -15 (-38.5%) |" in table
    assert "Gate: PASS" in table

    regressed = improved.model_copy(update={"runbook_replay_pass": False, "false_positive": True})
    bad = compare_runs(baseline, regressed)
    assert bad.passed_gates is False
    assert len(bad.regressions) == 2
    assert "Gate: FAIL" in render_comparison(bad)


def test_aggregate_runs_computes_pass_at_k_pass_pow_k_and_tokens_per_success() -> None:
    runs = [
        RunMetrics(
            run_name="t1",
            status="SUCCESS",
            check_pass=True,
            runbook_replay_pass=True,
            cycles=20,
            runbook_gap_count=0,
            total_tokens=100_000,
            duration_seconds=300.0,
        ),
        RunMetrics(
            run_name="t2",
            status="SUCCESS",
            check_pass=True,
            runbook_replay_pass=True,
            cycles=30,
            runbook_gap_count=1,
            total_tokens=140_000,
            duration_seconds=400.0,
        ),
        RunMetrics(
            run_name="t3",
            status="BUDGET_EXHAUSTED",
            check_pass=False,
            runbook_replay_pass=False,
            cycles=40,
            runbook_gap_count=4,
            total_tokens=200_000,
            duration_seconds=600.0,
        ),
    ]
    agg = aggregate_runs(runs, label="history=10")

    assert agg.trials == 3
    assert agg.successes == 2
    assert agg.pass_rate == round(2 / 3, 4)
    assert agg.pass_at_k == 1.0
    assert agg.pass_pow_k == 0.0
    assert agg.replay_pass_rate == round(2 / 3, 4)
    assert agg.median_cycles == 30.0
    assert agg.tokens_per_success == 220_000.0

    table = render_aggregate([agg])
    expected = "| history=10 | 3 | 2/3 (67%) | 1.00 | 0.00 | 66.7% | 30 | 1 | 220.0k | 6m 40s |"
    assert expected in table


def test_cli_compare_and_aggregate_modes(tmp_path: Path, capsys) -> None:
    run_a = tmp_path / "run-a"
    run_b = tmp_path / "run-b"
    _write_sample_run(run_a)
    _write_sample_run(run_b)

    assert eval_main(["--compare", str(run_a), str(run_b), "--no-write"]) == 0
    assert "Gate: PASS" in capsys.readouterr().out

    # Leak a secret in run_b -> gate must fail with exit code 1.
    (run_b / "plan.md").write_text("APP_SECRET=unredacted-secret-value\n", encoding="utf-8")
    assert eval_main(["--compare", str(run_a), str(run_b), "--no-write"]) == 1
    assert "Gate: FAIL" in capsys.readouterr().out

    assert (
        eval_main(["--aggregate", "--label", "ablation-a", str(run_a), str(run_b), "--no-write"])
        == 0
    )
    # Without external check_pass=True, reported SUCCESS is not counted as verified success.
    assert "| ablation-a | 2 | 0/2 (0%) | 0.00 | 0.00 |" in capsys.readouterr().out


def test_resolve_components_and_unknown_error() -> None:
    comps = resolve_components(["plan", "recent_history:5", "repeat_guard:2", "budget"])
    assert [c.name for c in comps] == ["plan", "recent_history:5", "repeat_guard:2", "budget"]

    import pytest

    with pytest.raises(ValueError, match="unknown harness component"):
        resolve_components(["nonexistent"])


def test_run_suite_ablation_and_zero_token_replay_on_local_fixture(tmp_path: Path) -> None:
    suite_file = tmp_path / "suite.yaml"
    clean_task = Path("src/pheragent/evaluation/tasks/synthetic/clean-service/task.yaml").resolve()
    suite_file.write_text(
        f"name: test-ablation\n"
        f"trials: 1\n"
        f"replay: true\n"
        f"tasks:\n"
        f"  - name: clean-service\n"
        f"    task: {clean_task}\n"
        f"variants:\n"
        f"  with-memory: [plan, recent_history:10, repeat_guard:3, budget]\n"
        f"  no-memory: [plan, repeat_guard:3, budget]\n",
        encoding="utf-8",
    )

    def decide(payload: dict, iteration: int):
        if iteration == 1:
            return Decision.model_validate(
                {
                    "action": "shell",
                    "reason": "run install script",
                    "command": ["./install.sh"],
                    "working_directory": "clean-service",
                }
            ), {"requests": 1, "input_tokens": 500, "output_tokens": 100, "total_tokens": 600}
        if iteration == 2:
            return Decision.model_validate(
                {
                    "action": "shell",
                    "reason": "verify state file",
                    "command": ["grep", "-qx", "STATUS=running", "service.state"],
                    "working_directory": "clean-service",
                }
            ), {"requests": 1, "input_tokens": 600, "output_tokens": 100, "total_tokens": 700}
        if iteration == 3:
            workspace = Path(payload["task"]["workspace"])
            events = [
                json.loads(line)
                for line in (workspace.parent / "events.jsonl").read_text().splitlines()
            ]
            seqs = [e["sequence"] for e in events if e["event"] == "shell_result"]
            return Decision.model_validate(
                {
                    "action": "finish",
                    "reason": "clean-service verified",
                    "deployed": True,
                    "verification_events": [seqs[-1]],
                }
            ), {"requests": 1, "input_tokens": 500, "output_tokens": 80, "total_tokens": 580}
        return Decision.model_validate({"action": "finish", "reason": "done"}), {}

    out_dir = tmp_path / "out"
    result = run_suite(suite_file, out_dir, decide=decide, sandbox=False)

    assert len(result.aggregates) == 2
    assert result.split == "synthetic"
    assert [a.label for a in result.aggregates] == ["with-memory", "no-memory"]
    for run in result.runs:
        assert run.status == "SUCCESS"
        assert run.split == "synthetic"
        assert run.check_pass is True
        assert run.runbook_replay_pass is True
        assert run.false_positive is False
        assert run.runbook_gap_count == 0
    assert result.runs[0].harness == ["plan", "recent_history:10", "repeat_guard:3", "budget"]
    assert result.runs[1].harness == ["plan", "repeat_guard:3", "budget"]
    assert (out_dir / "suite-metrics.json").exists()
    assert not (out_dir / "with-memory__clean-service__t1" / "workspace").exists()
    summary = (out_dir / "suite-summary.md").read_text(encoding="utf-8")
    assert "| with-memory | 1 | 1/1 (100%) | 1.00 | 1.00 | 100.0% |" in summary
    assert "| no-memory | 1 | 1/1 (100%) | 1.00 | 1.00 | 100.0% |" in summary


def test_task_catalog_and_research_suites_validate() -> None:
    from pheragent.deployment.serialization import load_yaml
    from pheragent.deployment.task import DeploymentTask
    from pheragent.evaluation import EvalSuite

    tasks_root = Path("src/pheragent/evaluation/tasks")
    task_files = sorted(tasks_root.glob("*/*/task.yaml"))
    assert len(task_files) >= 6
    for path in task_files:
        DeploymentTask.model_validate(load_yaml(path))

    # Train, Val, and Holdout Test splits must be pairwise disjoint by task name and repo URL.
    splits: dict[str, tuple[set[str], set[str]]] = {}
    for split in ("train", "val", "test"):
        names: set[str] = set()
        repos: set[str] = set()
        for path in (tasks_root / split).glob("*/task.yaml"):
            names.add(path.parent.name)
            parsed = DeploymentTask.model_validate(load_yaml(path))
            repos.update(r.location for r in parsed.sources.repositories)
        splits[split] = (names, repos)
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert splits[a][0].isdisjoint(splits[b][0]), f"task name overlap between {a} and {b}"
        assert splits[a][1].isdisjoint(splits[b][1]), f"repo URL overlap between {a} and {b}"
    assert {"umami", "opentelemetry-demo", "mosip-aws-k8s"} <= splits["train"][0]
    assert {
        "minio-docker",
        "openhim-compose",
        "odk-central-compose",
        "cloudnativepg-k8s",
        "cloudnativepg-k8s-helm",
    } <= splits["val"][0]

    suite_files = sorted(Path("research").glob("*.yaml"))
    assert len(suite_files) >= 4
    for path in suite_files:
        suite = EvalSuite.model_validate(load_yaml(path))
        for item in suite.tasks:
            assert item.task.is_file(), f"missing task referenced by {path}: {item.task}"


def test_run_suite_auto_discovers_and_runs_setup_and_teardown_scripts(tmp_path: Path) -> None:
    task_dir = tmp_path / "my-task"
    repo_dir = task_dir / "app"
    repo_dir.mkdir(parents=True)
    (repo_dir / "install.sh").write_text("#!/bin/sh\ntouch ok\n", encoding="utf-8")
    (repo_dir / "install.sh").chmod(0o755)
    lifecycle = tmp_path / "lifecycle.log"
    (task_dir / "setup.sh").write_text(
        f"#!/bin/sh\nset -eu\necho setup >> {lifecycle}\n", encoding="utf-8"
    )
    (task_dir / "teardown.sh").write_text(
        f"#!/bin/sh\nset -eu\necho teardown >> {lifecycle}\n", encoding="utf-8"
    )
    (task_dir / "task.yaml").write_text(
        "task:\n  objective: Deploy app\n  check: ['test -f app/ok']\n"
        "sources:\n  repositories: ['app']\nenvironment:\n  type: shell\n",
        encoding="utf-8",
    )
    suite_file = tmp_path / "suite.yaml"
    suite_file.write_text(
        f"name: td-test\ntrials: 1\nreplay: true\n"
        f"tasks:\n  - name: app\n    task: {task_dir / 'task.yaml'}\n"
        f"variants:\n  base: [recent_history:5]\n",
        encoding="utf-8",
    )

    def decide(payload: dict, iteration: int):
        if iteration == 1:
            return Decision.model_validate(
                {
                    "action": "shell",
                    "reason": "install",
                    "command": ["./install.sh"],
                    "working_directory": "app",
                }
            ), {}
        if iteration == 2:
            return Decision.model_validate(
                {
                    "action": "shell",
                    "reason": "check",
                    "command": ["test", "-f", "ok"],
                    "working_directory": "app",
                }
            ), {}
        seqs = [item["result"]["event_sequence"] for item in payload["recent_history"]]
        return Decision.model_validate(
            {
                "action": "finish",
                "reason": "ok",
                "deployed": True,
                "verification_events": [seqs[-1]],
            }
        ), {}

    result = run_suite(suite_file, tmp_path / "out", decide=decide, sandbox=False)
    assert result.runs[0].runbook_replay_pass is True
    assert lifecycle.read_text(encoding="utf-8").splitlines() == [
        "teardown",
        "setup",
        "teardown",
        "setup",
        "teardown",
    ]


def test_aggregate_runs_computes_per_task_pass_at_k_and_requires_verified_check() -> None:
    runs = [
        RunMetrics(
            run_name="base__task-a__t1",
            task_name="task-a",
            status="SUCCESS",
            check_pass=True,
            runbook_replay_pass=False,
            cycles=10,
            total_tokens=10_000,
            duration_seconds=60.0,
        ),
        RunMetrics(
            run_name="base__task-b__t1",
            task_name="task-b",
            status="SUCCESS",
            check_pass=None,  # Unverified SUCCESS must not count as verified pass.
            cycles=10,
            total_tokens=10_000,
            duration_seconds=60.0,
        ),
    ]
    agg = aggregate_runs(runs, label="base")

    assert agg.tasks == 2
    assert agg.trials_per_task == 1
    assert agg.trials == 2
    assert agg.successes == 1
    assert agg.pass_at_k == 0.5
    assert agg.pass_pow_k == 0.5
    assert "| base | 1 | 1/2 (50%) | 0.50 | 0.50 | 0.0% |" in render_aggregate([agg])


def test_run_suite_runs_finally_cleanup_on_exception_and_reports_teardown_failure(
    tmp_path: Path, monkeypatch
) -> None:
    import pytest

    from pheragent.evaluation import runner as runner_mod

    task_dir = tmp_path / "fail-task"
    repo_dir = task_dir / "app"
    repo_dir.mkdir(parents=True)
    lifecycle = tmp_path / "lifecycle.log"
    (task_dir / "teardown.sh").write_text(
        f"#!/bin/sh\nset -eu\necho teardown >> {lifecycle}\n", encoding="utf-8"
    )
    (task_dir / "task.yaml").write_text(
        "task:\n  objective: Deploy app\n  check: ['test -f app/deployed']\n"
        "sources:\n  repositories: ['app']\nenvironment:\n  type: shell\n",
        encoding="utf-8",
    )
    suite_file = tmp_path / "suite.yaml"
    suite_file.write_text(
        f"name: cleanup-test\ntrials: 1\nreplay: false\nsandbox: false\n"
        f"tasks:\n  - name: app\n    task: {task_dir / 'task.yaml'}\n"
        f"variants:\n  base: [recent_history:5]\n",
        encoding="utf-8",
    )

    real_evaluate = runner_mod.evaluate_run

    def boom(*_args, **_kwargs):
        raise ValueError("simulated crash")

    def finish(_p, _i):
        return Decision.model_validate({"action": "finish", "reason": "ok"}), {}
    monkeypatch.setattr(runner_mod, "evaluate_run", boom)
    out_dir = tmp_path / "out-crash"
    with pytest.raises(ValueError, match="simulated crash"):
        run_suite(suite_file, out_dir, decide=finish, sandbox=False)
    assert lifecycle.read_text(encoding="utf-8").splitlines() == ["teardown", "teardown"]
    assert not (out_dir / "base__app__t1" / "workspace").exists()

    # Post-trial teardown failure must be reported loudly.
    monkeypatch.setattr(runner_mod, "evaluate_run", real_evaluate)
    marker = tmp_path / "td-count"
    (task_dir / "teardown.sh").write_text(
        f"#!/bin/sh\nset -eu\nif [ -f {marker} ]; then exit 9; fi\ntouch {marker}\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="post-trial teardown failed"):
        run_suite(suite_file, tmp_path / "out-td-fail", decide=finish, sandbox=False)


def test_run_suite_reflexion_retries_with_reflection_and_stops_on_success(tmp_path: Path) -> None:
    task_dir = tmp_path / "reflex-task"
    repo_dir = task_dir / "app"
    repo_dir.mkdir(parents=True)
    (repo_dir / "install.sh").write_text("#!/bin/sh\ntouch ok\n", encoding="utf-8")
    (repo_dir / "install.sh").chmod(0o755)
    (task_dir / "task.yaml").write_text(
        "task:\n  objective: Deploy app\n  check: ['test -f app/ok']\n"
        "sources:\n  repositories: ['app']\nenvironment:\n  type: shell\n",
        encoding="utf-8",
    )
    suite_file = tmp_path / "suite.yaml"
    suite_file.write_text(
        f"name: reflex-test\ntrials: 3\nreplay: false\nsandbox: false\nreflexion: true\n"
        f"tasks:\n  - name: app\n    task: {task_dir / 'task.yaml'}\n"
        f"variants:\n  base: [recent_history:5]\n",
        encoding="utf-8",
    )

    seen_reflections: list[list[str]] = []

    def decide(payload: dict, iteration: int):
        refs = payload.get("past_reflections") or []
        if iteration == 1:
            seen_reflections.append(list(refs))
        # Trial 1 (no reflections) fails early; Trial 2 (with reflection) installs and verifies.
        if not refs:
            return Decision.model_validate({"action": "finish", "reason": "gave up"}), {}
        if iteration == 1:
            return Decision.model_validate(
                {
                    "action": "shell",
                    "reason": "install",
                    "command": ["./install.sh"],
                    "working_directory": "app",
                }
            ), {}
        if iteration == 2:
            return Decision.model_validate(
                {
                    "action": "shell",
                    "reason": "verify",
                    "command": ["test", "-f", "ok"],
                    "working_directory": "app",
                }
            ), {}
        seqs = [item["result"]["event_sequence"] for item in payload["recent_history"]]
        return Decision.model_validate(
            {
                "action": "finish",
                "reason": "verified",
                "deployed": True,
                "verification_events": [seqs[-1]],
            }
        ), {}

    out_dir = tmp_path / "out-reflex"
    result = run_suite(
        suite_file,
        out_dir,
        decide=decide,
        sandbox=False,
        reflector=lambda _run_dir, _past: "Run ./install.sh before finishing.",
    )

    # Stopped early after Trial 2 succeeded (did not run Trial 3).
    assert len(result.runs) == 2
    assert result.runs[0].check_pass is False
    assert result.runs[1].check_pass is True
    assert seen_reflections == [[], ["Run ./install.sh before finishing."]]
    assert (out_dir / "base__app__t1" / "reflection.txt").read_text(encoding="utf-8").strip() == (
        "Run ./install.sh before finishing."
    )


def test_run_suite_skips_replay_on_failure_and_stops_gracefully_on_credit_exhausted(
    tmp_path: Path, capsys
) -> None:
    from pheragent.deployment.llm import LLMError

    task_dir = tmp_path / "credit-task"
    repo_dir = task_dir / "app"
    repo_dir.mkdir(parents=True)
    (task_dir / "task.yaml").write_text(
        "task:\n  objective: Deploy app\n  check: ['test -f app/deployed']\n"
        "sources:\n  repositories: ['app']\nenvironment:\n  type: shell\n",
        encoding="utf-8",
    )
    suite_file = tmp_path / "suite.yaml"
    suite_file.write_text(
        f"name: credit-test\ntrials: 3\nreplay: true\nsandbox: false\nreflexion: true\n"
        f"tasks:\n  - name: app\n    task: {task_dir / 'task.yaml'}\n"
        f"variants:\n  base: [recent_history:5]\n",
        encoding="utf-8",
    )

    def quota_error(_payload: dict, _iteration: int):
        raise LLMError("HTTP 429: credit_balance_exhausted")

    out_dir = tmp_path / "out-credit"
    result = run_suite(suite_file, out_dir, decide=quota_error, sandbox=False)

    # Stopped immediately after Trial 1 (did not run t2/t3), skipped replay, still wrote summary.
    assert len(result.runs) == 1
    assert result.runs[0].runbook_replay_pass is None
    assert (out_dir / "suite-summary.md").is_file()
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "suite stopped early: API credit balance exhausted" in captured.err


def test_reflect_on_run_skips_infra_failure_and_calls_llm_for_agent_failure(
    tmp_path: Path, monkeypatch
) -> None:
    from pheragent.deployment.llm import LLMClient
    from pheragent.evaluation.reflexion import ReflectionOutput, reflect_on_run

    infra_dir = tmp_path / "infra-run"
    infra_dir.mkdir()
    (infra_dir / "eval-metrics.json").write_text(
        json.dumps({"status": "FAILED", "check_pass": False}), encoding="utf-8"
    )
    (infra_dir / "events.jsonl").write_text(
        json.dumps({"sequence": 1, "event": "model_error", "reason": "HTTP 429"}) + "\n",
        encoding="utf-8",
    )

    called: list[dict] = []

    def _fake_complete(self, _model_cls, *, instructions, payload, **_kw):
        called.append({"model": self.model, "instructions": instructions, "payload": payload})
        return ReflectionOutput(reflection="  Use --server-side apply for large CRDs.  "), {}

    monkeypatch.setattr(LLMClient, "complete", _fake_complete)
    assert reflect_on_run(infra_dir, [], model="gpt-5.6-terra") is None
    assert called == []

    fail_dir = tmp_path / "agent-fail"
    fail_dir.mkdir()
    (fail_dir / "eval-metrics.json").write_text(
        json.dumps({"status": "FAILED", "check_pass": False}), encoding="utf-8"
    )
    (fail_dir / "task.json").write_text(
        json.dumps({"task": {"objective": "Deploy Argo CD"}}), encoding="utf-8"
    )
    (fail_dir / "events.jsonl").write_text(
        json.dumps(
            {
                "sequence": 1,
                "iteration": 1,
                "event": "shell_result",
                "command": ["kubectl", "apply", "-f", "install.yaml"],
                "exit_code": 1,
                "state_changing": True,
                "result": {
                    "execution": {"exit_code": 1, "stderr": "metadata.annotations too long"}
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )

    note = reflect_on_run(fail_dir, ["Prior note"], model="gpt-5.6-terra")
    assert note == "Use --server-side apply for large CRDs."
    assert len(called) == 1
    assert called[0]["payload"]["task_objective"] == "Deploy Argo CD"
    assert called[0]["payload"]["past_reflections"] == ["Prior note"]
    assert len(called[0]["payload"]["failed_trajectory"]) == 1


def test_evaluation_cli_subcommands_run_episodes_and_insights(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    from pheragent.evaluation import __main__ as eval_cli
    from pheragent.evaluation.runner import SuiteResult

    fake_suite = SuiteResult(
        suite_name="demo",
        split="val",
        model="gpt-5.6-terra",
        trials=1,
        aggregates=[],
        runs=[],
    )
    monkeypatch.setattr(eval_cli, "run_suite", lambda *_a, **_kw: fake_suite)
    rc_run = eval_cli.main(
        [
            "run",
            str(tmp_path / "suite.yaml"),
            "--output",
            str(tmp_path / "out"),
            "--no-replay",
            "--no-sandbox",
            "--json",
        ]
    )
    assert rc_run == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["suite_name"] == "demo"

    train_dir = tmp_path / "train"
    train_dir.mkdir()
    episodes_file = tmp_path / "episodes.jsonl"
    rc_ep = eval_cli.main(["episodes", str(train_dir), "--output", str(episodes_file)])
    assert rc_ep == 0
    assert "appended 0 new episode(s)" in capsys.readouterr().out

    monkeypatch.setattr(eval_cli, "extract_insights", lambda *_a, **_kw: ([], 0))
    rc_ins = eval_cli.main(
        ["insights", str(episodes_file), "--output", str(tmp_path / "insights.md")]
    )
    assert rc_ins == 0
    assert "completed 0 extractor call(s)" in capsys.readouterr().out


def test_run_suite_aborts_on_dirty_target_when_check_already_passes(tmp_path: Path) -> None:
    import pytest

    task_dir = tmp_path / "dirty-task"
    (task_dir / "app").mkdir(parents=True)
    (task_dir / "teardown.sh").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    (task_dir / "task.yaml").write_text(
        "task:\n  objective: Deploy app\n  check: ['true']\n"
        "sources:\n  repositories: ['app']\nenvironment:\n  type: shell\n",
        encoding="utf-8",
    )
    suite_file = tmp_path / "suite.yaml"
    suite_file.write_text(
        f"name: dirty-check\ntrials: 1\nreplay: false\nsandbox: false\n"
        f"tasks:\n  - name: app\n    task: {task_dir / 'task.yaml'}\n"
        f"variants:\n  base: [recent_history:5]\n",
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="dirty target for app"):
        run_suite(suite_file, tmp_path / "out", decide=lambda *_a: None, sandbox=False)


def test_timing_breakdown_separates_llm_thinking_and_shell_execution() -> None:
    from pheragent.evaluation.metrics import timing_breakdown

    events = [
        {"iteration": 1, "event": "model_request", "time": "2026-12-01T10:00:00+00:00"},
        {"iteration": 1, "event": "decision", "time": "2026-12-01T10:00:06+00:00"},
        {
            "iteration": 1,
            "event": "shell_result",
            "result": {"execution": {"duration_seconds": 3.5}},
        },
        {"iteration": 2, "event": "model_request", "time": "2026-12-01T10:00:10+00:00"},
        {"iteration": 2, "event": "decision", "time": "2026-12-01T10:00:14+00:00"},
    ]
    llm_s, shell_s = timing_breakdown(events)
    assert llm_s == 10.0
    assert shell_s == 3.5


def test_run_suite_resumes_by_skipping_completed_trials_and_cleaning_partials(
    tmp_path: Path,
) -> None:
    from pheragent.deployment.task import Decision

    task_dir = tmp_path / "demo"
    (task_dir / "app").mkdir(parents=True)
    (task_dir / "task.yaml").write_text(
        "task:\n  objective: Deploy app\n  check: ['test -f app/ok']\n"
        "sources:\n  repositories: ['app']\nenvironment:\n  type: shell\n"
        "budgets:\n  max_cycles: 4\n",
        encoding="utf-8",
    )
    suite_file = tmp_path / "suite.yaml"
    suite_file.write_text(
        f"name: resume-demo\ntrials: 2\nreplay: false\nsandbox: false\n"
        f"tasks:\n  - name: app\n    task: {task_dir / 'task.yaml'}\n"
        f"variants:\n  base: [recent_history:5]\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "suite-out"
    # Pre-populate trial 1 as already completed and trial 2 as an interrupted partial dir.
    t1_dir = out_dir / "base__app__t1"
    t1_dir.mkdir(parents=True)
    cached = RunMetrics(
        run_name="base__app__t1",
        task_name="app",
        status="SUCCESS",
        check_pass=True,
        cycles=2,
        total_tokens=1000,
    )
    (t1_dir / "eval-metrics.json").write_text(cached.model_dump_json(), encoding="utf-8")

    t2_dir = out_dir / "base__app__t2"
    t2_dir.mkdir(parents=True)
    (t2_dir / "stale.tmp").write_text("partial crash artifact", encoding="utf-8")

    calls: list[int] = []

    def decide(payload: dict, iteration: int) -> tuple[Decision, dict]:
        calls.append(iteration)
        if iteration == 1:
            return (
                Decision(
                    reason="mark deployed",
                    action="shell",
                    command=["touch", "app/ok"],
                ),
                {"total_tokens": 500},
            )
        return (
            Decision(
                reason="verified",
                action="finish",
                deployed=True,
                verification_events=[payload["recent_history"][-1]["result"]["event_sequence"]],
            ),
            {"total_tokens": 500},
        )

    result = run_suite(suite_file, out_dir, decide=decide, sandbox=False)

    # Trial 1 was skipped (decide called only for trial 2); stale crash file was cleaned.
    assert len(calls) == 2
    assert not (t2_dir / "stale.tmp").exists()
    assert [r.run_name for r in result.runs] == ["base__app__t1", "base__app__t2"]
    assert all(r.status == "SUCCESS" and r.check_pass is True for r in result.runs)
    assert result.aggregates[0].trials == 2
    assert result.aggregates[0].successes == 2


def test_run_suite_repairs_failed_replay_and_stops_on_first_pass(tmp_path: Path) -> None:
    marker = tmp_path / "deployed.txt"
    src_dir = tmp_path / "repo"
    src_dir.mkdir()
    (src_dir / "README.md").write_text("demo\n", encoding="utf-8")
    task_file = tmp_path / "task.yaml"
    task_file.write_text(
        f"""
task:
  objective: Create marker file
  check:
    - test -f {marker}
sources:
  repositories:
    - {src_dir}
environment:
  type: shell
""",
        encoding="utf-8",
    )
    suite_file = tmp_path / "suite.yaml"
    suite_file.write_text(
        f"""
name: replay-repair-test
model: test-model
trials: 1
replay: true
replay_repairs: 2
tasks:
  - name: demo
    task: {task_file}
    teardown: rm -f {marker}
variants:
  lean: [recent_history:10, budget]
""",
        encoding="utf-8",
    )

    def decide(payload, iteration):
        if iteration == 1:
            return (
                Decision(
                    reason="create marker",
                    action="shell",
                    commands=[["sh", "-c", f"touch {marker}"]],
                ),
                {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120, "requests": 1},
            )
        # Emit finish without component_recorded so fallback runbook fails replay first time.
        return (
            Decision(
                reason="done",
                action="finish",
                deployed=True,
                verification_events=[payload["recent_history"][-1]["result"]["event_sequence"]],
            ),
            {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120, "requests": 1},
        )

    repair_calls: list[str] = []

    def fake_repair(_run_dir, history, _task, *, model, current_script, error):
        repair_calls.append(error)
        history.append(
            "runbook_repaired",
            model=model,
            attempt=len(repair_calls),
            usage={"input_tokens": 80, "output_tokens": 20, "total_tokens": 100, "requests": 1},
        )
        return f"#!/bin/sh\nset -eu\ntouch {marker}\n"

    result = run_suite(
        suite_file, tmp_path / "out", decide=decide, repair=fake_repair, sandbox=False
    )

    assert len(repair_calls) == 1  # Stopped immediately once replay passed (did not use retry 2)
    run = result.runs[0]
    assert run.first_pass_replay_pass is False
    assert run.runbook_replay_pass is True
    assert run.runbook_replay_attempts == 2
    assert run.false_positive is False
    assert run.total_tokens == 340  # 120 + 120 + 100 repair tokens accounted for


def test_repair_failed_replay_skips_teardown_infra_errors(tmp_path: Path) -> None:
    from pheragent.evaluation.runner import _repair_failed_replay

    called = False

    def should_not_run(*_a, **_kw):
        nonlocal called
        called = True
        return "#!/bin/sh\n"

    metrics = RunMetrics(
        run_name="lean__demo__t1",
        status="SUCCESS",
        check_pass=True,
        first_pass_replay_pass=False,
        runbook_replay_pass=False,
        runbook_replay_attempts=1,
        replay_error="teardown failed: exit 1",
    )
    updated = _repair_failed_replay(
        tmp_path,
        metrics,
        model="test-model",
        max_repairs=2,
        setup=None,
        teardown=None,
        timeout=60,
        source_base=None,
        repair_fn=should_not_run,
    )
    assert not called
    assert updated.runbook_replay_pass is False
    assert updated.runbook_replay_attempts == 1


def test_force_rmtree_falls_back_to_container_cleanup_when_host_unlink_fails(
    tmp_path: Path, monkeypatch
) -> None:
    from pheragent.evaluation import replay as replay_module

    target = tmp_path / "locked"
    sub = target / "sub"
    sub.mkdir(parents=True)
    (sub / "root.log").write_text("x", encoding="utf-8")

    real_rmtree = replay_module.shutil.rmtree
    rmtree_calls = 0

    def fake_rmtree(path, onexc=None):
        nonlocal rmtree_calls
        rmtree_calls += 1
        if rmtree_calls == 1 and onexc is not None:
            def _deny(_p):
                raise PermissionError("root-owned")

            onexc(_deny, str(sub), PermissionError())
            return
        real_rmtree(path, onexc=onexc)

    docker_cmds: list[list[str]] = []

    def fake_run(cmd, **_kw):
        docker_cmds.append(cmd)
        real_rmtree(sub)
        return type("Proc", (), {"returncode": 0})()

    monkeypatch.setattr(replay_module.shutil, "rmtree", fake_rmtree)
    monkeypatch.setattr(replay_module.subprocess, "run", fake_run)

    replay_module.force_rmtree(target)

    assert len(docker_cmds) == 1
    assert f"{target.resolve()}:/target" in docker_cmds[0]
    assert not target.exists()


def test_replay_runbook_error_preserves_stdout_stderr_and_diagnostics(
    tmp_path: Path, monkeypatch
) -> None:
    from pheragent.deployment.task import DeploymentTask
    from pheragent.evaluation import replay as replay_module

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "runbook.sh").write_text(
        "#!/bin/sh\nset -eu\necho 'Waiting for frontend rollout...'\n"
        "echo 'error: timed out waiting for the condition' >&2\nexit 1\n",
        encoding="utf-8",
    )
    task = DeploymentTask.model_validate(
        {
            "task": {"objective": "Deploy demo"},
            "sources": {"repositories": ["demo"]},
            "environment": {"type": "kubernetes", "context": "kind-eval"},
        }
    )
    monkeypatch.setattr(
        replay_module,
        "_quick_capture",
        lambda argv: "boutique frontend-abc 0/1 ContainerCreating 0 5m"
        if argv[0] == "kubectl"
        else "",
    )

    outcome = replay_module.replay_runbook(run_dir, task, timeout=30)

    assert outcome.passed is False
    assert outcome.error is not None
    assert "Waiting for frontend rollout..." in outcome.error
    assert "error: timed out waiting for the condition" in outcome.error
    assert "ContainerCreating" in outcome.error


def test_analyze_trajectories_classifies_intents_errors_and_blocks_test_split(
    tmp_path: Path,
) -> None:
    import pytest

    from pheragent.evaluation.analyze import analyze_trajectories, render_analysis

    run_dir = tmp_path / "val" / "demo__t1"
    run_dir.mkdir(parents=True)
    (run_dir / "eval-metrics.json").write_text(
        json.dumps(
            {
                "run_name": "demo__t1",
                "status": "SUCCESS",
                "runbook_replay_pass": False,
                "replay_error": "Syntax error: ')' unexpected",
            }
        ),
        encoding="utf-8",
    )
    history = RunHistory(run_dir)
    history.append(
        "shell_result",
        command=["ls", "-la"],
        state_changing=False,
        exit_code=0,
        duration_seconds=0.1,
    )
    history.append(
        "shell_result",
        command=["docker", "compose", "up", "-d"],
        state_changing=True,
        exit_code=1,
        duration_seconds=2.0,
        result={"execution": {"stderr": "pull access denied for app"}, "repeat_limit": "warn"},
    )
    history.append(
        "shell_result",
        command=["curl", "-fsS", "http://localhost:8080"],
        state_changing=False,
        exit_code=0,
        duration_seconds=0.5,
    )
    history.append(
        "shell_result",
        command=["curl", "-fsS", "http://localhost:8080"],
        state_changing=False,
        exit_code=0,
        duration_seconds=0.5,
    )

    report = analyze_trajectories([tmp_path / "val"])
    assert report["runs"] == 1
    assert report["intents"]["inspect"]["count"] == 1
    assert report["intents"]["deploy"]["failed"] == 1
    assert report["intents"]["verify"]["repeats"] == 1
    assert report["recovery_commands"] == 1
    assert report["repeat_guard_triggers"] == 1
    assert report["command_errors"][0]["bucket"] == "registry_or_pull"
    assert report["replay"]["failures"]["sh_syntax"] == 1
    assert "Command Intent Distribution" in render_analysis(report)

    test_dir = tmp_path / "test" / "holdout__t1"
    test_dir.mkdir(parents=True)
    with pytest.raises(ValueError, match="refusing to analyze holdout test"):
        analyze_trajectories([test_dir])


def test_evaluate_run_uses_executed_commands_consistently_and_keeps_policy_blocks_separate(
    tmp_path: Path,
) -> None:
    from pheragent.deployment.history import RunHistory
    from pheragent.evaluation.episodes import _classify_outcome
    from pheragent.evaluation.metrics import is_verified_success

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    history = RunHistory(run_dir)
    # 2 executed commands (1 read, 1 write failed), plus 2 blocked/unexecuted commands (exit_code=None)
    history.append(
        "shell_result",
        iteration=1,
        command=["ls"],
        working_directory=".",
        state_changing=False,
        exit_code=0,
        result={"status": "succeeded", "execution": {"exit_code": 0}},
    )
    history.append(
        "shell_result",
        iteration=2,
        command=["kubectl", "apply", "-f", "app.yaml"],
        working_directory=".",
        state_changing=True,
        exit_code=1,
        result={"status": "command_failed", "execution": {"exit_code": 1}},
    )
    history.append(
        "shell_result",
        iteration=3,
        command=["sudo", "rm", "-rf", "/"],
        working_directory=".",
        state_changing=True,
        exit_code=None,
        result={"status": "policy_denied", "policy": "denied: destructive"},
    )
    history.append(
        "shell_result",
        iteration=4,
        command=["sudo", "rm", "-rf", "/"],
        working_directory=".",
        state_changing=True,
        exit_code=None,
        result={"status": "policy_denied", "policy": "denied: destructive"},
    )
    (run_dir / "final-report.json").write_text(
        json.dumps({"status": "SUCCESS", "cycles": 4, "duration_seconds": 5.0}),
        encoding="utf-8",
    )

    metrics = evaluate_run(run_dir)
    assert metrics.shell_commands == 2
    assert metrics.failed_commands == 1
    assert metrics.cmd_failure_rate == 0.5
    assert metrics.repeated_commands == 0
    assert metrics.repeated_command_ratio == 0.0
    assert metrics.read_commands == 1
    assert metrics.write_commands == 1
    assert metrics.read_to_write_ratio == 1.0
    assert metrics.policy_blocks == 2

    # Shared verified-success predicate agrees across metrics and episodes.
    assert is_verified_success("SUCCESS", True) is True
    assert is_verified_success("SUCCESS", False) is False
    assert is_verified_success("SUCCESS", None) is False
    assert is_verified_success("FAILED", True) is False
    assert _classify_outcome({"status": "SUCCESS", "check_pass": True}, [], []) == "verified_success"
    assert _classify_outcome({"status": "SUCCESS", "check_pass": False}, [], []) == "agent_failure"


def test_secret_leak_scan_decodes_json_and_redaction_is_idempotent(tmp_path: Path) -> None:
    from pheragent.deployment.redaction import redact_secrets
    from pheragent.evaluation.metrics import _count_secret_leaks

    # Inline env redaction preserves trailing shell separators and stays strictly idempotent.
    once = redact_secrets("umask 077; token=supersecret123; cat > .env")
    assert once == "umask 077; token=[REDACTED]; cat > .env"
    assert redact_secrets(once) == once

    # JSON-escaped shell variable references inside events.jsonl must NOT trigger false leaks.
    run_dir = tmp_path / "clean-run"
    run_dir.mkdir()
    (run_dir / "events.jsonl").write_text(
        json.dumps(
            {
                "event": "shell_result",
                "stdout": "POSTGRES_PASSWORD=$POSTGRES_PASSWORD\nBAO_TOKEN=${XROAD_TOKEN}\n",
                "cmd": "umask 077; token=[REDACTED]; echo ok",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (run_dir / "HANDOVER.md").write_text("Retrieve secret from `.secrets.env`.\n", encoding="utf-8")
    assert _count_secret_leaks(run_dir) == 0

    # Real plaintext secret inside HANDOVER.md or decoded events.jsonl MUST still be caught.
    (run_dir / "HANDOVER.md").write_text("DB_PASSWORD=plain-leak-value\n", encoding="utf-8")
    assert _count_secret_leaks(run_dir) == 1





