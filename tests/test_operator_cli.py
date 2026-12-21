"""Tests for Slice 2 operator controls: --step, Ctrl+C steering, replay, and runs."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest

from pheragent.cli import _build_parser, main
from pheragent.deployment import cli as deploy_cli
from pheragent.deployment.agent import run_deployment_agent
from pheragent.deployment.history import RunHistory
from pheragent.deployment.task import Decision


def _write_local_task(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "README.md").write_text("# Demo\n", encoding="utf-8")
    task_path = tmp_path / "task.yaml"
    task_path.write_text(
        "\n".join(
            [
                "task:",
                "  objective: Create marker file and verify it",
                "sources:",
                "  repositories:",
                f"    - {repo}",
                "environment:",
                "  type: shell",
                "budgets:",
                "  max_cycles: 8",
                "  max_runtime_minutes: 5",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return task_path


def test_step_mode_confirms_writes_and_preserves_kv_cache_prefix(tmp_path: Path) -> None:
    task_path = _write_local_task(tmp_path)
    out_dir = tmp_path / "run-step"
    prompted_commands: list[list[list[str]]] = []
    step_responses = iter(
        [
            ("skip", ""),
            ("message", "write hello.txt instead of bad.txt"),
            ("run", ""),
        ]
    )

    def step_handler(_decision: Decision, commands: list[list[str]]) -> tuple[str, str]:
        prompted_commands.append(commands)
        return next(step_responses)

    snapshots: list[list[dict[str, str]]] = []
    turns = iter(
        [
            Decision(action="shell", reason="read workspace", commands=[["ls"]]),
            Decision(action="shell", reason="create temp", commands=[["touch", "skip.txt"]]),
            Decision(action="shell", reason="create bad", commands=[["touch", "bad.txt"]]),
            Decision(action="shell", reason="create hello", commands=[["touch", "hello.txt"]]),
        ]
    )

    def decide(payload: dict, iteration: int) -> tuple[Decision, dict[str, int]]:
        history = RunHistory(out_dir)
        chat_task = {k: v for k, v in payload["task"].items() if k != "workspace"}
        snapshots.append(history.conversation_messages(chat_task, max_cycles=8))
        try:
            return next(turns), {"requests": 1, "total_tokens": 10}
        except StopIteration:
            ok_seq = [
                e["sequence"]
                for e in history.events()
                if e["event"] == "shell_result" and e.get("exit_code") == 0
            ][-1]
            return (
                Decision(
                    action="finish",
                    reason="created hello.txt",
                    deployed=True,
                    verification_events=[ok_seq],
                ),
                {"requests": 1, "total_tokens": 10},
            )

    report = run_deployment_agent(
        task_path,
        out_dir,
        execute=True,
        decide=decide,
        step=True,
        step_handler=step_handler,
    )

    assert report["status"] == "SUCCESS"
    # Read-only `ls` did NOT prompt; only the 3 write commands prompted.
    assert prompted_commands == [
        [["touch", "skip.txt"]],
        [["touch", "bad.txt"]],
        [["touch", "hello.txt"]],
    ]
    ws = out_dir / "workspace"
    assert not (ws / "skip.txt").exists()
    assert not (ws / "bad.txt").exists()
    assert (ws / "hello.txt").exists()

    # Check operator guidance appears in turn 4 prompt and never mutates earlier prefix messages.
    # snapshots[3] is the prompt for iteration 4 (right after the [m] guidance on iteration 3).
    msg_before_guidance = snapshots[2]
    msg_after_guidance = snapshots[3]
    assert msg_after_guidance[: len(msg_before_guidance)] == msg_before_guidance
    assert (
        "[operator guidance]\nwrite hello.txt instead of bad.txt"
        in msg_after_guidance[-1]["content"]
    )
    # And on iteration 5, the entire snapshot from iteration 4 remains an exact prefix (KV cache).
    assert snapshots[4][: len(msg_after_guidance)] == msg_after_guidance


def test_step_mode_pause_and_resume(tmp_path: Path) -> None:
    task_path = _write_local_task(tmp_path)
    out_dir = tmp_path / "run-pause"

    def decide_pause(_payload: dict, _iteration: int) -> tuple[Decision, dict[str, int]]:
        return (
            Decision(action="shell", reason="write file", commands=[["touch", "a.txt"]]),
            {"requests": 1, "total_tokens": 10},
        )

    paused = run_deployment_agent(
        task_path,
        out_dir,
        execute=True,
        decide=decide_pause,
        step=True,
        step_handler=lambda _d, _c: ("pause", ""),
    )
    assert paused["status"] == "PAUSED"
    assert not (out_dir / "workspace" / "a.txt").exists()
    assert (out_dir / "final-report.json").is_file()

    # Resume with --resume and let the write proceed + finish cleanly.
    resumed_turns = iter(
        [
            Decision(action="shell", reason="write file", commands=[["touch", "a.txt"]]),
        ]
    )

    def decide_resume(_payload: dict, _iteration: int) -> tuple[Decision, dict[str, int]]:
        try:
            return next(resumed_turns), {"requests": 1, "total_tokens": 10}
        except StopIteration:
            ok_seq = [
                e["sequence"]
                for e in RunHistory(out_dir).events()
                if e["event"] == "shell_result" and e.get("exit_code") == 0
            ][-1]
            return (
                Decision(
                    action="finish",
                    reason="done after resume",
                    deployed=True,
                    verification_events=[ok_seq],
                ),
                {"requests": 1, "total_tokens": 10},
            )

    resumed = run_deployment_agent(
        task_path,
        out_dir,
        execute=True,
        resume=True,
        decide=decide_resume,
        step=True,
        step_handler=lambda _d, _c: ("run", ""),
    )
    assert resumed["status"] == "SUCCESS"
    assert (out_dir / "workspace" / "a.txt").exists()


def test_ctrl_c_steer_and_pause(tmp_path: Path) -> None:
    task_path = _write_local_task(tmp_path)
    out_dir = tmp_path / "run-ctrlc"
    calls = {"n": 0}
    interrupt_actions = iter([("message", "prefer port 9090"), ("pause", "")])

    def decide(_payload: dict, _iteration: int) -> tuple[Decision, dict[str, int]]:
        calls["n"] += 1
        if calls["n"] == 1:
            return (
                Decision(action="shell", reason="inspect", commands=[["ls"]]),
                {"requests": 1, "total_tokens": 5},
            )
        if calls["n"] in {2, 3}:
            raise KeyboardInterrupt
        return (
            Decision(action="finish", reason="never reached", deployed=False),
            {"requests": 1, "total_tokens": 5},
        )

    report = run_deployment_agent(
        task_path,
        out_dir,
        execute=True,
        decide=decide,
        interrupt_handler=lambda: next(interrupt_actions),
    )
    assert report["status"] == "PAUSED"
    history = RunHistory(out_dir)
    msgs = history.conversation_messages({"objective": "x"}, max_cycles=8)
    # Turn 1 decision + user feedback with operator guidance attached cleanly at the end.
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"]
    assert "[operator guidance]\nprefer port 9090" in msgs[-1]["content"]


def test_ctrl_c_non_interactive_pauses_immediately(tmp_path: Path) -> None:
    task_path = _write_local_task(tmp_path)
    out_dir = tmp_path / "run-ctrlc-ni"

    def decide(_payload: dict, _iteration: int) -> tuple[Decision, dict[str, int]]:
        raise KeyboardInterrupt

    report = run_deployment_agent(
        task_path,
        out_dir,
        execute=True,
        interactive=False,
        decide=decide,
    )
    assert report["status"] == "PAUSED"
    assert report["cycles"] == 0


def test_replay_command_runs_script_with_config_and_workspace(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_dir = tmp_path / "demo-run"
    run_dir.mkdir()
    marker = tmp_path / "replay-out.txt"
    runbook = run_dir / "runbook.sh"
    runbook.write_text(
        "\n".join(
            [
                "#!/bin/sh",
                "set -eu",
                'CONFIG_FILE="${1:-}"',
                'if [ -n "$CONFIG_FILE" ] && [ -r "$CONFIG_FILE" ]; then . "$CONFIG_FILE"; fi',
                (
                    'printf "%s|%s\\n" "${APP_DOMAIN:-unset}" "${RUNBOOK_WORKSPACE:-unset}" '
                    f"> {marker}"
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    runbook.chmod(0o755)
    cfg = tmp_path / "staging.env"
    cfg.write_text("APP_DOMAIN=staging.example.org\n", encoding="utf-8")
    ws = tmp_path / "fresh-ws"

    code = main(["replay", str(run_dir), str(cfg), "--workspace", str(ws)])
    assert code == 0
    assert marker.read_text(encoding="utf-8").strip() == f"staging.example.org|{ws.resolve()}"
    assert "Replay PASS" in capsys.readouterr().out

    # Missing config file returns exit code 2.
    assert main(["replay", str(run_dir), str(tmp_path / "missing.env")]) == 2
    assert "config file not found" in capsys.readouterr().err

    # Failing runbook propagates non-zero exit code.
    bad_book = tmp_path / "fail.sh"
    bad_book.write_text("#!/bin/sh\nexit 7\n", encoding="utf-8")
    assert main(["replay", str(bad_book)]) == 7
    assert "Replay FAILED (exit 7" in capsys.readouterr().err


def test_runs_command_lists_recent_runs_and_single_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    runs_root = tmp_path / "agent-runs"
    runs_root.mkdir()

    older = runs_root / "20261215T010000Z"
    older.mkdir()
    (older / "final-report.json").write_text(
        json.dumps({"status": "PAUSED", "cycles": 3, "duration_seconds": 12.5}),
        encoding="utf-8",
    )
    os.utime(older / "final-report.json", (1_700_000_000, 1_700_000_000))

    newer = runs_root / "20261215T020000Z"
    newer.mkdir()
    (newer / "final-report.json").write_text(
        json.dumps({"status": "SUCCESS", "cycles": 6, "duration_seconds": 45.0}),
        encoding="utf-8",
    )
    (newer / "runbook.sh").write_text("#!/bin/sh\n", encoding="utf-8")
    (newer / "HANDOVER.md").write_text("# Handover\n", encoding="utf-8")
    now = time.time()
    os.utime(newer / "final-report.json", (now, now))

    assert main(["runs", str(runs_root)]) == 0
    out = capsys.readouterr().out
    assert out.index("20261215T020000Z") < out.index("20261215T010000Z")
    assert "SUCCESS" in out
    assert "PAUSED" in out
    assert "HANDOVER.md, runbook.sh" in out

    # Single run directory inspection.
    assert main(["runs", str(newer)]) == 0
    detail = capsys.readouterr().out
    assert "Status:   SUCCESS" in detail
    assert str(newer / "runbook.sh") in detail

    # Missing directory returns 0 cleanly.
    assert main(["runs", str(tmp_path / "does-not-exist")]) == 0
    assert "No runs found" in capsys.readouterr().out


def test_cli_parser_and_paused_exit_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    parser = _build_parser()
    parsed = parser.parse_args(["deploy", "task.yaml", "--execute", "--step"])
    assert parsed.command == "deploy"
    assert parsed.step is True

    args = parser.parse_args(
        [
            "deploy",
            str(tmp_path / "task.yaml"),
            "--output",
            str(tmp_path / "out"),
            "--execute",
            "--step",
        ]
    )
    monkeypatch.setattr(
        deploy_cli,
        "run_deployment_agent",
        lambda *_a, **_kw: {
            "status": "PAUSED",
            "reason": "paused by operator (resume with --resume)",
            "usage": {"requests": 1, "total_tokens": 50, "input_tokens": 40, "output_tokens": 10},
            "components": [],
        },
    )
    assert deploy_cli.run_deployment_command(args) == 130
    out = capsys.readouterr().out
    assert "Resume: pheragent deploy" in out
    assert "--step --resume" in out


def test_task_environment_and_verify_checks_share_inputs_and_config_env(tmp_path: Path) -> None:
    from pheragent.deployment.interaction import task_environment
    from pheragent.deployment.task import DeploymentTask
    from pheragent.evaluation.replay import replay_runbook, verify_checks

    repo = tmp_path / "repo"
    repo.mkdir()
    task = DeploymentTask.model_validate(
        {
            "task": {
                "objective": "Verify parameterized check",
                "check": ['test "${host_port:-}" = "$EXPECTED_PORT"'],
            },
            "sources": {"repositories": [str(repo)]},
            "environment": {"type": "shell"},
            "inputs": {"host_port": {"value": "8088"}},
        }
    )

    # Default task input flows into task_environment and verify_checks.
    env, _, input_keys = task_environment(task, base_env={})
    assert env["host_port"] == "8088"
    assert input_keys == ("host_port",)

    staging_env = tmp_path / "staging.env"
    staging_env.write_text("host_port=9090\nEXPECTED_PORT=9090\n", encoding="utf-8")

    # config_env overrides task.inputs cleanly in both task_environment and verify_checks.
    override_env, _, _ = task_environment(task, config_env=staging_env, base_env={})
    assert override_env["host_port"] == "9090"
    assert verify_checks(task, tmp_path, config_env=staging_env).passed is True

    # replay_runbook passes config_env into both runbook.sh and post-replay verify_checks.
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    marker = tmp_path / "replayed-port.txt"
    runbook = run_dir / "runbook.sh"
    runbook.write_text(
        "\n".join(
            [
                "#!/bin/sh",
                "set -eu",
                'if [ -n "${1:-}" ] && [ -r "$1" ]; then . "$1"; fi',
                f'printf "%s" "${{host_port:-unset}}" > {marker}',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    runbook.chmod(0o755)
    outcome = replay_runbook(run_dir, task, config_env=staging_env)
    assert outcome.passed is True
    assert marker.read_text(encoding="utf-8") == "9090"


def test_structural_risk_avoids_label_and_heredoc_false_positives() -> None:
    from pheragent.deployment.runtime import classify_command
    from pheragent.deployment.task import DeploymentTask

    task = DeploymentTask.model_validate(
        {
            "task": {"objective": "Deploy OpenEMR"},
            "sources": {"repositories": ["."]},
            "environment": {"type": "shell"},
        }
    )

    # Docker Compose label containing "service" must NOT trigger host-level approval.
    assert (
        classify_command(
            [
                "sh",
                "-c",
                "set -eu; mysql_id=$(docker ps --filter 'label=com.docker.compose.service=mysql' "
                "--format '{{.ID}}'); docker exec \"$mysql_id\" mariadb -Nse 'SELECT 1'",
            ],
            task,
        )
        == "allowed"
    )
    # Heredoc YAML payload containing "!reset" must NOT trigger destructive approval.
    assert (
        classify_command(
            [
                "sh",
                "-c",
                "cat > docker-compose.local.yml <<'EOF'\nservices:\n  app:\n    ports: !reset\n"
                "      - '8088:80'\nEOF",
            ],
            task,
        )
        == "allowed"
    )

    # Real dangerous / boundary-crossing commands MUST still trigger high_risk_approval.
    assert classify_command(
        ["sh", "-c", "echo hi && sudo systemctl restart nginx"], task
    ).startswith("high_risk_approval: host-level change")
    assert classify_command(["sh", "-c", "service nginx restart"], task).startswith(
        "high_risk_approval: host-level change"
    )
    assert classify_command(["nohup", "rm", "-rf", "/tmp/demo"], task).startswith(
        "high_risk_approval: potentially destructive"
    )
    assert classify_command(["kubectl", "delete", "ns", "prod"], task).startswith(
        "high_risk_approval: potentially destructive"
    )
    assert classify_command(
        ["sh", "-c", "cat > /etc/nginx/app.conf <<'EOF'\nserver {}\nEOF"], task
    ).startswith("high_risk_approval: host-level change")
