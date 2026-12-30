"""Tests for the calm, stderr-only CLI console."""

from __future__ import annotations

import io
import re
import time
from pathlib import Path

import pytest

from pheragent.deployment.console import Console, format_duration
from pheragent.deployment.task import Decision
from pheragent.evaluation.runner import run_suite

_ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


class _FakeTTY(io.StringIO):
    def isatty(self) -> bool:
        return True


def test_format_duration() -> None:
    assert format_duration(0.4) == "0.4s"
    assert format_duration(9.9) == "9.9s"
    assert format_duration(42.3) == "42s"
    assert format_duration(125.0) == "2m 05s"
    assert format_duration(3720.0) == "1h 02m"


def test_non_tty_and_no_color_emit_no_ansi(monkeypatch: pytest.MonkeyPatch) -> None:
    buf = io.StringIO()
    c = Console(stream=buf, width=80)
    c.header("Suite: demo", "gpt-5.6-terra · 1 task")
    c.step(1, 20, "shell", "Check pods", ok=True, duration=0.5)
    c.notice("warn", "Retrying", hint="Check network")
    c.summary("SUCCESS", {"cycles": "1/20", "time": "0.5s"})
    out = buf.getvalue()
    assert "\x1b" not in out
    assert "✓" in out
    assert "▲" in out

    monkeypatch.setenv("NO_COLOR", "1")
    tty = _FakeTTY()
    c_tty = Console(stream=tty, width=80)
    c_tty.header("Suite: demo", "subtitle")
    c_tty.step(1, 20, "shell", "Check pods", ok=False, detail="exit 1")
    c_tty.notice("error", "Stopped", hint="Top up")
    c_tty.summary("FAILED", {"cycles": "1/20"})
    assert "\x1b" not in tty.getvalue()


def test_tty_spinner_clamps_long_lines_and_clears_on_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.delenv("PHERAGENT_NO_SPINNER", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")

    tty = _FakeTTY()
    c = Console(stream=tty, tick_seconds=0.01, width=60)
    long_label = "Running: kubectl -n openspp-prod get pods " + "x" * 120
    with c.phase(long_label) as phase:
        phase.update("\x1b[31mdownloading\x1b[0m layer " + "y" * 100)
        time.sleep(0.05)

    raw = tty.getvalue()
    assert raw.endswith("\r\x1b[K")
    frames = [frame for frame in raw.split("\r") if frame and frame != "\x1b[K"]
    assert frames
    for frame in frames:
        visible = _ANSI_RE.sub("", frame)
        assert len(visible) <= 58
        assert "…" in visible
        assert "\x1b[31m" not in frame


def test_phase_cleans_up_spinner_on_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PHERAGENT_NO_SPINNER", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    tty = _FakeTTY()
    c = Console(stream=tty, tick_seconds=0.01, width=80)
    def _boom() -> None:
        with c.phase("Thinking"):
            time.sleep(0.03)
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        _boom()
    assert tty.getvalue().endswith("\r\x1b[K")


def test_non_tty_heartbeat_fires_without_ansi() -> None:
    buf = io.StringIO()
    c = Console(stream=buf, heartbeat_seconds=0.03, width=80)
    with c.phase("Running: docker compose up") as phase:
        phase.update("pulling postgres image")
        time.sleep(0.08)
    out = buf.getvalue()
    assert "\x1b" not in out
    assert "... Running: docker compose up · pulling postgres image (" in out


def test_step_progressive_disclosure() -> None:
    buf = io.StringIO()
    c = Console(stream=buf, width=100)
    c.step(1, 30, "shell", "Install app", ok=True, duration=1.2, detail="hidden", log_path="a.log")
    assert "hidden" not in buf.getvalue()
    assert "a.log" not in buf.getvalue()
    assert "[ 1/30] ✓ shell   Install app (1.2s)" in buf.getvalue()

    buf2 = io.StringIO()
    c2 = Console(stream=buf2, width=100)
    lines = "\n".join(f"line-{i}" for i in range(1, 11))
    c2.step(
        2,
        30,
        "shell",
        "Start server",
        ok=False,
        meta="exit 1",
        duration=2.0,
        detail=lines,
        log_path="actions/0002.log",
    )
    out2 = buf2.getvalue()
    assert "[ 2/30] ✗ shell   Start server (exit 1 · 2.0s)" in out2
    assert "line-4" not in out2
    assert "line-5" in out2
    assert "line-10" in out2
    assert "log: actions/0002.log" in out2


def test_run_suite_keeps_stdout_pure_and_writes_ui_to_stderr(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    task_dir = tmp_path / "demo-task"
    repo_dir = task_dir / "app"
    repo_dir.mkdir(parents=True)
    (repo_dir / "install.sh").write_text("#!/bin/sh\necho installed\n", encoding="utf-8")
    (task_dir / "task.yaml").write_text(
        "task:\n  objective: Deploy app\n  check: ['true']\n"
        "sources:\n  repositories: ['app']\nenvironment:\n  type: shell\n",
        encoding="utf-8",
    )
    suite_file = tmp_path / "suite.yaml"
    suite_file.write_text(
        f"name: stdout-purity\ntrials: 1\nreplay: false\nsandbox: false\n"
        f"tasks:\n  - name: app\n    task: {task_dir / 'task.yaml'}\n"
        f"variants:\n  base: [recent_history:5]\n",
        encoding="utf-8",
    )

    def decide(payload: dict, iteration: int):
        if iteration == 1:
            return (
                Decision(action="shell", reason="Run installer", command=["sh", "app/install.sh"]),
                {"total_tokens": 100},
            )
        seq = payload["recent_history"][-1]["result"]["event_sequence"]
        return (
            Decision(
                action="finish",
                reason="Installed cleanly",
                deployed=True,
                verification_events=[seq],
            ),
            {"total_tokens": 50},
        )

    run_suite(suite_file, tmp_path / "out", decide=decide, sandbox=False)
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Suite: stdout-purity" in captured.err
    assert "Run installer" in captured.err
    assert "VERIFIED PASS" in captured.err


def test_batched_shell_turn_prints_reason_once_with_command_substeps(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from pheragent.deployment.agent import run_deployment_agent
    from pheragent.deployment.history import RunHistory

    repo = tmp_path / "app"
    repo.mkdir()
    (repo / "README.md").write_text("demo\n", encoding="utf-8")
    task_file = tmp_path / "task.yaml"
    task_file.write_text(
        f"task:\n  objective: Inspect repo\nsources:\n  repositories: [{repo}]\n"
        "environment:\n  type: shell\nbudgets:\n  max_cycles: 4\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "run"

    def decide(_payload: dict, iteration: int):
        if iteration == 1:
            return (
                Decision(
                    action="shell",
                    reason="Inspect workspace and README",
                    commands=[["ls"], ["cat", "app/README.md"]],
                ),
                {"total_tokens": 20},
            )
        ok_seq = [
            e["sequence"]
            for e in RunHistory(out_dir).events()
            if e["event"] == "shell_result" and e.get("exit_code") == 0
        ][-1]
        return (
            Decision(action="finish", reason="Done", deployed=True, verification_events=[ok_seq]),
            {"total_tokens": 10},
        )

    report = run_deployment_agent(task_file, out_dir, execute=True, decide=decide)
    assert report["status"] == "SUCCESS"
    err = capsys.readouterr().err
    assert err.count("Inspect workspace and README") == 1
    assert "● shell   Inspect workspace and README" in err
    assert "✓ $ ls" in err
    assert "✓ $ cat app/README.md" in err
