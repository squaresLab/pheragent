"""Tests for the self-contained HTML trajectory viewer."""

from __future__ import annotations

import json
from pathlib import Path

from pheragent.evaluation.__main__ import main as eval_main
from pheragent.evaluation.viewer import build_viewer, load_trajectory


def _write_sample_run(run_dir: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    events = [
        {
            "sequence": 1,
            "event": "run_started",
            "model": "gpt-5.6-terra",
            "timestamp": "2026-11-25",
        },
        {
            "sequence": 2,
            "iteration": 1,
            "event": "model_request",
            "instructions": "You are a senior DevOps engineer.",
            "payload": {"task": {"objective": "Deploy demo"}, "recent_history": []},
        },
        {
            "sequence": 3,
            "iteration": 1,
            "event": "decision",
            "value": {
                "action": "shell",
                "reason": "Read README",
                "command": ["sed", "-n", "1,120p", "README.md"],
            },
            "usage": {"total_tokens": 500},
        },
        {
            "sequence": 3,
            "iteration": 1,
            "event": "shell_result",
            "command": ["sed", "-n", "1,120p", "README.md"],
            "working_directory": ".",
            "state_changing": False,
            "exit_code": 0,
            "result": {
                "status": "succeeded",
                "execution": {
                    "exit_code": 0,
                    "duration_seconds": 0.1,
                    "stdout": "</script><script>alert(1)</script>\n" + "x" * 1500,
                    "stderr": "",
                    "output_characters": 1540,
                    "output_truncated": False,
                    "output_log": "actions/0001.log",
                },
            },
        },
        {
            "sequence": 4,
            "iteration": 2,
            "event": "decision",
            "value": {
                "action": "shell",
                "reason": "Re-read README",
                "command": ["sed", "-n", "1,120p", "README.md"],
            },
            "usage": {"total_tokens": 400},
        },
        {
            "sequence": 5,
            "iteration": 2,
            "event": "shell_result",
            "command": ["sed", "-n", "1,120p", "README.md"],
            "working_directory": ".",
            "state_changing": False,
            "exit_code": 1,
            "result": {
                "status": "command_failed",
                "execution": {
                    "exit_code": 1,
                    "duration_seconds": 0.2,
                    "stdout": "",
                    "stderr": "file not found",
                    "output_characters": 14,
                    "output_truncated": False,
                },
            },
        },
        {
            "sequence": 6,
            "iteration": 3,
            "event": "decision",
            "value": {"action": "finish", "reason": "Done"},
            "usage": {"total_tokens": 100},
        },
    ]
    (run_dir / "events.jsonl").write_text(
        "\n".join(json.dumps(item) for item in events) + "\n", encoding="utf-8"
    )
    (run_dir / "eval-metrics.json").write_text(
        json.dumps({"status": "SUCCESS", "check_pass": True, "runbook_replay_pass": True}),
        encoding="utf-8",
    )
    (run_dir / "plan.md").write_text("- [x] Deploy app\n", encoding="utf-8")
    (run_dir / "runbook.sh").write_text("#!/bin/sh\necho ok\n", encoding="utf-8")


def test_load_trajectory_tracks_doc_reads_truncations_and_duplicates(tmp_path: Path) -> None:
    run_dir = tmp_path / "suite-a" / "base__demo__t1"
    _write_sample_run(run_dir)

    data = load_trajectory(run_dir, root=tmp_path)
    assert data["task"] == "demo"
    assert data["trial"] == "t1"
    assert data["variant"] == "base"
    assert data["doc_read_turns"] == 2
    assert data["doc_read_tokens"] == 900
    assert data["truncated_turns"] == 1
    assert data["duplicate_turns"] == 1
    assert data["total_tokens"] == 1000
    assert data["plan"] == "- [x] Deploy app\n"
    assert data["instructions"] == "You are a senior DevOps engineer."
    assert len(data["steps"]) == 3
    assert data["steps"][0]["payload"] == {
        "task": {"objective": "Deploy demo"},
        "recent_history": [],
    }
    assert data["steps"][0]["context_budget"]["instructions"] > 0
    assert data["steps"][0]["context_budget"]["task"] > 0
    assert data["steps"][0]["context_budget"]["total"] >= data["steps"][0]["context_budget"]["task"]
    assert data["steps"][0]["doc_read"] is True
    assert data["steps"][0]["truncated"] is True
    assert data["steps"][1]["duplicate"] is True
    assert data["steps"][1]["ok"] is False


def test_build_viewer_escapes_script_tags_and_cli_runs(tmp_path: Path, capsys) -> None:
    run_dir = tmp_path / "suite-a" / "base__demo__t1"
    _write_sample_run(run_dir)

    out_html = tmp_path / "out.html"
    written, count = build_viewer(tmp_path, out_html)
    assert written == out_html.resolve()
    assert count == 1
    html = out_html.read_text(encoding="utf-8")
    assert "__PHERAGENT_RUNS_JSON__" not in html
    assert "</script><script>" not in html
    assert "<\\/script>" in html
    assert 'class="suite-section"' in html
    assert 'id="toggleAllSuites"' in html

    rc = eval_main(["view", str(tmp_path), "--output", str(tmp_path / "cli.html")])
    assert rc == 0
    assert (tmp_path / "cli.html").is_file()
    assert "wrote viewer for 1 run(s)" in capsys.readouterr().out
