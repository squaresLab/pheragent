"""Unit tests for Step 2.3 agent-agnostic compiler study runner."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

from pheragent.deployment.task import DeploymentTask
from pheragent.evaluation.replay import ReplayOutcome


def _load_module():
    path = Path(__file__).resolve().parents[1] / "scripts/eval_agent_agnostic_compiler.py"
    spec = importlib.util.spec_from_file_location("eval_agent_agnostic_compiler", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["eval_agent_agnostic_compiler"] = module
    spec.loader.exec_module(module)
    return module


def test_stage_trace_dir_strips_model_requests_and_normalizes_external_cmds(tmp_path: Path) -> None:
    mod = _load_module()
    src = tmp_path / "src"
    src.mkdir()
    (src / "sources.json").write_text('{"sources": []}\n', encoding="utf-8")
    (src / "workspace.diff").write_text("diff --git a/a b/a\n", encoding="utf-8")
    events = [
        {"sequence": 1, "event": "run_started", "model": "gpt-5.6-terra"},
        {"sequence": 2, "event": "sources_acquired", "sources": {"sources": []}},
        {"sequence": 3, "event": "model_request", "instructions": "secret-session-only"},
        {
            "sequence": 4,
            "event": "shell_result",
            "command": ["cd", "/tmp/run/workspace", "&&", "docker", "compose", "up", "-d"],
            "state_changing": True,
            "exit_code": 0,
        },
        {
            "sequence": 5,
            "event": "shell_result",
            "command": ["cd", "/tmp/run/workspace", "&&", "cat", "a", "|", "grep", "hello world"],
            "state_changing": True,
            "exit_code": 0,
        },
        {"sequence": 6, "event": "runbook_synthesized", "script": "old"},
    ]
    (src / "events.jsonl").write_text(
        "\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8"
    )
    task = DeploymentTask.model_validate(
        {
            "task": {"objective": "Demo", "check": ["true"]},
            "sources": {"repositories": ["demo"]},
            "environment": {"type": "shell"},
        }
    )

    work = tmp_path / "work"
    history = mod.stage_trace_dir(src, work, task)
    staged = history.events()
    assert [e["event"] for e in staged] == [
        "run_started",
        "sources_acquired",
        "shell_result",
        "shell_result",
    ]
    assert staged[2]["command"] == ["docker", "compose", "up", "-d"]
    assert staged[3]["command"] == ["sh", "-lc", "cat a | grep 'hello world'"]
    assert (work / "workspace.diff").is_file()
    assert (work / "sources.json").is_file()


def test_compile_and_eval_arm_repairs_and_resumes_from_cache(tmp_path: Path) -> None:
    mod = _load_module()
    task_dir = tmp_path / "task"
    task_dir.mkdir()
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    (src_dir / "events.jsonl").write_text(
        json.dumps({"sequence": 1, "event": "sources_acquired", "sources": {"sources": []}}) + "\n",
        encoding="utf-8",
    )
    task = DeploymentTask.model_validate(
        {
            "task": {"objective": "Demo", "check": ["true"]},
            "sources": {"repositories": ["demo"]},
            "environment": {"type": "shell"},
        }
    )

    synth_calls = 0
    repair_calls = 0
    replay_calls = 0

    def _fake_synth(output, history, _task, *, model):
        nonlocal synth_calls
        synth_calls += 1
        (output / "config.env.example").write_text("APP_PORT=8080\n", encoding="utf-8")
        history.append(
            "runbook_synthesized",
            model=model,
            usage={"input_tokens": 100, "output_tokens": 50, "total_tokens": 150, "requests": 1},
        )
        return "#!/bin/sh\n# Deployment steps (synthesized from verified run)\necho v1\n"

    def _fake_repair(output, history, _task, *, model, current_script, error):
        nonlocal repair_calls
        repair_calls += 1
        assert "not ready" in error
        history.append(
            "runbook_repaired",
            model=model,
            usage={"input_tokens": 120, "output_tokens": 60, "total_tokens": 180, "requests": 1},
        )
        return (
            "#!/bin/sh\n# Deployment steps (synthesized from verified run)\n"
            "ensure_secret APP_SECRET\necho v2\n"
        )

    def _fake_replay(_work_dir, _task, **_kw):
        nonlocal replay_calls
        replay_calls += 1
        if replay_calls == 1:
            return ReplayOutcome(passed=False, exit_code=1, duration_seconds=5.0, error="not ready")
        return ReplayOutcome(passed=True, exit_code=0, duration_seconds=6.5, error=None)

    work = tmp_path / "out" / "demo" / "mini-swe-trace"
    res = mod.compile_and_eval_arm(
        task=task,
        task_dir=task_dir,
        source_dir=src_dir,
        work_dir=work,
        model="gpt-5.6-terra",
        max_repairs=2,
        timeout=30,
        synth_fn=_fake_synth,
        repair_fn=_fake_repair,
        replay_fn=_fake_replay,
    )
    assert res["first_pass_replay_pass"] is False
    assert res["final_replay_pass"] is True
    assert res["repairs_used"] == 1
    assert res["uses_ensure_secret"] is True
    assert res["secret_leaks"] == 0
    assert res["compile_usage"]["total_tokens"] == 330
    assert synth_calls == 1
    assert repair_calls == 1
    assert replay_calls == 2

    # Second call with same work_dir must return cached arm-result.json without calling LLM/replay.
    cached = mod.compile_and_eval_arm(
        task=task,
        task_dir=task_dir,
        source_dir=src_dir,
        work_dir=work,
        model="gpt-5.6-terra",
        max_repairs=2,
        timeout=30,
        synth_fn=_fake_synth,
        repair_fn=_fake_repair,
        replay_fn=_fake_replay,
    )
    assert cached == res
    assert synth_calls == 1
    assert repair_calls == 1
    assert replay_calls == 2
