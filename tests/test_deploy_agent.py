from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
from contextlib import suppress
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from pheragent.deployment.agent import run_deployment_agent
from pheragent.deployment.components import resolve_components
from pheragent.deployment.llm import LLMClient, LLMError
from pheragent.deployment.runtime import _stream_command, classify_command, execute_command
from pheragent.deployment.sources import SourceWorkspace, _source_names
from pheragent.deployment.task import Decision, DeploymentTask


def _task(
    path: Path, source: Path, *, max_cycles: int = 6, check: list[str] | None = None
) -> None:
    if source.is_dir() and not (source / "README.md").exists():
        (source / "README.md").write_text("Deploy the sample application.\n")
    path.write_text(
        yaml.safe_dump(
            {
                "task": {
                    "objective": "Deploy the sample application",
                    **({"check": check} if check else {}),
                },
                "sources": {"repositories": [str(source)]},
                "environment": {"type": "shell"},
                "budgets": {"max_cycles": max_cycles, "max_runtime_minutes": 2},
            }
        )
    )


def _legacy_components():
    return resolve_components(["plan", "recent_history:10", "repeat_guard:3", "budget"])


def _decision(action: str, reason: str, **values) -> Decision:
    return Decision.model_validate({"action": action, "reason": reason, **values})


def test_plan_update_is_not_a_decision_field() -> None:
    assert "plan_update" not in Decision.model_fields
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        _decision("finish", "done", plan_update="- [x] Deploy")


def test_finish_decision_schema_rejects_removed_record_action_and_fields() -> None:
    decision = _decision("finish", "budget exhausted", deployed=False)
    assert decision.action == "finish"
    assert decision.deployed is False

    with pytest.raises(ValueError, match="Input should be"):
        _decision("record", "component blocked", deployed=False)

    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        _decision("finish", "deployed", deployed=True, component="app")

    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        _decision("finish", "deployed", deployed=True, evidence_events=[1])


def test_llm_client_retries_a_malformed_parsed_response(monkeypatch) -> None:
    expected = _decision("finish", "deployment complete")
    attempts = 0
    recorded_attempts = []

    def fake_completion(**request):
        nonlocal attempts
        attempts += 1
        assert request["response_format"] == {"type": "json_object"}
        assert request["drop_params"] is True
        if attempts == 1:
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="{not valid json"))],
                usage={"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
            )
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=f"```json\n{expected.model_dump_json()}\n```")
                )
            ],
            usage={"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        )

    monkeypatch.setattr(
        "pheragent.deployment.llm._litellm",
        lambda: SimpleNamespace(completion=fake_completion),
    )
    decision, usage = LLMClient().complete(
        Decision, instructions="decide", payload={}, on_attempt=recorded_attempts.append
    )

    assert decision == expected
    assert attempts == 2
    assert usage["requests"] == 2
    assert usage["input_tokens"] == 5
    assert usage["output_tokens"] == 3
    assert usage["total_tokens"] == 8
    assert [item["status"] for item in recorded_attempts] == ["failed", "succeeded"]


def test_llm_client_routes_custom_base_url_and_provider_credentials(monkeypatch) -> None:
    import os

    from pheragent.deployment.llm import check_credentials

    seen: list[dict] = []
    expected = _decision("finish", "ok")

    def fake_completion(**request):
        seen.append(request)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=expected.model_dump_json()))],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=4, total_tokens=14),
        )

    def fake_validate(model_name: str) -> dict:
        if model_name.startswith("anthropic/") and not os.getenv("ANTHROPIC_API_KEY"):
            return {"keys_in_environment": False, "missing_keys": ["ANTHROPIC_API_KEY"]}
        return {"keys_in_environment": True, "missing_keys": []}

    monkeypatch.setattr(
        "pheragent.deployment.llm._litellm",
        lambda: SimpleNamespace(completion=fake_completion, validate_environment=fake_validate),
    )
    monkeypatch.setenv("OPENAI_BASE_URL", "https://proxy.example/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    check_credentials("gpt-5.6-terra")
    LLMClient(model="gpt-5.6-terra").complete(Decision, instructions="sys", payload={"a": 1})
    assert seen[-1]["model"] == "openai/gpt-5.6-terra"
    assert seen[-1]["api_base"] == "https://proxy.example/v1"

    LLMClient(model="anthropic/claude-sonnet-4-5").complete(
        Decision, instructions="sys", payload={"a": 1}
    )
    assert seen[-1]["model"] == "anthropic/claude-sonnet-4-5"
    assert "api_base" not in seen[-1]

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        check_credentials("anthropic/claude-sonnet-4-5")


def test_failed_model_call_is_recorded_with_its_input_and_usage(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    task = tmp_path / "task.yaml"
    output = tmp_path / "run"
    _task(task, source, max_cycles=1)

    def fail(_payload, _iteration):
        raise LLMError(
            "invalid structured response",
            status="invalid_response",
            response='{"action":"finish","password":"private-value"}',
            usage={"requests": 2, "input_tokens": 20},
        )

    report = run_deployment_agent(task, output, decide=fail)
    events = [json.loads(line) for line in (output / "events.jsonl").read_text().splitlines()]

    assert report["status"] == "FAILED"
    assert report["usage"] == {"requests": 2, "input_tokens": 20}
    request = next(event for event in events if event["event"] == "model_request")
    assert request["payload"]["task"]["objective"] == "Deploy the sample application"
    assert "You are a senior DevOps engineer" in request["instructions"]
    error = next(event for event in events if event["event"] == "model_error")
    assert error["response"] == '{"action":"finish","password":"[REDACTED]"}'


def test_shell_can_edit_the_plan_and_the_change_is_recorded(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "install.sh").write_text("#!/bin/sh\ntouch ready\n")
    (source / "install.sh").chmod(0o755)
    task = tmp_path / "task.yaml"
    output = tmp_path / "run"
    _task(task, source, max_cycles=6)

    plan = "# Deployment plan\n- [ ] Deploy sample\n- [ ] Verify sample\n"
    deployed_plan = plan.replace("[ ] Deploy", "[x] Deploy")
    verified_plan = deployed_plan.replace("[ ] Verify", "[x] Verify")

    def decide(payload, iteration):
        if iteration == 1:
            return _decision(
                "shell",
                "start plan",
                command=[
                    "python3",
                    "-c",
                    (
                        "from pathlib import Path; import sys; "
                        "Path(sys.argv[1]).write_text(sys.argv[2])"
                    ),
                    payload["plan"]["path"],
                    plan,
                ],
            ), {}
        if iteration == 2:
            assert payload["plan"]["content"] == plan
            return _decision(
                "shell", "deploy sample", command=["./install.sh"], working_directory="source"
            ), {}
        if iteration == 3:
            assert payload["plan"]["content"] == plan
            return _decision(
                "shell",
                "check off deployment",
                command=[
                    "sed",
                    "-i",
                    "s/\\[ \\] Deploy sample/[x] Deploy sample/",
                    payload["plan"]["path"],
                ],
                working_directory="source",
            ), {}
        if iteration == 4:
            assert payload["plan"]["content"] == deployed_plan
            return _decision(
                "shell",
                "verify sample",
                command=["test", "-f", "ready"],
                working_directory="source",
            ), {}
        if iteration == 5:
            assert payload["recent_history"][-1]["result"]["execution"]["exit_code"] == 0
            return _decision(
                "shell",
                "check off verification",
                command=[
                    "sed",
                    "-i",
                    "s/\\[ \\] Verify sample/[x] Verify sample/",
                    payload["plan"]["path"],
                ],
                working_directory="source",
            ), {}
        assert payload["plan"]["content"] == verified_plan
        return _decision("finish", "plan updated"), {}

    run_deployment_agent(
        task, output, execute=True, decide=decide, harness_components=_legacy_components()
    )
    events = [json.loads(line) for line in (output / "events.jsonl").read_text().splitlines()]
    assert [
        (event["source"], event["content"]) for event in events if event["event"] == "plan_updated"
    ] == [
        ("shell", plan),
        ("shell", deployed_plan),
        ("shell", verified_plan),
    ]
    assert [event["event"] for event in events].count("shell_result") == 5
    assert (output / "plan.md").read_text() == verified_plan


def test_approval_and_command_start_are_reported_before_execution(
    tmp_path: Path, monkeypatch
) -> None:
    workspace = tmp_path / "workspace"
    source = workspace / "source"
    source.mkdir(parents=True)
    (source / "marker").touch()
    task = DeploymentTask.model_validate(
        {
            "task": {"objective": "Remove the test marker"},
            "sources": {"repositories": ["source"]},
            "environment": {"type": "shell"},
        }
    )
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr("builtins.input", lambda: "approve")
    events = []

    result = execute_command(
        _decision("shell", "remove marker", command=["rm", "marker"], working_directory="source"),
        task,
        SourceWorkspace(()),
        workspace,
        enabled=True,
        timeout=5,
        log_path=tmp_path / "action.log",
        on_event=lambda event, _data: events.append(event),
    )

    assert result["status"] == "succeeded"
    assert not (source / "marker").exists()
    assert events == [
        "policy_decision",
        "approval_requested",
        "approval_answered",
        "command_started",
    ]


def test_auto_approve_env_bypasses_interactive_prompt(tmp_path: Path, monkeypatch) -> None:
    workspace = tmp_path / "workspace"
    source = workspace / "source"
    source.mkdir(parents=True)
    (source / "marker").touch()
    task = DeploymentTask.model_validate(
        {
            "task": {"objective": "Remove the test marker"},
            "sources": {"repositories": ["source"]},
            "environment": {"type": "shell"},
        }
    )
    monkeypatch.setenv("PHERAGENT_AUTO_APPROVE", "true")
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: False))
    monkeypatch.setattr("builtins.input", lambda: (_ for _ in ()).throw(AssertionError("prompted")))
    events = []

    result = execute_command(
        _decision("shell", "remove marker", command=["rm", "marker"], working_directory="source"),
        task,
        SourceWorkspace(()),
        workspace,
        enabled=True,
        timeout=5,
        log_path=tmp_path / "action.log",
        on_event=lambda event, data: events.append((event, data)),
    )

    assert result["status"] == "succeeded"
    assert not (source / "marker").exists()
    assert [event for event, _data in events] == [
        "policy_decision",
        "approval_requested",
        "approval_answered",
        "command_started",
    ]
    answered = dict(events)["approval_answered"]
    assert answered == {"approved": True, "command": ["rm", "marker"], "auto": True}


def test_sources_use_repository_names_and_owners_only_for_clashes(tmp_path: Path) -> None:
    assert _source_names(
        ["https://github.com/open-telemetry/opentelemetry-demo.git"], tmp_path
    ) == ["opentelemetry-demo"]
    assert _source_names(
        ["https://github.com/first/deploy.git", "https://github.com/second/deploy.git"],
        tmp_path,
    ) == ["first/deploy", "second/deploy"]
    assert _source_names(["."], tmp_path) == [tmp_path.name]


def test_source_workspace_exposes_files_without_preloading_them(tmp_path: Path) -> None:
    source = tmp_path / "demo"
    (source / "docs").mkdir(parents=True)
    (source / "README.md").write_text("Start with [deployment](docs/install.md).")
    (source / "docs/install.md").write_text("Run make start.")
    workspace = SourceWorkspace((SimpleNamespace(id="demo"),))

    assert workspace.working_directory("demo/docs", tmp_path) == source / "docs"


def test_source_workspace_rejects_paths_outside_it(tmp_path: Path) -> None:
    source = tmp_path / "demo"
    source.mkdir()
    workspace = SourceWorkspace((SimpleNamespace(id="demo"),))

    with pytest.raises(ValueError, match="escapes"):
        workspace.working_directory("../outside", tmp_path)


def test_long_command_output_shows_omitted_part_and_keeps_full_log(tmp_path: Path) -> None:
    task = DeploymentTask.model_validate(
        {
            "task": {"objective": "Inspect a file"},
            "sources": {"repositories": ["."]},
            "environment": {"type": "shell"},
        }
    )
    result = _stream_command(
        [sys.executable, "-c", "print('HEAD'); print('x' * 200); print('TAIL')"],
        task,
        cwd=tmp_path,
        timeout=5,
        log_path=tmp_path / "output.log",
        output_limit=100,
    )

    assert result["output_truncated"] is True
    assert result["output_lines"] == 3
    assert result["stdout"].startswith("HEAD")
    assert f"full output: {tmp_path / 'output.log'}" in result["stdout"]
    assert result["stdout"].endswith("TAIL\n")
    assert "x" * 200 in (tmp_path / "output.log").read_text()
    assert (
        result["output_sha256"]
        == hashlib.sha256((tmp_path / "output.log").read_bytes()).hexdigest()
    )


def test_stream_command_does_not_hang_when_background_child_keeps_stdout_open(
    tmp_path: Path,
) -> None:
    task = DeploymentTask.model_validate(
        {
            "task": {"objective": "Start detached daemon"},
            "sources": {"repositories": ["."]},
            "environment": {"type": "shell"},
        }
    )
    # Parent prints and exits immediately while a background child holds stdout open.
    script = (
        "import subprocess, sys; "
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'], "
        "close_fds=False, start_new_session=True); "
        "print(f'started:{p.pid}', flush=True)"
    )
    result = _stream_command(
        [sys.executable, "-c", script],
        task,
        cwd=tmp_path,
        timeout=10,
        log_path=tmp_path / "daemon.log",
    )
    # Clean up the background test process regardless of assertion outcome.
    pid = int(result["stdout"].strip().split("started:")[-1])
    try:
        assert result["exit_code"] == 0
        assert result["timed_out"] is False
        assert result["duration_seconds"] < 3.0
    finally:
        with suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)


def test_first_decision_can_read_a_large_source_file_in_preview(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "README.md").write_text("start here\n" + "x" * 20_000 + "\n")
    task = tmp_path / "task.yaml"
    output = tmp_path / "run"
    _task(task, source, max_cycles=3)

    def decide(payload, iteration):
        if iteration == 1:
            assert "overview" not in payload
            assert payload["task"]["sources"] == ["source"]
            return _decision(
                "shell",
                "read source",
                command=["sed", "-n", "1,2p", "README.md"],
                working_directory="source",
            ), {}
        feedback = payload["recent_history"][-1]["result"]
        assert feedback["execution"]["output_truncated"] is True
        assert feedback["state_changing"] is False
        return _decision("finish", "source inspected"), {}

    report = run_deployment_agent(task, output, decide=decide)
    assert report["status"] == "FAILED"
    assert (output / "actions/0001.log").read_text().startswith("start here")


def test_preview_does_not_run_a_change(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    task = tmp_path / "task.yaml"
    output = tmp_path / "run"
    _task(task, source, max_cycles=2)

    def decide(payload, iteration):
        if iteration == 1:
            return _decision(
                "shell", "create marker", command=["touch", "marker"], working_directory="source"
            ), {}
        assert payload["recent_history"][-1]["result"]["status"] == "dry_run"
        return _decision("finish", "preview complete"), {}

    run_deployment_agent(task, output, decide=decide)
    assert not (output / "workspace/source/marker").exists()


def test_agent_deploys_verifies_and_records_a_component(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "install.sh").write_text("#!/bin/sh\ntouch ready\n")
    (source / "install.sh").chmod(0o755)
    task = tmp_path / "task.yaml"
    output = tmp_path / "run"
    _task(task, source, max_cycles=3)

    def decide(payload, iteration):
        if iteration == 1:
            assert payload["task"]["objective"] == "Deploy the sample application"
            assert payload["task"]["sources"] == ["source"]
            assert "overview" not in payload
            assert payload["plan"]["content"] == ""
            return _decision(
                "shell",
                "run the documented installer",
                command=["./install.sh"],
                working_directory="source",
            ), {"requests": 1}
        if iteration == 2:
            assert payload["plan"]["content"] == ""
            return _decision(
                "shell",
                "verify the installed artifact",
                command=["test", "-f", "ready"],
                working_directory="source",
            ), {"requests": 1}
        assert "Final request" in payload["finalization"]
        assert payload["plan"]["content"] == ""
        check_seq = payload["recent_history"][-1]["result"]["event_sequence"]
        return _decision(
            "finish",
            "the sample application is deployed",
            deployed=True,
            verification_events=[check_seq],
        ), {"requests": 1}

    report = run_deployment_agent(
        task, output, execute=True, decide=decide, harness_components=_legacy_components()
    )

    assert report["status"] == "SUCCESS"
    assert "mutating_actions" not in report
    assert report["components"][0]["deployed"] is True
    assert (output / "workspace/source/ready").is_file()
    assert "./install.sh" in (output / "runbook.sh").read_text()
    assert "test -f ready" in (output / "runbook.sh").read_text()
    assert "INCOMPLETE" not in (output / "runbook.sh").read_text()
    events = [json.loads(line) for line in (output / "events.jsonl").read_text().splitlines()]
    assert [event["event"] for event in events].count("overview_created") == 0
    assert [event["event"] for event in events].count("plan_updated") == 0
    assert (output / "plan.md").read_text() == ""
    assert not (output / "run_notes.md").exists()
    assert not (output / "overview.md").exists()


def test_runbook_replays_a_recorded_repair_from_clean_sources(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "install.sh").write_text("#!/bin/sh\nexit 1\n")
    (source / "install.sh").chmod(0o755)
    task = tmp_path / "task.yaml"
    output = tmp_path / "run"
    _task(task, source, max_cycles=6)
    evidence: list[int] = []

    def decide(payload, iteration):
        if iteration == 1:
            return _decision(
                "shell", "try the installer", command=["./install.sh"], working_directory="source"
            ), {}
        if iteration == 2:
            assert payload["recent_history"][-1]["result"]["execution"]["exit_code"] == 1
            return _decision(
                "shell",
                "repair the installer",
                command=["sed", "-i", "s/exit 1/touch ready/", "install.sh"],
                working_directory="source",
            ), {}
        if iteration == 3:
            evidence.append(payload["recent_history"][-1]["result"]["event_sequence"])
            return _decision(
                "shell",
                "install after repair",
                command=["./install.sh"],
                working_directory="source",
            ), {}
        if iteration == 4:
            evidence.append(payload["recent_history"][-1]["result"]["event_sequence"])
            return _decision(
                "shell",
                "verify installation",
                command=["test", "-f", "ready"],
                working_directory="source",
            ), {}
        check_seq = payload["recent_history"][-1]["result"]["event_sequence"]
        return _decision(
            "finish",
            "application is ready",
            deployed=True,
            verification_events=[check_seq],
        ), {}

    report = run_deployment_agent(
        task, output, execute=True, decide=decide, harness_components=_legacy_components()
    )
    assert report["status"] == "SUCCESS"
    runbook = (output / "runbook.sh").read_text()
    assert runbook.index("sed -i") < runbook.index("./install.sh") < runbook.index("test -f ready")
    assert "INCOMPLETE" not in runbook
    assert str(output) not in runbook

    replay = tmp_path / "replay"
    (replay / "workspace").mkdir(parents=True)
    shutil.copytree(source, replay / "workspace/source")
    shutil.copy2(output / "runbook.sh", replay / "runbook.sh")
    result = subprocess.run(["sh", str(replay / "runbook.sh")], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert (replay / "workspace/source/ready").is_file()


def test_agent_resumes_from_plan_and_recent_history(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "install.sh").write_text("#!/bin/sh\ntouch ready\n")
    (source / "install.sh").chmod(0o755)
    task = tmp_path / "task.yaml"
    output = tmp_path / "run"
    _task(task, source, max_cycles=1)

    first = run_deployment_agent(
        task,
        output,
        execute=True,
        harness_components=_legacy_components(),
        decide=lambda _payload, _iteration: (
            _decision(
                "shell",
                "write plan",
                command=[
                    "python3",
                    "-c",
                    (
                        "from pathlib import Path; import sys; "
                        "Path(sys.argv[1]).write_text("
                        "'# Deploy sample\\n- [ ] Verify sample after source/install.sh\\n')"
                    ),
                    _payload["plan"]["path"],
                ],
                working_directory="source",
            ),
            {},
        ),
    )
    assert first["status"] == "BUDGET_EXHAUSTED"
    (output / "plan.md").write_text("unrecorded edit")

    _task(task, source, max_cycles=5)
    evidence: list[int] = []

    def resume(payload, iteration):
        assert "Verify sample" in payload["plan"]["content"]
        if iteration == 2:
            assert "latest_feedback" not in payload
            return _decision(
                "shell", "install sample", command=["./install.sh"], working_directory="source"
            ), {}
        if iteration == 3:
            evidence.append(payload["recent_history"][-1]["result"]["event_sequence"])
            return _decision(
                "shell",
                "verify sample",
                command=["test", "-f", "ready"],
                working_directory="source",
            ), {}
        check_seq = payload["recent_history"][-1]["result"]["event_sequence"]
        return _decision(
            "finish",
            "sample is deployed",
            deployed=True,
            verification_events=[check_seq],
        ), {}

    report = run_deployment_agent(
        task,
        output,
        execute=True,
        resume=True,
        decide=resume,
        harness_components=_legacy_components(),
    )

    assert report["status"] == "SUCCESS"
    assert report["cycles"] == 4
    assert len((output / "events.jsonl").read_text().splitlines()) > 1


def test_repeat_detection_uses_command_result_not_reason(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    task = tmp_path / "task.yaml"
    output = tmp_path / "run"
    _task(task, source, max_cycles=4)
    seen_repeat_limit = False

    def decide(payload, iteration):
        nonlocal seen_repeat_limit
        if iteration == 4:
            seen_repeat_limit = "repeat_limit" in payload["recent_history"][-1]["result"]
            return _decision("finish", "no deployment outcome was found"), {}
        return _decision(
            "shell",
            f"wording {iteration}",
            command=["test", "-f", "missing"],
            working_directory="source",
        ), {}

    run_deployment_agent(
        task, output, execute=True, decide=decide, harness_components=_legacy_components()
    )
    assert seen_repeat_limit


def test_agent_can_enter_a_directory_created_in_its_workspace(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    task = tmp_path / "task.yaml"
    output = tmp_path / "run"
    _task(task, source, max_cycles=5)
    decisions = iter(
        [
            _decision(
                "shell",
                "create generated workspace",
                command=["mkdir", "generated"],
                working_directory="source",
            ),
            _decision(
                "shell",
                "inspect generated workspace",
                command=["pwd"],
                working_directory="source/generated",
            ),
            _decision("finish", "workspace behavior verified"),
        ]
    )

    report = run_deployment_agent(
        task,
        output,
        execute=True,
        decide=lambda _payload, _iteration: (next(decisions), {}),
    )

    assert report["latest_feedback"]["status"] == "succeeded"
    assert report["latest_feedback"]["execution"]["stdout"].rstrip().endswith("generated")


def test_command_without_working_directory_runs_at_workspace_root(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    task = tmp_path / "task.yaml"
    output = tmp_path / "run"
    _task(task, source, max_cycles=4)
    decisions = iter(
        [
            _decision("shell", "inspect the workspace", command=["pwd"]),
            _decision("finish", "workspace inspected"),
        ]
    )

    report = run_deployment_agent(
        task,
        output,
        execute=True,
        decide=lambda _payload, _iteration: (next(decisions), {}),
    )

    assert report["latest_feedback"]["execution"]["stdout"].strip() == str(
        (output / "workspace").resolve()
    )


def test_only_boundary_crossing_commands_need_approval() -> None:
    task = DeploymentTask.model_validate(
        {
            "task": {"objective": "Deploy a system"},
            "sources": {"repositories": ["."]},
            "environment": {"type": "shell"},
        }
    )

    assert classify_command(["make", "start"], task) == "allowed"
    assert classify_command(["python3", "-c", "print('ok')"], task) == "allowed"
    assert classify_command(["sed", "-n", "1,120p", "README.md"], task) == "allowed"
    assert classify_command(["aws", "sts", "get-caller-identity"], task) == "allowed"
    assert classify_command(["rm", "-rf", "data"], task).startswith("high_risk_approval")
    assert classify_command(["kubectl", "create", "ingress", "web"], task).startswith(
        "high_risk_approval"
    )
    assert classify_command(["sudo", "apt-get", "install", "curl"], task).startswith(
        "high_risk_approval"
    )


def test_read_only_supports_curl_sed_and_predicates() -> None:
    from pheragent.deployment.runtime import _read_only

    assert _read_only(["curl", "-fsS", "http://localhost:8080/"]) is True
    assert _read_only(["curl", "-I", "http://localhost:8080/"]) is True
    assert _read_only(["curl", "-X", "POST", "http://localhost:8080/"]) is False
    assert _read_only(["curl", "-d", "payload", "http://localhost:8080/"]) is False
    assert _read_only(["sed", "-n", "1,120p", "README.md", "compose.yaml"]) is True
    assert _read_only(["sed", "-i", "s/a/b/", "README.md"]) is False
    assert (
        _read_only(
            ["sh", "-c", 'test "$(docker inspect -f {{.State.Health.Status}} db)" = healthy']
        )
        is True
    )

    kubernetes = DeploymentTask.model_validate(
        {
            "task": {"objective": "Deploy a system"},
            "sources": {"repositories": ["."]},
            "environment": {"type": "kubernetes", "context": "test"},
            "constraints": {"allowed_namespaces": ["application"]},
        }
    )
    assert classify_command(["./install.sh"], kubernetes).startswith("high_risk_approval")


def test_prompt_blocks_are_self_contained_without_cross_references() -> None:
    from pheragent.deployment.agent import _BASE_INSTRUCTIONS
    from pheragent.deployment.components import (
        BudgetComponent,
        PlanComponent,
        RecentHistoryComponent,
        build_instructions,
        default_components,
    )

    base = _BASE_INSTRUCTIONS.lower()
    assert "plan.md" not in base
    assert "recent history" not in base
    assert "finalization" not in base
    assert "last two requests" not in base

    plan_text = PlanComponent().instructions().lower()
    assert "recent history" not in plan_text
    assert "finalization" not in plan_text

    history_text = RecentHistoryComponent(limit=10).instructions().lower()
    assert "plan.md" not in history_text
    assert "finalization" not in history_text

    budget_text = BudgetComponent().instructions().lower()
    assert "plan.md" not in budget_text
    assert "recent history" not in budget_text

    lean_default = default_components()
    assert [c.name for c in lean_default] == ["repeat_guard:3", "budget"]
    default_prompt = build_instructions(_BASE_INSTRUCTIONS, lean_default)
    assert "plan.md" not in default_prompt
    assert "With 1 request left" in default_prompt

    full = build_instructions(_BASE_INSTRUCTIONS, _legacy_components())
    assert "plan.md" in full
    assert "With 1 request left" in full


def test_agent_runs_cleanly_with_ablated_components(tmp_path: Path) -> None:
    from pheragent.deployment.components import BudgetComponent, RecentHistoryComponent

    source = tmp_path / "source"
    source.mkdir()
    (source / "install.sh").write_text("#!/bin/sh\ntouch ready\n", encoding="utf-8")
    (source / "install.sh").chmod(0o755)
    task = tmp_path / "task.yaml"
    _task(task, source, max_cycles=4)
    output = tmp_path / "run-no-plan"

    seen_payloads: list[dict] = []

    def decide(payload: dict, iteration: int):
        seen_payloads.append(payload)
        if iteration == 1:
            return _decision(
                "shell", "install", command=["./install.sh"], working_directory="source"
            ), {}
        return _decision("finish", "done"), {}

    # Ablate PlanComponent and RepeatGuardComponent; keep only RecentHistory(0) and Budget.
    report = run_deployment_agent(
        task,
        output,
        execute=True,
        decide=decide,
        harness_components=(RecentHistoryComponent(limit=0), BudgetComponent()),
    )

    assert report["harness"] == ["recent_history:0", "budget"]
    assert "plan" not in report
    assert not (output / "plan.md").exists()
    assert "plan" not in seen_payloads[0]
    assert "recent_history" not in seen_payloads[0]
    assert "remaining_budget" in seen_payloads[0]

    events = [json.loads(line) for line in (output / "events.jsonl").read_text().splitlines()]
    req = next(event for event in events if event["event"] == "model_request")
    assert "plan.md" not in req["instructions"]
    assert "Recent history" not in req["instructions"]
    assert "With 1 request left" in req["instructions"]


def test_deployed_finish_requires_nonempty_verification_events(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "install.sh").write_text("#!/bin/sh\ntouch installed\n", encoding="utf-8")
    (source / "install.sh").chmod(0o755)
    task = tmp_path / "task.yaml"
    _task(task, source, max_cycles=5)
    output = tmp_path / "verify-contract"
    finish_results: list[dict] = []

    def decide(payload: dict, iteration: int):
        recent = payload.get("recent_history") or []
        if recent and recent[-1]["decision"]["action"] == "finish":
            finish_results.append(recent[-1]["result"])
        if iteration == 1:
            return _decision(
                "shell", "install", command=["./install.sh"], working_directory="source"
            ), {}
        if iteration == 2:
            # Install succeeded, but no verification_events provided -> must be rejected.
            return _decision(
                "finish",
                "claim deployed without check",
                deployed=True,
                verification_events=[],
            ), {}
        if iteration == 3:
            return _decision(
                "shell", "verify", command=["test", "-f", "installed"], working_directory="source"
            ), {}
        check_seq = recent[-1]["result"]["event_sequence"]
        return _decision(
            "finish",
            "deployed and verified",
            deployed=True,
            verification_events=[check_seq],
        ), {}

    report = run_deployment_agent(
        task, output, execute=True, decide=decide, harness_components=_legacy_components()
    )

    assert finish_results[0]["status"] == "finish_rejected"
    assert report["status"] == "SUCCESS"
    assert report["cycles"] == 4
    assert report["components"][0]["deployed"] is True


def test_finish_gate_rejects_unrelated_verification_event_when_task_check_fails(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "source"
    repo.mkdir()
    (repo / "README.md").write_text("demo\n", encoding="utf-8")
    task = tmp_path / "task.yaml"
    task.write_text(
        f"task:\n"
        f"  objective: Create ready marker\n"
        f"  check:\n"
        f"    - test -f source/ready.txt\n"
        f"sources:\n"
        f"  repositories:\n"
        f"    - {repo}\n"
        f"environment:\n"
        f"  type: shell\n"
        f"budgets:\n"
        f"  max_cycles: 5\n",
        encoding="utf-8",
    )
    output = tmp_path / "run"
    finish_results: list[dict] = []

    def decide(payload: dict, iteration: int):
        recent = payload.get("recent_history") or []
        if recent and recent[-1]["decision"]["action"] == "finish":
            finish_results.append(recent[-1]["result"])
        if iteration == 1:
            return _decision("shell", "list repo", command=["ls"], working_directory="source"), {}
        if iteration == 2:
            # Cites unrelated exit-0 `ls` while `test -f source/ready.txt` is still False.
            ls_seq = recent[-1]["result"]["event_sequence"]
            return _decision(
                "finish", "pretend deployed", deployed=True, verification_events=[ls_seq]
            ), {}
        if iteration == 3:
            return _decision(
                "shell", "create marker", command=["touch", "ready.txt"], working_directory="source"
            ), {}
        touch_seq = recent[-1]["result"]["event_sequence"]
        return _decision(
            "finish", "really deployed", deployed=True, verification_events=[touch_seq]
        ), {}

    report = run_deployment_agent(
        task, output, execute=True, decide=decide, harness_components=_legacy_components()
    )

    assert len(finish_results) == 1
    assert finish_results[0]["status"] == "finish_rejected"
    assert "acceptance check failed" in finish_results[0]["reason"]
    assert report["status"] == "SUCCESS"
    assert report["cycles"] == 4


def test_repeat_guard_warning_uses_configured_limit(tmp_path: Path) -> None:
    from pheragent.deployment.components import RepeatGuardComponent, TurnContext
    from pheragent.deployment.history import RunHistory

    guard = RepeatGuardComponent(limit=2)
    history = RunHistory(tmp_path)
    guard.on_start(tmp_path, history)
    ctx = TurnContext(
        output=tmp_path, history=history, iteration=1, requests_left=5, remaining_seconds=60.0
    )
    decision = _decision("shell", "check", command=["ls"])
    first_result = {
        "status": "succeeded",
        "execution": {"exit_code": 0, "stdout": "a", "stderr": ""},
    }
    second_result = dict(first_result)

    guard.after_shell(ctx, decision, first_result, {})
    assert "repeat_limit" not in first_result
    guard.after_shell(ctx, decision, second_result, {})
    assert "2 times" in second_result["repeat_limit"]


def test_read_only_recognizes_namespaced_kubectl_wait_rollout_and_compose_flags() -> None:
    from pheragent.deployment.runtime import _read_only

    assert _read_only(["kubectl", "-n", "argocd", "wait", "--for=condition=Available", "deploy/x"])
    assert _read_only(
        ["kubectl", "--context", "kind-eval", "-n", "argocd", "rollout", "status", "deploy/x"]
    )
    assert _read_only(["kubectl", "-n", "argocd", "get", "secret", "argocd-initial-admin-secret"])
    assert _read_only(["docker", "compose", "-f", "a.yml", "-f", "b.yml", "ps", "--all"])
    assert not _read_only(["kubectl", "-n", "argocd", "rollout", "restart", "deploy/x"])
    assert not _read_only(["docker", "compose", "-f", "a.yml", "up", "-d"])


def test_interaction_resolves_inputs_and_prompts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    import sys

    from pydantic import ValidationError

    from pheragent.deployment import interaction
    from pheragent.deployment.task import Decision, DeploymentTask, InputRequest, TaskInput

    secret_file = tmp_path / "cert.pem"
    secret_file.write_text("CERT-BODY", encoding="utf-8")
    monkeypatch.setenv("TEST_API_TOKEN", "tok-123")

    task = DeploymentTask.model_validate(
        {
            "task": {"objective": "Deploy"},
            "sources": {"repositories": ["app"]},
            "environment": {"type": "shell"},
            "inputs": {
                "DOMAIN": TaskInput(value="example.org"),
                "TOKEN": TaskInput(from_env="TEST_API_TOKEN", sensitive=True),
                "CERT": TaskInput(from_file=Path("cert.pem"), sensitive=True),
            },
        }
    )
    state = {"inputs": interaction.input_state(task, tmp_path)}
    assert state["inputs"]["DOMAIN"]["available"] is True
    assert state["inputs"]["DOMAIN"]["value"] == "example.org"
    assert "value" not in state["inputs"]["TOKEN"]
    assert state["inputs"]["CERT"]["available"] is True

    reqs = [
        InputRequest(name="DOMAIN", prompt="Domain"),
        InputRequest(name="REGION", prompt="AWS region"),
        InputRequest(name="DB_PASS", prompt="DB password", sensitive=True),
    ]
    assert [r.name for r in interaction.missing_inputs(state, reqs)] == ["REGION", "DB_PASS"]

    ask = _decision("ask", "Need deployment config", required_inputs=reqs)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    assert interaction.prompt_for_inputs(task, state, ask) == []

    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _prompt="": "eu-west-1")
    monkeypatch.setattr(interaction, "getpass", lambda _prompt="": "s3cr3t-pass")
    provided = interaction.prompt_for_inputs(task, state, ask)
    assert provided == ["REGION", "DB_PASS"]
    assert task.inputs["REGION"].value == "eu-west-1"
    assert task.inputs["DB_PASS"].from_env == "DB_PASS"
    assert task.inputs["DB_PASS"].value is None
    assert os.environ["DB_PASS"] == "s3cr3t-pass"
    monkeypatch.delenv("DB_PASS", raising=False)

    # Removed Decision fields must be rejected by StrictModel.
    with pytest.raises(ValidationError):
        Decision.model_validate(
            {"action": "shell", "reason": "x", "command": ["ls"], "stdin_input": "A"}
        )
    with pytest.raises(ValidationError):
        Decision.model_validate(
            {"action": "finish", "reason": "x", "deployed": False, "human_action": "y"}
        )


def test_run_deployment_command_handles_success_failure_and_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import argparse

    from pheragent.deployment import cli as deploy_cli

    args = argparse.Namespace(
        task=tmp_path / "task.yaml",
        output=tmp_path / "out",
        model="gpt-5.6-terra",
        execute=True,
        resume=False,
    )
    fake_report = {
        "status": "SUCCESS",
        "reason": "verified",
        "usage": {"requests": 2, "total_tokens": 300, "input_tokens": 250, "output_tokens": 50},
        "components": [{"name": "deployment", "deployed": True}],
    }
    monkeypatch.setattr(deploy_cli, "run_deployment_agent", lambda *_a, **_kw: fake_report)
    assert deploy_cli.run_deployment_command(args) == 0
    out = capsys.readouterr().out
    assert "result: SUCCESS" in out
    assert "Deployed components: deployment" in out

    monkeypatch.setattr(
        deploy_cli,
        "run_deployment_agent",
        lambda *_a, **_kw: {**fake_report, "status": "FAILED", "components": []},
    )
    assert deploy_cli.run_deployment_command(args) == 1

    def _boom(*_a, **_kw):
        raise ValueError("OPENAI_API_KEY is required")

    monkeypatch.setattr(deploy_cli, "run_deployment_agent", _boom)
    assert deploy_cli.run_deployment_command(args) == 2
    assert "deployment error: OPENAI_API_KEY is required" in capsys.readouterr().err


def test_runtime_uses_single_command_timeout_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pheragent.deployment import runtime as runtime_module
    from pheragent.deployment.runtime import COMMAND_TIMEOUT_SECONDS

    seen_timeouts: list[int] = []

    def _fake_stream(cmd, task, *, cwd, timeout, log_path, sandbox=None, output_limit=8000):
        seen_timeouts.append(timeout)
        return {"exit_code": 0, "stdout": "", "stderr": "", "duration_seconds": 0.0}

    monkeypatch.setattr(runtime_module, "_stream_command", _fake_stream)
    repo = tmp_path / "repo"
    repo.mkdir()
    task_file = tmp_path / "task.yaml"
    _task(task_file, repo)
    task = DeploymentTask.model_validate(yaml.safe_load(task_file.read_text()))
    sources = SimpleNamespace(working_directory=lambda _wd, _ws: repo)
    decision = Decision(action="shell", reason="check", working_directory="repo", command=["ls"])

    execute_command(
        decision, task, sources, tmp_path, enabled=True, timeout=1800, log_path=tmp_path / "a.log"
    )
    execute_command(
        decision, task, sources, tmp_path, enabled=True, timeout=25, log_path=tmp_path / "b.log"
    )
    assert seen_timeouts == [COMMAND_TIMEOUT_SECONDS, 25]


def test_decision_commands_and_working_directory_validation() -> None:
    from pydantic import ValidationError

    batch = Decision.model_validate(
        {
            "action": "shell",
            "reason": "inspect",
            "working_directory": "repo/deploy",
            "commands": [["ls"], ["pwd"]],
        }
    )
    assert batch.shell_commands() == [["ls"], ["pwd"]]

    with pytest.raises(ValidationError):
        Decision.model_validate(
            {
                "action": "shell",
                "reason": "both",
                "command": ["ls"],
                "commands": [["pwd"]],
            }
        )
    from pheragent.deployment.task import MAX_COMMANDS_PER_TURN

    with pytest.raises(ValidationError):
        Decision.model_validate(
            {
                "action": "shell",
                "reason": "too many",
                "commands": [["ls"]] * (MAX_COMMANDS_PER_TURN + 1),
            }
        )
    with pytest.raises(ValidationError):
        Decision.model_validate(
            {"action": "shell", "reason": "empty inner", "commands": [["ls"], []]}
        )
    for bad_wd in ("repo}]} bad", "repo\nnext", "repo/ისევ", "a" * 201):
        with pytest.raises(ValidationError):
            Decision.model_validate(
                {
                    "action": "shell",
                    "reason": "bad wd",
                    "working_directory": bad_wd,
                    "commands": [["ls"]],
                }
            )


def test_llm_client_json_object_multiturn_and_unmasked_safety_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pheragent.deployment import llm as llm_module

    class _FakeMsg:
        def __init__(self, content: str) -> None:
            self.content = content

    class _FakeChoice:
        def __init__(self, content: str) -> None:
            self.message = _FakeMsg(content)

    class _FakeResp:
        def __init__(self, content: str) -> None:
            self.choices = [_FakeChoice(content)]
            self.usage = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}

    seen_requests: list[dict] = []
    calls = {"count": 0}

    class _FakeLitellm:
        @staticmethod
        def completion(**kwargs):
            seen_requests.append(kwargs)
            calls["count"] += 1
            if calls["count"] == 1:
                raise RuntimeError(
                    "OpenAIException - Your request was flagged by our safety system."
                )
            return _FakeResp('{"action":"shell","reason":"ok","commands":[["ls"]]}')

    monkeypatch.setattr(llm_module, "_litellm", lambda: _FakeLitellm)
    client = LLMClient(model="gpt-5.6-terra", retry_delay=0)

    with pytest.raises(ValueError, match="exactly one"):
        client.complete(Decision, instructions="sys")

    decision, usage = client.complete(
        Decision,
        instructions="sys",
        messages=[
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": "{}"},
            {"role": "user", "content": "ok"},
        ],
    )
    assert decision.command == ["ls"]
    assert usage["requests"] == 2
    assert seen_requests[0]["response_format"] == {"type": "json_object"}
    assert "max_tokens" not in seen_requests[0]
    assert "JSON Schema" in seen_requests[0]["messages"][0]["content"]
    assert [m["role"] for m in seen_requests[0]["messages"]] == [
        "system",
        "user",
        "assistant",
        "user",
    ]

    # Safety flag on attempt 1 + empty content on attempt 2 must preserve status="content_policy"
    mixed = {"count": 0}

    class _FlagThenEmpty:
        @staticmethod
        def completion(**_kwargs):
            mixed["count"] += 1
            if mixed["count"] == 1:
                raise RuntimeError("ContentPolicyViolationError: usage policy")
            return _FakeResp("")

    monkeypatch.setattr(llm_module, "_litellm", lambda: _FlagThenEmpty)
    with pytest.raises(LLMError) as exc_info:
        client.complete(Decision, instructions="sys", payload={"a": 1}, max_attempts=2)
    assert exc_info.value.status == "content_policy"

    # Credit exhaustion must NOT retry
    credit_calls = {"count": 0}

    class _NoCredit:
        @staticmethod
        def completion(**_kwargs):
            credit_calls["count"] += 1
            raise RuntimeError("credit_balance_exhausted")

    monkeypatch.setattr(llm_module, "_litellm", lambda: _NoCredit)
    with pytest.raises(LLMError):
        client.complete(Decision, instructions="sys", payload={"a": 1}, max_attempts=2)
    assert credit_calls["count"] == 1


def test_llm_client_exponential_transport_backoff_preserves_schema_attempt_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pheragent.deployment import llm as llm_module
    from pheragent.deployment.llm import LLMClient, LLMError
    from pheragent.deployment.task import Decision

    class _Resp:
        def __init__(self, text: str) -> None:
            self.choices = [type("C", (), {"message": type("M", (), {"content": text})()})()]
            self.usage = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}

    sleeps: list[float] = []
    monkeypatch.setattr(llm_module.time, "sleep", sleeps.append)

    # 1. Transient 429 + mid-stream drops retry with capped exponential backoff and recover.
    flaky = {"count": 0}

    class _FlakyProvider:
        @staticmethod
        def completion(**_kwargs):
            flaky["count"] += 1
            if flaky["count"] <= 3:
                raise RuntimeError("OpenrouterException - code 429 engine_overloaded")
            if flaky["count"] == 4:
                raise RuntimeError("Response payload is not completed: TransferEncodingError")
            return _Resp('{"action":"shell","reason":"ok","commands":[["ls"]]}')

    monkeypatch.setattr(llm_module, "_litellm", lambda: _FlakyProvider)
    client = LLMClient(model="openrouter/qwen/qwen3-coder", retry_delay=2.0)
    decision, _ = client.complete(Decision, instructions="sys", payload={"a": 1}, max_attempts=2)
    assert decision.command == ["ls"]
    assert flaky["count"] == 5
    assert sleeps == [2.0, 4.0, 8.0, 16.0]

    # 2. Invalid JSON still fails strictly after max_attempts=2 (never borrows transport retries).
    sleeps.clear()
    bad_json = {"count": 0}

    class _BadJson:
        @staticmethod
        def completion(**_kwargs):
            bad_json["count"] += 1
            return _Resp("not json at all")

    monkeypatch.setattr(llm_module, "_litellm", lambda: _BadJson)
    with pytest.raises(LLMError) as exc_info:
        client.complete(Decision, instructions="sys", payload={"a": 1}, max_attempts=2)
    assert exc_info.value.status == "invalid_response"
    assert bad_json["count"] == 2
    assert sleeps == []

    # 3. HTTP 402 credit error fails immediately on attempt 1 with zero sleep.
    credit402 = {"count": 0}

    class _Credit402:
        @staticmethod
        def completion(**_kwargs):
            credit402["count"] += 1
            raise RuntimeError("API Error: 402 This request would exceed your available credits")

    monkeypatch.setattr(llm_module, "_litellm", lambda: _Credit402)
    with pytest.raises(LLMError):
        client.complete(Decision, instructions="sys", payload={"a": 1}, max_attempts=2)
    assert credit402["count"] == 1
    assert sleeps == []


def test_agent_batched_commands_runs_all_commands_and_returns_all_outputs(tmp_path: Path) -> None:
    from pheragent.deployment.history import RunHistory

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "README.md").write_text("hello deployment\n", encoding="utf-8")
    task_file = tmp_path / "task.yaml"
    task_file.write_text(
        f"task:\n"
        f"  objective: Inspect and mark\n"
        f"sources:\n"
        f"  repositories:\n"
        f"    - {repo}\n"
        f"environment:\n"
        f"  type: shell\n",
        encoding="utf-8",
    )
    out = tmp_path / "run"

    def _decide(payload: dict, iteration: int):
        if iteration == 1:
            return (
                Decision(
                    action="shell",
                    reason="batch reads",
                    working_directory="repo",
                    commands=[["ls"], ["cat", "README.md"]],
                ),
                {"total_tokens": 10},
            )
        if iteration == 2:
            return (
                Decision(
                    action="shell",
                    reason="mix missing check, mutation, and verification",
                    working_directory="repo",
                    commands=[
                        ["test", "-f", "missing.txt"],
                        ["touch", "marker.txt"],
                        ["ls", "marker.txt"],
                    ],
                ),
                {"total_tokens": 10},
            )
        shell_seqs = [
            e["sequence"]
            for e in RunHistory(out).events()
            if e["event"] == "shell_result" and e.get("exit_code") == 0
        ]
        return (
            Decision(
                action="finish",
                reason="done",
                deployed=True,
                verification_events=[shell_seqs[-1]],
            ),
            {"total_tokens": 10},
        )

    report = run_deployment_agent(task_file, out, execute=True, decide=_decide)
    assert report["status"] == "SUCCESS"
    shell_events = [e for e in RunHistory(out).events() if e["event"] == "shell_result"]
    assert [e["command"] for e in shell_events] == [
        ["ls"],
        ["cat", "README.md"],
        ["test", "-f", "missing.txt"],
        ["touch", "marker.txt"],
        ["ls", "marker.txt"],
    ]
    assert [e["exit_code"] for e in shell_events] == [0, 0, 1, 0, 0]
    assert (out / "actions" / "0001-01.log").is_file()
    assert (out / "actions" / "0001-02.log").is_file()
    assert (out / "actions" / "0002-03.log").is_file()


def test_agent_compacts_outputs_after_content_policy_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pheragent.deployment import agent as agent_module
    from pheragent.deployment.history import RunHistory

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "README.md").write_text("sensitive-looking benign text\n", encoding="utf-8")
    task_file = tmp_path / "task.yaml"
    task_file.write_text(
        f"task:\n"
        f"  objective: Inspect repo\n"
        f"sources:\n"
        f"  repositories:\n"
        f"    - {repo}\n"
        f"environment:\n"
        f"  type: shell\n",
        encoding="utf-8",
    )
    out = tmp_path / "run"

    monkeypatch.setattr(agent_module, "check_credentials", lambda *_a, **_kw: None)
    monkeypatch.setattr(agent_module, "synthesize_runbook", lambda *_a, **_kw: "#!/bin/sh\n")
    monkeypatch.setattr(agent_module, "generate_handover", lambda *_a, **_kw: None)
    seen_messages: list[list[dict]] = []

    def _fake_complete(self, _cls, *, instructions, messages=None, **_kw):
        assert messages is not None
        seen_messages.append(list(messages))
        if len(seen_messages) == 1:
            return (
                Decision(
                    action="shell",
                    reason="read readme",
                    working_directory="repo",
                    command=["cat", "README.md"],
                ),
                {"total_tokens": 10},
            )
        if len(seen_messages) == 2:
            raise LLMError("flagged", status="content_policy")
        seqs = [
            e["sequence"]
            for e in RunHistory(out).events()
            if e["event"] == "shell_result" and e.get("exit_code") == 0
        ]
        return (
            Decision(action="finish", reason="recovered", deployed=True, verification_events=seqs),
            {"total_tokens": 10},
        )

    monkeypatch.setattr(LLMClient, "complete", _fake_complete)
    report = run_deployment_agent(task_file, out, execute=True)
    assert report["status"] == "SUCCESS"
    assert len(seen_messages) == 3
    assert '"workspace":' not in seen_messages[0][0]["content"]
    assert "sensitive-looking benign text" in seen_messages[1][-1]["content"]
    assert "[output omitted for retry; read " in seen_messages[2][-1]["content"]
    assert "sensitive-looking benign text" not in seen_messages[2][-1]["content"]


def test_usage_extracts_cached_tokens_and_metrics_compute_uncached(tmp_path: Path) -> None:
    from pheragent.deployment.llm import _extract_usage
    from pheragent.evaluation.metrics import evaluate_run

    raw = {
        "prompt_tokens": 1200,
        "completion_tokens": 80,
        "total_tokens": 1280,
        "prompt_tokens_details": {"cached_tokens": 900},
        "completion_tokens_details": {"reasoning_tokens": 30},
    }
    parsed = _extract_usage(raw)
    assert parsed == {
        "input_tokens": 1200,
        "cached_tokens": 900,
        "output_tokens": 80,
        "reasoning_tokens": 30,
        "total_tokens": 1280,
    }

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "final-report.json").write_text(
        json.dumps({"status": "SUCCESS", "cycles": 2, "usage": {"requests": 2, **parsed}}),
        encoding="utf-8",
    )
    metrics = evaluate_run(run_dir)
    assert metrics.input_tokens == 1200
    assert metrics.cached_tokens == 900
    assert metrics.uncached_input_tokens == 300


def test_system_prompt_and_compact_schema_stay_under_1k_tokens(tmp_path: Path) -> None:
    from pheragent.deployment.agent import _BASE_INSTRUCTIONS
    from pheragent.deployment.components import build_instructions, resolve_components
    from pheragent.deployment.llm import _compact_schema

    insights = tmp_path / "insights.md"
    insights.write_text(
        "\n".join(f"- [{20 - i}] Concise operational insight rule number {i}." for i in range(16)),
        encoding="utf-8",
    )
    comps = resolve_components(
        ["recent_history:10", "repeat_guard:3", "budget", f"insights:{insights}"]
    )
    prompt = build_instructions(_BASE_INSTRUCTIONS, comps)
    schema = json.dumps(_compact_schema(Decision.model_json_schema()), separators=(",", ":"))
    assert "title" not in schema
    assert len(prompt) + len(schema) < 4000


def test_force_rmtree_removes_readonly_nested_directories(tmp_path: Path) -> None:
    from pheragent.evaluation.replay import force_rmtree as _force_rmtree

    nested = tmp_path / ".sandbox" / "go" / "pkg" / "mod"
    nested.mkdir(parents=True)
    ro_file = nested / "go.mod"
    ro_file.write_text("module example.com/test\n", encoding="utf-8")
    ro_file.chmod(0o444)
    nested.chmod(0o555)
    nested.parent.chmod(0o555)

    _force_rmtree(tmp_path / ".sandbox")
    assert not (tmp_path / ".sandbox").exists()


def test_stream_command_truncates_with_20_80_head_tail_split(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    task_file = tmp_path / "task.yaml"
    _task(task_file, repo)
    task = DeploymentTask.model_validate(yaml.safe_load(task_file.read_text()))

    payload = "H" * 100 + "M" * 400 + "T" * 200
    res = _stream_command(
        [sys.executable, "-c", f"print({payload!r}, end='')"],
        task,
        cwd=repo,
        timeout=10,
        log_path=tmp_path / "out.log",
        output_limit=100,
    )
    assert res["output_truncated"] is True
    head_part, _, tail_part = res["stdout"].partition("\n[output characters ")
    assert len(head_part) == 20
    assert head_part == "H" * 20
    assert tail_part.endswith("T" * 80)


def test_task_goal_normalizes_readme_argv_and_shell_checks_once(tmp_path: Path) -> None:
    from pheragent.deployment.history import RunHistory
    from pheragent.evaluation.replay import verify_checks

    argv_task = DeploymentTask.model_validate(
        {
            "task": {
                "objective": "Deploy demo",
                "check": ["test", "-f", "ready.flag"],
            },
            "sources": {"repositories": ["demo"]},
            "environment": {"type": "shell"},
        }
    )
    assert argv_task.task.check == ["test -f ready.flag"]
    footer = RunHistory.runbook_footer(argv_task)
    assert '(cd "$WORKSPACE" && test -f ready.flag)' in footer

    (tmp_path / "ready.flag").write_text("ok\n", encoding="utf-8")
    outcome = verify_checks(argv_task, tmp_path)
    assert outcome.passed is True
    assert outcome.commands_run == 1

    multi_task = DeploymentTask.model_validate(
        {
            "task": {
                "objective": "Deploy demo",
                "check": ["test -f ready.flag", "  ", "grep -qx ok ready.flag"],
            },
            "sources": {"repositories": ["demo"]},
            "environment": {"type": "shell"},
        }
    )
    assert multi_task.task.check == ["test -f ready.flag", "grep -qx ok ready.flag"]
    multi_outcome = verify_checks(multi_task, tmp_path)
    assert multi_outcome.passed is True
    assert multi_outcome.commands_run == 2


def test_llm_client_schema_retry_feedback_fenced_json_and_claude_cache_control(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pydantic import ValidationError

    from pheragent.deployment import llm as llm_module
    from pheragent.deployment.llm import LLMClient, _extract_usage, _strip_json_fences
    from pheragent.deployment.task import MAX_COMMANDS_PER_TURN, Decision

    # Bare JSON with nested markdown fences stays intact; prose-wrapped JSON is extracted.
    nested = '{"markdown":"```sh\\necho hi\\n```"}'
    assert _strip_json_fences(nested) == nested
    assert _strip_json_fences('Sure:\n```json\n{"a": 1}\n```') == '{"a": 1}'

    class _Resp:
        def __init__(self, text: str) -> None:
            self.choices = [type("C", (), {"message": type("M", (), {"content": text})()})()]
            self.usage = {"input_tokens": 100, "output_tokens": 20, "cache_read_input_tokens": 80}

    seen: list[dict] = []

    class _FakeClaude:
        @staticmethod
        def completion(**kwargs):
            seen.append(kwargs)
            if len(seen) == 1:
                return _Resp('{"action":"shell","reason":"bad","commands":[["ls"]],"input":"x"}')
            return _Resp(
                'Here is the JSON:\n{"action":"shell","reason":"fixed","commands":[["ls"]]}'
            )

    monkeypatch.setattr(llm_module, "_litellm", lambda: _FakeClaude)
    client = LLMClient(model="openrouter/anthropic/claude-sonnet-4.6", retry_delay=0)
    history_msgs = [
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "{}"},
        {"role": "user", "content": "next"},
    ]
    decision, usage = client.complete(Decision, instructions="sys", messages=history_msgs)
    assert decision.command == ["ls"]
    assert usage["cached_tokens"] == 160  # 2 attempts x 80 cache_read_input_tokens
    assert _extract_usage({"cache_read_input_tokens": 42})["cached_tokens"] == 42
    assert len(history_msgs) == 3  # caller history never mutated
    assert "response_format" not in seen[0]
    assert seen[0]["max_tokens"] == 16384
    assert seen[0]["messages"][0]["cache_control"] == {"type": "ephemeral"}
    assert seen[0]["messages"][-1]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in seen[0]["messages"][1]
    assert "Extra inputs are not permitted" in seen[1]["messages"][-1]["content"]

    # MAX_COMMANDS_PER_TURN permits up to 12 commands and rejects 13.
    ok_cmds = [["echo", str(i)] for i in range(MAX_COMMANDS_PER_TURN)]
    assert len(Decision(action="shell", reason="batch", commands=ok_cmds).commands) == 12
    with pytest.raises(ValidationError, match="at most 12 commands"):
        Decision(action="shell", reason="too many", commands=[*ok_cmds, ["echo", "13"]])


def test_autonomous_ask_returns_feedback_instead_of_aborting(tmp_path: Path) -> None:
    from pheragent.deployment.task import InputRequest

    source = tmp_path / "source"
    source.mkdir()
    task = tmp_path / "task.yaml"
    output = tmp_path / "run"
    _task(task, source, max_cycles=5)

    def decide(payload, iteration):
        if iteration == 1:
            return _decision(
                "ask",
                "Need JAVA_HOME",
                required_inputs=[InputRequest(name="JAVA_HOME", prompt="Path to Java")],
            ), {}
        if iteration == 2:
            last_status = payload["recent_history"][-1]["result"]["status"]
            assert last_status == "autonomous_mode_no_operator"
            return _decision(
                "shell",
                "install locally instead",
                command=["touch", "ok"],
                working_directory="source",
            ), {}
        seq = payload["recent_history"][-1]["result"]["event_sequence"]
        return _decision("finish", "done", deployed=True, verification_events=[seq]), {}

    report = run_deployment_agent(
        task,
        output,
        execute=True,
        interactive=False,
        decide=decide,
        harness_components=_legacy_components(),
    )
    assert report["status"] == "SUCCESS"
    assert not (output / "human-request.yaml").exists()



