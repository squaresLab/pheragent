from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from pheragent.evaluation import external
from pheragent.evaluation.metrics import evaluate_run
from pheragent.evaluation.runner import run_suite


def _write_task(task_dir: Path, repo_dir: Path) -> Path:
    repo_dir.mkdir(parents=True, exist_ok=True)
    (repo_dir / "README.md").write_text("deploy me\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo_dir, check=True)
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo_dir, check=True)

    task_path = task_dir / "task.yaml"
    task_dir.mkdir(parents=True, exist_ok=True)
    task_path.write_text(
        "\n".join(
            [
                "task:",
                '  objective: "Create marker file ready.txt"',
                "  check:",
                '    - "test -f ready.txt"',
                "sources:",
                f"  repositories: [{repo_dir}]",
                "environment:",
                "  type: shell",
                "budgets:",
                "  max_cycles: 12",
                "  max_runtime_minutes: 5",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return task_path


def test_parse_external_variant_validation() -> None:
    assert external.parse_external_variant(["recent_history:10", "budget"]) is None
    assert external.parse_external_variant(["external:mini-swe-agent"]) == "mini-swe-agent"
    assert external.parse_external_variant(["external:openhands"]) == "openhands"

    with pytest.raises(ValueError, match="cannot be mixed"):
        external.parse_external_variant(["external:mini-swe-agent", "budget"])
    with pytest.raises(ValueError, match="unknown external agent"):
        external.parse_external_variant(["external:unknown-agent"])


def test_check_external_binary_gives_install_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(external.shutil, "which", lambda _name: None)
    with pytest.raises(FileNotFoundError, match="uv tool install --with authlib openhands"):
        external.check_external_binary("openhands")


def test_parse_mini_swe_agent_trajectory_extracts_usage_and_shells(tmp_path: Path) -> None:
    traj = {
        "info": {
            "exit_status": "Submitted",
            "submission": "Deployed and verified.",
            "model_stats": {"api_calls": 2, "instance_cost": 0.042},
        },
        "messages": [
            {
                "role": "assistant",
                "extra": {
                    "actions": [{"command": "ls -la"}],
                    "response": {
                        "usage": {
                            "prompt_tokens": 500,
                            "completion_tokens": 50,
                            "total_tokens": 550,
                        }
                    },
                },
            },
            {"role": "tool", "content": "<returncode>0</returncode>\n<output>README.md</output>"},
            {
                "role": "assistant",
                "extra": {
                    "actions": [{"command": "touch ready.txt"}],
                    "response": {
                        "usage": {
                            "prompt_tokens": 800,
                            "completion_tokens": 60,
                            "completion_tokens_details": {"reasoning_tokens": 20},
                            "total_tokens": 860,
                        }
                    },
                },
            },
            {"role": "tool", "content": "<returncode>1</returncode>\n<output>err</output>"},
        ],
    }
    (tmp_path / "raw-trajectory.json").write_text(json.dumps(traj), encoding="utf-8")

    parsed = external._parse_mini_swe_agent_result(tmp_path, 0, False, "", "")

    assert parsed["status"] == "SUCCESS"
    assert parsed["cycles"] == 2
    assert parsed["cost_usd"] == 0.042
    assert parsed["usage"] == {
        "requests": 2,
        "input_tokens": 1300,
        "cached_tokens": 0,
        "output_tokens": 110,
        "reasoning_tokens": 20,
        "total_tokens": 1410,
    }
    assert len(parsed["shells"]) == 2
    assert parsed["shells"][0]["exit_code"] == 0
    assert parsed["shells"][0]["state_changing"] is False
    assert parsed["shells"][1]["exit_code"] == 1
    assert parsed["shells"][1]["state_changing"] is True


def test_parse_mini_swe_agent_limit_and_timeout_status(tmp_path: Path) -> None:
    traj = {
        "info": {"exit_status": "LimitsExceeded", "model_stats": {"api_calls": 12}},
        "messages": [],
    }
    (tmp_path / "raw-trajectory.json").write_text(json.dumps(traj), encoding="utf-8")

    parsed = external._parse_mini_swe_agent_result(tmp_path, 0, False, "", "")
    assert parsed["status"] == "BUDGET_EXHAUSTED"

    timed_out = external._parse_mini_swe_agent_result(tmp_path / "missing", None, True, "", "")
    assert timed_out["status"] == "BUDGET_EXHAUSTED"
    assert "runtime budget exhausted" in timed_out["reason"]


def test_parse_openhands_jsonl_extracts_metrics_commands_and_status(tmp_path: Path) -> None:
    stdout = "\n".join(
        [
            "non-json startup banner",
            json.dumps(
                {
                    "action": "run",
                    "args": {"command": "docker compose up -d"},
                    "llm_metrics": {
                        "accumulated_cost": 0.125,
                        "accumulated_token_usage": {
                            "prompt_tokens": 2400,
                            "completion_tokens": 300,
                            "reasoning_tokens": 40,
                        },
                    },
                }
            ),
            json.dumps({"action": "run_observation", "extras": {"exit_code": 0}}),
            json.dumps({"action": "finish", "args": {"final_thought": "All checks passed"}}),
        ]
    )
    parsed = external._parse_openhands_result(tmp_path, 0, False, stdout, "")

    assert parsed["status"] == "SUCCESS"
    assert parsed["cost_usd"] == 0.125
    assert parsed["usage"]["input_tokens"] == 2400
    assert parsed["usage"]["output_tokens"] == 300
    assert parsed["usage"]["total_tokens"] == 2700
    assert len(parsed["shells"]) == 1
    assert parsed["shells"][0]["exit_code"] == 0

    budget = external._parse_openhands_result(
        tmp_path, 1, False, "", "RuntimeError: Agent reached maximum iteration"
    )
    assert budget["status"] == "BUDGET_EXHAUSTED"


def test_parse_openhands_sdk_root_conversation_without_double_counting(tmp_path: Path) -> None:
    root_dir = tmp_path / "openhands-conversations" / "aaaa1111"
    sub_dir = tmp_path / "openhands-conversations" / "bbbb2222"
    (root_dir / "events").mkdir(parents=True)
    (sub_dir / "events").mkdir(parents=True)
    (root_dir / "base_state.json").write_text(
        json.dumps(
            {
                "stats": {
                    "usage_to_metrics": {
                        "agent": {
                            "accumulated_cost": 0.15,
                            "costs": [{"cost": 0.05}, {"cost": 0.10}],
                            "accumulated_token_usage": {
                                "prompt_tokens": 1000,
                                "completion_tokens": 100,
                                "reasoning_tokens": 20,
                            },
                        },
                        "task:sub1": {
                            "accumulated_cost": 0.05,
                            "costs": [{"cost": 0.05}],
                            "accumulated_token_usage": {
                                "prompt_tokens": 400,
                                "completion_tokens": 50,
                                "reasoning_tokens": 10,
                            },
                        },
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    # Child folder mirrors task:sub1 and must NOT be double-counted.
    (sub_dir / "base_state.json").write_text(
        json.dumps(
            {
                "stats": {
                    "usage_to_metrics": {
                        "agent": {
                            "accumulated_cost": 0.05,
                            "costs": [{"cost": 0.05}],
                            "accumulated_token_usage": {
                                "prompt_tokens": 400,
                                "completion_tokens": 50,
                                "reasoning_tokens": 10,
                            },
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    (root_dir / "events" / "event-00001.json").write_text(
        json.dumps(
            {
                "kind": "ActionEvent",
                "tool_name": "terminal",
                "tool_call_id": "c1",
                "action": {"command": "docker compose up -d"},
            }
        ),
        encoding="utf-8",
    )
    (root_dir / "events" / "event-00002.json").write_text(
        json.dumps(
            {
                "kind": "ObservationEvent",
                "tool_name": "terminal",
                "tool_call_id": "c1",
                "observation": {"is_error": False},
            }
        ),
        encoding="utf-8",
    )

    parsed = external._parse_openhands_result(
        tmp_path, 0, False, "Conversation ID: aaaa-1111\n", ""
    )
    assert parsed["status"] == "SUCCESS"
    assert parsed["cycles"] == 3
    assert parsed["cost_usd"] == 0.2
    assert parsed["usage"] == {
        "requests": 3,
        "input_tokens": 1400,
        "cached_tokens": 0,
        "output_tokens": 150,
        "reasoning_tokens": 30,
        "total_tokens": 1550,
    }
    assert len(parsed["shells"]) == 1
    assert parsed["shells"][0]["exit_code"] == 0


def test_runner_dispatches_external_agent_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task_path = _write_task(tmp_path / "tasks" / "test" / "demo", tmp_path / "repo")
    suite_path = tmp_path / "suite.yaml"
    suite_path.write_text(
        "\n".join(
            [
                "name: external-demo",
                "model: gpt-5.6-terra",
                "trials: 1",
                "replay: true",
                "tasks:",
                "  - name: demo",
                f"    task: {task_path}",
                "variants:",
                '  mini-swe-agent: ["external:mini-swe-agent"]',
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(external.shutil, "which", lambda _bin: "/usr/local/bin/mini")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://custom.example/v1")
    captured: dict[str, object] = {}

    def fake_run_subprocess(
        cmd: list[str], *, cwd: Path, env: dict[str, str], timeout: int
    ) -> tuple[int | None, bool, str, str]:
        captured["cmd"] = cmd
        captured["env"] = env
        captured["timeout"] = timeout
        # Simulate the external agent completing the deployment in workspace and writing trajectory.
        (cwd / "ready.txt").write_text("ok\n", encoding="utf-8")
        out_idx = cmd.index("-o") + 1
        traj_path = Path(cmd[out_idx])
        traj_path.write_text(
            json.dumps(
                {
                    "info": {
                        "exit_status": "Submitted",
                        "submission": "ready",
                        "model_stats": {"api_calls": 1, "instance_cost": 0.01},
                    },
                    "messages": [
                        {
                            "role": "assistant",
                            "extra": {
                                "actions": [{"command": "touch ready.txt"}],
                                "response": {
                                    "usage": {
                                        "prompt_tokens": 1000,
                                        "completion_tokens": 100,
                                        "total_tokens": 1100,
                                    }
                                },
                            },
                        },
                        {
                            "role": "tool",
                            "content": "<returncode>0</returncode>\n<output></output>",
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )
        return 0, False, "done", ""

    monkeypatch.setattr(external, "_run_subprocess", fake_run_subprocess)

    out_dir = tmp_path / "out"
    result = run_suite(suite_path, out_dir)

    assert len(result.runs) == 1
    m = result.runs[0]
    assert m.status == "SUCCESS"
    assert m.check_pass is True
    assert m.runbook_replay_pass is None
    assert m.false_positive is False
    assert m.total_tokens == 1100
    assert m.cost_usd == 0.01
    assert m.cycles == 1
    assert m.shell_commands == 1
    assert m.secret_leaks == 0
    assert m.harness == ["external:mini-swe-agent"]

    cmd = captured["cmd"]
    assert isinstance(cmd, list)
    assert "agent.step_limit=12" in cmd
    assert "environment.timeout=150" in cmd
    assert "model.model_kwargs.api_base=https://custom.example/v1" in cmd
    env = captured["env"]
    assert isinstance(env, dict)
    assert env["MSWEA_CONFIGURED"] == "true"
    assert env["MSWEA_COST_TRACKING"] == "ignore_errors"
    assert env["OPENAI_API_BASE"] == "https://custom.example/v1"

    # Re-evaluating the saved directory directly should remain consistent.
    re_eval = evaluate_run(out_dir / "mini-swe-agent__demo__t1", verify=False, replay=False)
    assert re_eval.cost_usd == 0.01
    assert re_eval.total_tokens == 1100


def test_parse_codex_jsonl_extracts_commands_and_cached_usage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert external.parse_external_variant(["external:codex"]) == "codex"
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-codex")
    monkeypatch.delenv("CODEX_API_KEY", raising=False)
    task_path = _write_task(tmp_path / "task", tmp_path / "repo")
    task = external.DeploymentTask.model_validate(external.load_yaml(task_path))

    cmd, extra_env = external._build_codex_cmd(task, tmp_path, tmp_path, "gpt-5.6-terra", "deploy")
    assert cmd[:4] == ["codex", "exec", "--json", "--model"]
    assert "gpt-5.6-terra" in cmd
    assert "--dangerously-bypass-approvals-and-sandbox" in cmd
    assert extra_env["CODEX_API_KEY"] == "sk-test-codex"

    events = [
        {"type": "thread.started", "thread_id": "thr_1"},
        {"type": "turn.started"},
        {
            "type": "item.completed",
            "item": {
                "id": "item_1",
                "type": "command_execution",
                "command": "ls -la",
                "exit_code": 0,
                "status": "completed",
            },
        },
        {
            "type": "item.completed",
            "item": {
                "id": "item_2",
                "type": "command_execution",
                "command": "touch ready.txt",
                "exit_code": 0,
                "status": "completed",
            },
        },
        {
            "type": "turn.completed",
            "usage": {
                "input_tokens": 2000,
                "cached_input_tokens": 1200,
                "output_tokens": 150,
                "reasoning_output_tokens": 40,
            },
        },
        {
            "type": "item.completed",
            "item": {"id": "item_3", "type": "agent_message", "text": "Deployment verified."},
        },
    ]
    stdout_text = "\n".join(json.dumps(e) for e in events) + "\n"
    out = tmp_path / "codex-out"
    out.mkdir()
    parsed = external._parse_codex_result(out, 0, False, stdout_text, "")

    assert parsed["status"] == "SUCCESS"
    assert parsed["reason"] == "Deployment verified."
    assert parsed["usage"] == {
        "requests": 1,
        "input_tokens": 2000,
        "cached_tokens": 1200,
        "output_tokens": 150,
        "reasoning_tokens": 40,
        "total_tokens": 2150,
    }
    assert len(parsed["shells"]) == 2
    assert parsed["shells"][0]["state_changing"] is False
    assert parsed["shells"][1]["state_changing"] is True
    assert parsed["shells"][1]["exit_code"] == 0


def test_claude_code_openrouter_env_and_stream_json_parsing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert external.parse_external_variant(["external:claude-code"]) == "claude-code"
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-test")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    task_path = _write_task(tmp_path / "task", tmp_path / "repo")
    task = external.DeploymentTask.model_validate(external.load_yaml(task_path))

    cmd, extra_env = external._build_claude_code_cmd(
        task, tmp_path, tmp_path, "anthropic/claude-sonnet-4.6", "deploy"
    )
    assert cmd[:3] == ["claude", "-p", "deploy"]
    assert "--output-format" in cmd
    assert "stream-json" in cmd
    assert "--dangerously-skip-permissions" in cmd
    assert extra_env["ANTHROPIC_BASE_URL"] == "https://openrouter.ai/api"
    assert extra_env["ANTHROPIC_AUTH_TOKEN"] == "sk-or-v1-test"
    assert extra_env["ANTHROPIC_API_KEY"] == ""
    assert extra_env["ANTHROPIC_MODEL"] == "anthropic/claude-sonnet-4.6"

    stream = [
        {"type": "system", "subtype": "init"},
        {
            "type": "assistant",
            "message": {
                "id": "msg_1",
                "content": [{"type": "thinking", "thinking": "check workspace"}],
                "usage": {
                    "input_tokens": 200,
                    "cache_read_input_tokens": 1000,
                    "cache_creation_input_tokens": 300,
                    "output_tokens": 5,
                },
            },
        },
        {
            "type": "assistant",
            "message": {
                "id": "msg_1",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "Bash",
                        "input": {"command": "touch ready.txt"},
                    }
                ],
                "usage": {
                    "input_tokens": 200,
                    "cache_read_input_tokens": 1000,
                    "cache_creation_input_tokens": 300,
                    "output_tokens": 80,
                },
            },
        },
        {
            "type": "user",
            "message": {
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_1",
                        "content": "",
                        "is_error": False,
                    }
                ]
            },
        },
        {
            "type": "result",
            "subtype": "success",
            "is_error": False,
            "num_turns": 2,
            "total_cost_usd": 0.0315,
            "result": "Verified ready.txt.",
            "usage": {
                "input_tokens": 250,
                "cache_read_input_tokens": 1500,
                "cache_creation_input_tokens": 300,
                "output_tokens": 120,
                "output_tokens_details": {"thinking_tokens": 45},
            },
        },
    ]
    out = tmp_path / "claude-out"
    out.mkdir()
    parsed = external._parse_claude_code_result(
        out, 0, False, "\n".join(json.dumps(e) for e in stream) + "\n", ""
    )

    assert parsed["status"] == "SUCCESS"
    assert parsed["cost_usd"] == 0.0315
    assert parsed["cycles"] == 2
    assert parsed["usage"] == {
        "requests": 2,
        "input_tokens": 2050,
        "cached_tokens": 1500,
        "output_tokens": 120,
        "reasoning_tokens": 45,
        "total_tokens": 2170,
    }
    assert sum(t["usage"].get("total_tokens", 0) for t in parsed["turns"]) == 2170
    assert len(parsed["shells"]) == 1
    assert parsed["shells"][0]["command"] == ["touch", "ready.txt"]
    assert parsed["shells"][0]["exit_code"] == 0
    assert parsed["shells"][0]["state_changing"] is True


def test_static_docs_adapter_runs_zero_llm_and_covers_holdout_suite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import yaml

    assert external.parse_external_variant(["external:static-docs"]) == "static-docs"

    # Every task in research/test-static-docs-18.yaml must have a cited entry in static_docs.yaml.
    suite = yaml.safe_load(Path("research/test-static-docs-18.yaml").read_text(encoding="utf-8"))
    catalog = external._load_static_docs()
    for item in suite["tasks"]:
        task_id = Path(item["task"]).parent.name
        assert task_id in catalog, f"missing static_docs.yaml entry for {task_id}"
        assert catalog[task_id].get("source"), f"missing source citation for {task_id}"
        assert catalog[task_id].get("script", "").strip(), f"empty script for {task_id}"

    # End-to-end execution with 0 LLM tokens and loud error on unknown task IDs.
    repo = tmp_path / "demo-repo"
    repo.mkdir()
    task_dir = tmp_path / "sample-static-task"
    task_dir.mkdir()
    task_file = task_dir / "task.yaml"
    task_file.write_text(
        f"task:\n"
        f"  objective: Deploy sample\n"
        f"  check: ['test -f demo-repo/ok.txt']\n"
        f"sources:\n"
        f"  repositories:\n"
        f"    - {repo}\n"
        f"environment:\n"
        f"  type: shell\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        external,
        "_load_static_docs",
        lambda: {
            "sample-static-task": {
                "source": "README.md#Quickstart",
                "cwd": "demo-repo",
                "script": "echo ready > ok.txt",
            }
        },
    )
    out = tmp_path / "run-ok"
    report = external.run_external_agent("static-docs", task_file, out, model="static-docs")
    assert report["status"] == "SUCCESS"
    assert report["usage"]["total_tokens"] == 0
    assert report["cost_usd"] == 0.0
    assert (out / "static-docs.sh").is_file()
    assert (out / "workspace/demo-repo/ok.txt").read_text(encoding="utf-8").strip() == "ready"

    unknown_dir = tmp_path / "unknown-task"
    unknown_dir.mkdir()
    unknown_file = unknown_dir / "task.yaml"
    unknown_file.write_text(task_file.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(ValueError, match="no static-docs baseline entry"):
        external.run_external_agent("static-docs", unknown_file, tmp_path / "run-bad", model="x")

