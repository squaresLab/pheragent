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
