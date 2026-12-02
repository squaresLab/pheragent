"""Tests for deterministic episodes.jsonl extraction and repair-span slicing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pheragent.deployment.history import RunHistory
from pheragent.evaluation.episodes import (
    ActionStep,
    extract_episode,
    extract_repair_spans,
    sync_episodes,
)


def _write_run(
    run_dir: Path,
    *,
    split: str = "train",
    status: str = "SUCCESS",
    check_pass: bool | None = True,
    timed_out: bool = False,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "task.json").write_text(
        json.dumps(
            {
                "task": {"objective": "Deploy demo"},
                "sources": {"repositories": ["demo"]},
                "environment": {"type": "shell"},
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "eval-metrics.json").write_text(
        json.dumps(
            {
                "run_name": run_dir.name,
                "task_name": "umami",
                "split": split,
                "status": status,
                "check_pass": check_pass,
                "runbook_replay_pass": False,
                "cycles": 10,
                "total_tokens": 50000,
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "workspace.diff").write_text(
        "--- a/docker-compose.yml\n+++ b/docker-compose.yml\n+APP_SECRET=secret-val\n",
        encoding="utf-8",
    )
    history = RunHistory(run_dir)
    history.append(
        "shell_result",
        iteration=1,
        command=["docker", "compose", "up", "-d"],
        working_directory="umami",
        state_changing=True,
        exit_code=1 if not timed_out else None,
        result={
            "status": "command_failed",
            "execution": {
                "exit_code": 1 if not timed_out else None,
                "stdout": "",
                "stderr": "APP_SECRET placeholder error",
                "timed_out": timed_out,
            },
        },
    )
    if not timed_out:
        history.append(
            "shell_result",
            iteration=2,
            command=["curl", "-fsS", "http://localhost:3000/api/heartbeat"],
            working_directory="umami",
            state_changing=False,
            exit_code=0,
            result={
                "status": "succeeded",
                "execution": {"exit_code": 0, "stdout": '{"ok":true}', "stderr": ""},
            },
        )


def test_extract_episode_builds_compact_record_and_classifies_outcomes(tmp_path: Path) -> None:
    ok_dir = tmp_path / "train" / "suite-1" / "baseline__umami__t1"
    _write_run(ok_dir, split="train", status="SUCCESS", check_pass=True)
    ep = extract_episode(ok_dir)

    assert ep.episode_id == "suite-1/baseline__umami__t1"
    assert ep.split == "train"
    assert ep.task_name == "umami"
    assert ep.outcome == "verified_success"
    assert ep.tools_used == ["curl", "docker"]
    assert len(ep.action_trace) == 2
    assert "secret-val" not in ep.workspace_diff
    assert ep.raw_run_dir == str(ok_dir.resolve())

    timeout_dir = tmp_path / "train" / "suite-1" / "baseline__umami__t2"
    _write_run(
        timeout_dir, split="train", status="BUDGET_EXHAUSTED", check_pass=False, timed_out=True
    )
    assert extract_episode(timeout_dir).outcome == "infra_failure"

    fail_dir = tmp_path / "train" / "suite-1" / "baseline__umami__t3"
    _write_run(fail_dir, split="train", status="FAILED", check_pass=False)
    assert extract_episode(fail_dir).outcome == "agent_failure"

    # Model transport error, OOM (exit 137), and disk-full are classified as infra_failure.
    api_err_dir = tmp_path / "train" / "suite-1" / "baseline__umami__t4"
    _write_run(api_err_dir, split="train", status="FAILED", check_pass=False)
    RunHistory(api_err_dir).append("model_error", iteration=3, reason="502 Bad Gateway")
    assert extract_episode(api_err_dir).outcome == "infra_failure"

    oom_dir = tmp_path / "train" / "suite-1" / "baseline__umami__t5"
    _write_run(oom_dir, split="train", status="FAILED", check_pass=False)
    RunHistory(oom_dir).append(
        "shell_result",
        iteration=3,
        command=["docker", "build", "."],
        exit_code=137,
        result={"execution": {"exit_code": 137, "stderr": "Killed"}},
    )
    assert extract_episode(oom_dir).outcome == "infra_failure"


def test_extract_episode_rejects_val_and_test_trajectories(tmp_path: Path) -> None:
    test_dir = tmp_path / "test" / "suite-1" / "baseline__dhis2__t1"
    _write_run(test_dir, split="test")
    with pytest.raises(ValueError, match="non-train"):
        extract_episode(test_dir)

    disguised_val = tmp_path / "val" / "suite-1" / "baseline__minio__t1"
    _write_run(disguised_val, split="train")
    with pytest.raises(ValueError, match="non-train"):
        extract_episode(disguised_val)


def test_sync_episodes_is_append_only_and_idempotent(tmp_path: Path) -> None:
    train_root = tmp_path / "train"
    _write_run(train_root / "suite-1" / "baseline__umami__t1")
    out = tmp_path / "experience" / "episodes.jsonl"

    assert sync_episodes(train_root, out) == 1
    assert sync_episodes(train_root, out) == 0

    _write_run(train_root / "suite-1" / "baseline__podinfo__t1")
    assert sync_episodes(train_root, out) == 1
    assert len(out.read_text(encoding="utf-8").splitlines()) == 2


def test_extract_repair_spans_keeps_read_commands_and_merges_overlaps() -> None:
    trace = [
        ActionStep(sequence=1, command=["ls"], exit_code=0),
        ActionStep(
            sequence=2, command=["docker", "compose", "up", "-d"], exit_code=1, state_changing=True
        ),
        ActionStep(
            sequence=3, command=["docker", "compose", "logs"], exit_code=0, state_changing=False
        ),
        ActionStep(
            sequence=4,
            command=["sed", "-n", "1,20p", "compose.yml"],
            exit_code=0,
            state_changing=False,
        ),
        ActionStep(sequence=5, command=["python3", "-c", "fix"], exit_code=1, state_changing=True),
        ActionStep(
            sequence=6, command=["python3", "-c", "fix2"], exit_code=0, state_changing=True
        ),
        ActionStep(
            sequence=7, command=["docker", "compose", "up", "-d"], exit_code=0, state_changing=True
        ),
        ActionStep(
            sequence=8, command=["curl", "http://localhost:3000"], exit_code=0, state_changing=False
        ),
    ]
    spans = extract_repair_spans(trace, window=4)

    # Failure at idx=1 (seq 2) and failure at idx=4 (seq 5) overlap -> merged into one span
    # covering read-only inspection (seq 3, 4) AND the actual fix (seq 6, 7, 8).
    assert len(spans) == 1
    assert [s.sequence for s in spans[0]] == [2, 3, 4, 5, 6, 7, 8]


def test_sync_episodes_bounds_large_diffs_and_handles_unicode_line_separators(
    tmp_path: Path,
) -> None:
    from pheragent.evaluation.insights import _load_train_episodes

    run_dir = tmp_path / "train" / "suite-1" / "baseline__uptime-kuma-native__t1"
    _write_run(run_dir)
    # Include both oversized content (>8k) and Unicode line separators (\x85, \u2028) that
    # str.splitlines() would split mid-JSON if JSONL were not read line-by-line on '\n'.
    (run_dir / "workspace.diff").write_text(
        "diff header\x85middle\u2028" + ("x" * 20_000), encoding="utf-8"
    )
    out = tmp_path / "experience" / "episodes.jsonl"

    assert sync_episodes(tmp_path / "train", out) == 1
    assert sync_episodes(tmp_path / "train", out) == 0
    episodes = _load_train_episodes(out)
    assert len(episodes) == 1
    assert len(episodes[0].workspace_diff) < 8_200
    assert "truncated at 8,000 chars" in episodes[0].workspace_diff
