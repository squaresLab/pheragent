"""Tests for ExpeL-style InsightExtractor and InsightsComponent."""

from __future__ import annotations

import json
from pathlib import Path

from pheragent.deployment.components import resolve_components
from pheragent.evaluation.episodes import ActionStep, Episode
from pheragent.evaluation.insights import (
    Insight,
    InsightBatch,
    InsightOp,
    apply_operations,
    extract_insights,
    load_insights,
    save_insights,
)


def _episode(
    episode_id: str,
    task_name: str,
    outcome: str,
    trace: list[ActionStep],
) -> Episode:
    return Episode(
        episode_id=episode_id,
        split="train",
        task_name=task_name,
        environment="shell",
        outcome=outcome,  # type: ignore[arg-type]
        check_pass=(outcome == "verified_success"),
        tools_used=["docker"],
        action_trace=trace,
        raw_run_dir=f"/tmp/{episode_id}",
    )


def test_load_and_save_insights_tolerant_of_manual_edits_and_redacts_secrets(
    tmp_path: Path,
) -> None:
    path = tmp_path / "insights.md"
    path.write_text(
        "# DevOps Insights\n\n"
        "- [4] Pull prebuilt images before building locally.\n"
        "- Hand-added rule without score.\n"
        "- [2] Never commit password=super-secret-value\n",
        encoding="utf-8",
    )
    loaded = load_insights(path)
    assert [(i.importance, i.text) for i in loaded] == [
        (4, "Pull prebuilt images before building locally."),
        (2, "Hand-added rule without score."),
        (2, "Never commit password=[REDACTED]"),
    ]

    save_insights(path, loaded)
    assert load_insights(path) == loaded


def test_apply_operations_avoids_index_shift_prunes_zero_and_sorts() -> None:
    initial = [
        Insight(importance=2, text="Rule A"),
        Insight(importance=1, text="Rule B"),
        Insight(importance=2, text="Rule C"),
    ]
    ops = [
        # Index 2 drops to 0 -> pruned at end, must NOT shift index 3 during this batch!
        InsightOp(op="DOWNVOTE", index=2),
        InsightOp(op="EDIT", index=3, text="Rule C refined"),
        InsightOp(op="UPVOTE", index=1),
        # Duplicate ADD becomes UPVOTE on Rule A; caps fresh ADDs at 2.
        InsightOp(op="ADD", text="  rule a "),
        InsightOp(op="ADD", text="Rule D"),
        InsightOp(op="ADD", text="Rule E"),
        InsightOp(op="ADD", text="Rule F exceeds cap"),
        # Out-of-range index ignored safely.
        InsightOp(op="DOWNVOTE", index=99),
    ]
    updated = apply_operations(initial, ops, max_adds=2)

    assert [(i.importance, i.text) for i in updated] == [
        (4, "Rule A"),
        (3, "Rule C refined"),
        (2, "Rule D"),
        (2, "Rule E"),
    ]


def test_extract_insights_runs_three_passes_skips_infra_and_resumes_idempotently(
    tmp_path: Path,
) -> None:
    episodes_path = tmp_path / "episodes.jsonl"
    insights_path = tmp_path / "insights.md"

    eps = [
        _episode(
            "s1/umami-ok",
            "umami",
            "verified_success",
            [
                ActionStep(sequence=1, command=["docker", "compose", "up", "-d"], exit_code=1),
                ActionStep(sequence=2, command=["python3", "-c", "fix"], exit_code=0),
            ],
        ),
        _episode(
            "s1/podinfo-fail",
            "podinfo",
            "agent_failure",
            [ActionStep(sequence=1, command=["docker", "build", "."], exit_code=1)],
        ),
        _episode(
            "s1/podinfo-ok",
            "podinfo",
            "verified_success",
            [ActionStep(sequence=1, command=["docker", "run", "-d", "podinfo"], exit_code=0)],
        ),
        _episode(
            "s1/umami-infra",
            "umami",
            "infra_failure",
            [ActionStep(sequence=1, command=["docker", "pull", "umami"], timed_out=True)],
        ),
    ]
    episodes_path.write_text(
        "\n".join(ep.model_dump_json() for ep in eps) + "\n", encoding="utf-8"
    )

    seen_modes: list[str] = []

    def fake_propose(_instructions: str, payload: dict) -> InsightBatch:
        seen_modes.append(payload["mode"])
        if payload["mode"] == "intra_trajectory_repair":
            return InsightBatch(
                operations=[InsightOp(op="ADD", text="Fix placeholder secrets before restarting.")]
            )
        if payload["mode"] == "fail_success_pair":
            # Must see the insight added by Pass 1 sequentially.
            assert len(payload["current_insights"]) == 1
            return InsightBatch(
                operations=[InsightOp(op="ADD", text="Prefer official prebuilt images.")]
            )
        return InsightBatch(operations=[InsightOp(op="UPVOTE", index=1)])

    insights, calls = extract_insights(episodes_path, insights_path, propose=fake_propose)
    # Pass 1 ran ONLY on verified_success with failure span (umami-ok), NOT podinfo-fail or infra!
    assert seen_modes == ["intra_trajectory_repair", "fail_success_pair", "cross_task_successes"]
    assert calls == 3
    assert [(i.importance, i.text) for i in insights] == [
        (3, "Fix placeholder secrets before restarting."),
        (2, "Prefer official prebuilt images."),
    ]

    # Re-running incrementally makes 0 calls; InsightsComponent strips [N] scores cleanly.
    _, second_calls = extract_insights(episodes_path, insights_path, propose=fake_propose)
    assert second_calls == 0

    (comp,) = resolve_components([f"insights:{insights_path}"])
    rendered = comp.instructions()
    assert "- Fix placeholder secrets before restarting." in rendered
    assert "[3]" not in rendered


def test_extract_insights_appends_lineage_incrementally_and_preserves_history_on_rebuild(
    tmp_path: Path,
) -> None:
    episodes_path = tmp_path / "episodes.jsonl"
    insights_path = tmp_path / "insights.md"
    lineage_path = tmp_path / "insights-lineage.jsonl"

    initial_eps = [
        _episode(
            "s1/umami-ok",
            "umami",
            "verified_success",
            [
                ActionStep(sequence=1, command=["docker", "compose", "up", "-d"], exit_code=1),
                ActionStep(sequence=2, command=["python3", "-c", "fix"], exit_code=0),
            ],
        ),
    ]
    episodes_path.write_text(
        "\n".join(ep.model_dump_json() for ep in initial_eps) + "\n", encoding="utf-8"
    )

    def fake_propose(_instructions: str, payload: dict) -> InsightBatch:
        if payload["mode"] == "intra_trajectory_repair" and not payload["current_insights"]:
            return InsightBatch(
                operations=[InsightOp(op="ADD", text="Verify live endpoints after startup.")]
            )
        return InsightBatch(operations=[InsightOp(op="UPVOTE", index=1)])

    extract_insights(episodes_path, insights_path, model="test-model", propose=fake_propose)
    records = [json.loads(line) for line in lineage_path.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 1
    gen1 = records[0]["generation_id"]
    assert records[0]["step"] == 1
    assert records[0]["mode"] == "intra_trajectory_repair"
    assert records[0]["source_episodes"] == ["s1/umami-ok"]
    assert records[0]["source_tasks"] == ["umami"]
    assert records[0]["before_count"] == 0
    assert records[0]["after_count"] == 1
    assert records[0]["snapshot"] == [
        {"importance": 2, "text": "Verify live endpoints after startup."}
    ]

    # Add a second trajectory and extract incrementally -> same generation_id, step increments.
    second_ep = _episode(
        "s1/caddy-ok",
        "caddy",
        "verified_success",
        [
            ActionStep(sequence=1, command=["caddy", "start"], exit_code=1),
            ActionStep(sequence=2, command=["caddy", "run"], exit_code=0),
        ],
    )
    with episodes_path.open("a", encoding="utf-8") as handle:
        handle.write(second_ep.model_dump_json() + "\n")

    extract_insights(episodes_path, insights_path, model="test-model", propose=fake_propose)
    records = [json.loads(line) for line in lineage_path.read_text(encoding="utf-8").splitlines()]
    # Added: Pass 1 for caddy-ok + Pass 3 batch for (umami-ok, caddy-ok).
    assert len(records) == 3
    assert [r["generation_id"] for r in records] == [gen1, gen1, gen1]
    assert [r["step"] for r in records] == [1, 2, 3]
    assert records[2]["mode"] == "cross_task_successes"
    assert records[2]["source_tasks"] == ["umami", "caddy"]
    assert records[2]["snapshot"][0]["importance"] == 4

    # Rebuilding starts a new generation_id without erasing prior lineage history.
    extract_insights(
        episodes_path, insights_path, model="test-model-2", rebuild=True, propose=fake_propose
    )
    all_records = [
        json.loads(line) for line in lineage_path.read_text(encoding="utf-8").splitlines()
    ]
    assert len(all_records) == 6
    gen2 = all_records[3]["generation_id"]
    assert gen2 != gen1
    assert [r["generation_id"] for r in all_records[:3]] == [gen1, gen1, gen1]
    assert [r["generation_id"] for r in all_records[3:]] == [gen2, gen2, gen2]
    assert [r["step"] for r in all_records[3:]] == [1, 2, 3]
    assert all_records[3]["model"] == "test-model-2"
