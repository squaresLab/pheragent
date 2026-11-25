"""ExpeL-style sequential DevOps insight extraction from training episodes."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from ..deployment.llm import DEFAULT_MODEL, LLMClient
from ..deployment.redaction import redact_secrets
from .episodes import Episode, extract_repair_spans

_INSIGHT_LINE = re.compile(r"^\s*-\s*(?:\[(?P<score>\d+)\]\s*)?(?P<text>.+?)\s*$")
_MAX_ADDS_PER_CALL = 2

_EXTRACTOR_INSTRUCTIONS = (
    "You maintain a concise, high-signal list of general DevOps deployment insights.\n"
    "Given the current numbered insights and new training evidence (repair spans from a\n"
    "verified deployment, a same-task fail/success pair, or a batch of verified successes),\n"
    "return structured operations to refine the list:\n"
    "- UPVOTE (index): existing insight is confirmed here (+1 importance).\n"
    "- EDIT (index, text): generalize or sharpen an existing insight (+1 importance).\n"
    "- DOWNVOTE (index): ONLY if the evidence contradicts the insight or shows it caused\n"
    "  harm (-1 importance; removed at 0). Leave unrelated tool-specific insights untouched.\n"
    "- ADD (text): add a genuinely new reusable rule (starts at importance 2; at most 2 ADDs).\n"
    "Rules:\n"
    "1. Prefer UPVOTE or EDIT over ADD whenever a similar rule already exists.\n"
    "2. Stay within the soft max_insights target; keep every rule to one actionable sentence\n"
    "   in 'When X, do Y' form.\n"
    "3. Never name specific training apps, repos, ports, or repo-specific variable names\n"
    "   (standard tool flags like --server-side or KUBECONFIG are fine)."
)


class Insight(BaseModel):
    importance: int = Field(default=2, ge=1)
    text: str = Field(min_length=1)


class InsightOp(BaseModel):
    op: Literal["ADD", "EDIT", "UPVOTE", "DOWNVOTE"]
    index: int | None = None
    text: str | None = None


class InsightBatch(BaseModel):
    operations: list[InsightOp] = Field(default_factory=list)


Proposer = Callable[[str, dict], InsightBatch]


def load_insights(path: Path) -> list[Insight]:
    """Parse human-editable insights.md (- [N] text or plain - text bullets)."""
    if not path.is_file():
        return []
    items: list[Insight] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        match = _INSIGHT_LINE.match(line)
        if not match:
            continue
        score = int(match.group("score")) if match.group("score") else 2
        text = redact_secrets(match.group("text")).strip()
        if score > 0 and text:
            items.append(Insight(importance=score, text=text))
    return items


def save_insights(path: Path, insights: Sequence[Insight]) -> None:
    """Write insights.md in plain human-readable Markdown sorted by importance."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# DevOps Insights", ""]
    lines.extend(f"- [{item.importance}] {redact_secrets(item.text).strip()}" for item in insights)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def apply_operations(
    insights: Sequence[Insight],
    operations: Sequence[InsightOp],
    *,
    max_adds: int = _MAX_ADDS_PER_CALL,
) -> list[Insight]:
    """Apply ExpeL operators deterministically without mid-batch index shifting."""
    scores = [item.importance for item in insights]
    texts = [item.text for item in insights]
    by_norm = {_norm(text): idx for idx, text in enumerate(texts)}
    added: list[Insight] = []
    adds_used = 0

    for op in operations:
        if op.op == "ADD":
            clean = redact_secrets((op.text or "").strip())
            if not clean:
                continue
            key = _norm(clean)
            if key in by_norm:
                scores[by_norm[key]] += 1
            elif adds_used < max_adds:
                added.append(Insight(importance=2, text=clean))
                adds_used += 1
            continue

        idx = (op.index or 0) - 1
        if not (0 <= idx < len(texts)):
            continue
        if op.op == "UPVOTE":
            scores[idx] += 1
        elif op.op == "DOWNVOTE":
            scores[idx] -= 1
        elif op.op == "EDIT":
            clean = redact_secrets((op.text or "").strip())
            if clean:
                texts[idx] = clean
                scores[idx] += 1

    merged = [
        Insight(importance=score, text=text)
        for score, text in zip(scores, texts, strict=True)
        if score > 0
    ] + added
    return sorted(merged, key=lambda item: item.importance, reverse=True)


def extract_insights(
    episodes_path: Path,
    insights_path: Path,
    *,
    model: str = DEFAULT_MODEL,
    batch_size: int = 4,
    max_insights: int = 25,
    rebuild: bool = False,
    propose: Proposer | None = None,
) -> tuple[list[Insight], int]:
    """Run sequential 3-pass ExpeL insight extraction over train episodes.jsonl."""
    episodes = _load_train_episodes(episodes_path)
    state_path = insights_path.with_name(f"{insights_path.stem}-state.json")
    insights = [] if rebuild else load_insights(insights_path)
    processed: set[str] = set() if rebuild else _load_processed(state_path)
    call = propose or _default_proposer(model)

    work_items = _build_passes(episodes, batch_size=batch_size)
    calls_made = 0
    for key, mode, evidence in work_items:
        if key in processed:
            continue
        payload = {
            "mode": mode,
            "max_insights": max_insights,
            "current_insights": [
                {"index": i, "importance": item.importance, "text": item.text}
                for i, item in enumerate(insights, start=1)
            ],
            "evidence": evidence,
        }
        batch = call(_EXTRACTOR_INSTRUCTIONS, payload)
        insights = apply_operations(insights, batch.operations)
        processed.add(key)
        calls_made += 1
        save_insights(insights_path, insights)
        _save_processed(state_path, processed)

    if not insights_path.exists():
        save_insights(insights_path, insights)
    return insights, calls_made


def _build_passes(episodes: Sequence[Episode], *, batch_size: int) -> list[tuple[str, str, dict]]:
    usable = [ep for ep in episodes if ep.outcome != "infra_failure"]
    successes = [ep for ep in usable if ep.outcome == "verified_success"]
    failures = [ep for ep in usable if ep.outcome == "agent_failure"]
    work: list[tuple[str, str, dict]] = []

    # Pass 1: Proven intra-trajectory repair spans (verified_success only).
    for ep in successes:
        spans = extract_repair_spans(ep.action_trace, window=6)
        if spans:
            work.append(
                (
                    f"repair:{ep.episode_id}",
                    "intra_trajectory_repair",
                    {
                        "environment": ep.environment,
                        "tools_used": ep.tools_used,
                        "repair_spans": [[s.model_dump() for s in span] for span in spans],
                        "workspace_diff": ep.workspace_diff[:2000],
                    },
                )
            )

    # Pass 2: Same-task (agent_failure, verified_success) contrast pairs.
    succ_by_task: dict[str, Episode] = {}
    for ep in successes:
        succ_by_task.setdefault(ep.task_name, ep)
    for fail_ep in failures:
        succ_ep = succ_by_task.get(fail_ep.task_name)
        if succ_ep:
            work.append(
                (
                    f"pair:{fail_ep.episode_id}|{succ_ep.episode_id}",
                    "fail_success_pair",
                    {
                        "environment": succ_ep.environment,
                        "failed_trace": _compact_trace(fail_ep),
                        "succeeded_trace": _compact_trace(succ_ep),
                    },
                )
            )

    # Pass 3: Cross-task verified_success batches (distinct tasks, sampled without replacement).
    distinct = list(succ_by_task.values())
    for start in range(0, len(distinct), batch_size):
        chunk = distinct[start : start + batch_size]
        if len(chunk) < 2:
            continue
        ids = ",".join(ep.episode_id for ep in chunk)
        work.append(
            (
                f"batch:{ids}",
                "cross_task_successes",
                {
                    "trajectories": [
                        {
                            "environment": ep.environment,
                            "tools_used": ep.tools_used,
                            "trace": _compact_trace(ep),
                        }
                        for ep in chunk
                    ]
                },
            )
        )
    return work


def _compact_trace(ep: Episode) -> list[dict]:
    return [
        {
            "command": step.command,
            "exit_code": step.exit_code,
            "state_changing": step.state_changing,
            "output": step.output_excerpt[:240],
        }
        for step in ep.action_trace
    ]


def _default_proposer(model: str) -> Proposer:
    client = LLMClient(model=model)

    def _call(instructions: str, payload: dict) -> InsightBatch:
        result, _usage = client.complete(
            InsightBatch,
            instructions=instructions,
            payload=payload,
            max_output_tokens=1500,
        )
        return result

    return _call


def _load_train_episodes(path: Path) -> list[Episode]:
    if not path.is_file():
        raise FileNotFoundError(f"episodes file not found: {path}")
    episodes: list[Episode] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        ep = Episode.model_validate_json(line)
        if ep.split != "train":
            raise ValueError(f"refusing non-train episode {ep.episode_id} ({ep.split!r})")
        episodes.append(ep)
    return episodes


def _load_processed(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    return set(json.loads(path.read_text(encoding="utf-8")).get("processed", []))


def _save_processed(path: Path, processed: set[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"processed": sorted(processed)}, indent=2) + "\n", encoding="utf-8"
    )


def _norm(text: str) -> str:
    return " ".join(text.casefold().split())
