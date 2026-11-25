"""Reflexion-style self-reflection for failed training trials (Shinn et al. 2023)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, Field

from ..deployment.history import RunHistory
from ..deployment.llm import LLMClient
from .episodes import _build_action_trace, _classify_outcome, _load_json

# Adapted directly from Reflexion (Shinn et al., 2023) / ExpeL (Zhao et al., 2023).
_REFLEXION_INSTRUCTIONS = (
    "You are an advanced reasoning agent that can improve based on self reflection.\n"
    "You will be given a previous deployment trial in which you had access to a shell or\n"
    "Kubernetes environment and a task to complete. You were unsuccessful in completing the\n"
    "task because the final check failed, you hit an error, or you ran out of steps.\n"
    "In a few sentences, diagnose the concrete root cause of failure and devise a new, concise,\n"
    "high-level plan that aims to mitigate the same failure on the next attempt.\n"
    "Use complete sentences. Do not invent tools or files that were not observed."
)


class ReflectionOutput(BaseModel):
    reflection: str = Field(min_length=1)


def reflect_on_run(
    run_dir: Path,
    past_reflections: Sequence[str],
    *,
    model: str,
) -> str | None:
    """Generate one concise self-reflection for a failed trial, skipping infra failures."""
    metrics = _load_json(run_dir / "eval-metrics.json")
    events = RunHistory(run_dir).events()
    trace = _build_action_trace(events)
    if _classify_outcome(metrics, events, trace) == "infra_failure":
        return None
    task_data = _load_json(run_dir / "task.json")
    payload = {
        "task_objective": (task_data.get("task") or {}).get("objective", ""),
        "final_status": metrics.get("status"),
        "check_pass": metrics.get("check_pass"),
        "past_reflections": list(past_reflections),
        "failed_trajectory": [step.model_dump() for step in trace[-25:]],
    }
    output, _usage = LLMClient(model=model).complete(
        ReflectionOutput,
        instructions=_REFLEXION_INSTRUCTIONS,
        payload=payload,
        max_output_tokens=600,
    )
    return output.reflection.strip()
