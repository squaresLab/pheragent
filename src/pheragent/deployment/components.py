"""Composable optional components for HerAgent's deployment loop."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from .history import RunHistory
from .redaction import redact_secrets
from .task import Decision

_PLAN_INSTRUCTIONS = """Deployment checklist (plan.md):
Before changing the target, use a shell action to write a short, ordered checklist in plan.md.
Create plan.md once after initial inspection and update it only at major milestones or route
changes rather than after every command. Start with the steps supported by the deployment sources
and refine them as you learn. Pair each component or aggregate deployment step with a separate
verification step that checks its required components; include an end-to-end check when the task
requires one. Use - [ ] and - [x]. Check off a deployment step only after its action succeeds,
and a verification step only after runtime evidence passes; cite the relevant event number. Keep
completed steps, add or revise unfinished steps when evidence changes the route, and leave
blocked steps unchecked while pursuing other actionable work. The plan is a checklist, not a
summary of current state or recent output. Edit it only with a shell action, using its path from
the plan context. Keep secrets and raw output out of plan.md."""

_HISTORY_INSTRUCTIONS = """Recent history:
The context supplies a sliding window of recent decisions with their results. Recent history is
a window, not the complete run record."""

_BUDGET_INSTRUCTIONS = """Budget finalization:
The final request is reserved for finalization. With one request left, do not run another shell
command: emit finish with deployed=true and verification_events if verified, or deployed=false
with reason stating what is blocked and the required human step."""

_REFLECTION_INSTRUCTIONS = """Past reflections from earlier failed attempts on this task:
Review past_reflections before acting. Avoid repeating the failed approaches diagnosed there
and follow the revised plan."""


@dataclass(slots=True)
class TurnContext:
    output: Path
    history: RunHistory
    iteration: int
    requests_left: int
    remaining_seconds: float


class HarnessComponent:
    """Base class for an optional, self-contained deployment harness component."""

    name: str = "component"

    def instructions(self) -> str:
        return ""

    def on_start(self, output: Path, history: RunHistory) -> None:
        return None

    def before_turn(self, ctx: TurnContext, payload: dict) -> None:
        return None

    def before_shell(self, ctx: TurnContext) -> None:
        return None

    def after_shell(
        self, ctx: TurnContext, decision: Decision, result: dict, event_fields: dict
    ) -> None:
        return None

    def after_shell_logged(self, ctx: TurnContext) -> None:
        return None

    def on_report(self, report: dict) -> None:
        return None


class PlanComponent(HarnessComponent):
    """Tracks an agent-edited markdown checklist in plan.md."""

    name = "plan"

    def __init__(self) -> None:
        self._plan_before = ""

    def instructions(self) -> str:
        return _PLAN_INSTRUCTIONS

    def on_start(self, output: Path, history: RunHistory) -> None:
        workspace_plan = output / "workspace" / "plan.md"
        artifact_plan = output / "plan.md"
        workspace_plan.parent.mkdir(parents=True, exist_ok=True)
        _plan_text(workspace_plan)
        _plan_text(artifact_plan)
        latest = history.latest_plan()
        workspace_plan.write_text(latest, encoding="utf-8")
        artifact_plan.write_text(latest, encoding="utf-8")

    def before_turn(self, ctx: TurnContext, payload: dict) -> None:
        path = ctx.output / "workspace" / "plan.md"
        payload["plan"] = {"path": str(path), "content": _plan_text(path)}

    def before_shell(self, ctx: TurnContext) -> None:
        self._plan_before = _plan_text(ctx.output / "workspace" / "plan.md")

    def after_shell_logged(self, ctx: TurnContext) -> None:
        workspace_plan = ctx.output / "workspace" / "plan.md"
        plan_after = _plan_text(workspace_plan)
        if plan_after != self._plan_before:
            _save_plan(
                ctx.history,
                workspace_plan,
                ctx.output / "plan.md",
                plan_after,
                iteration=ctx.iteration,
                previous=self._plan_before,
            )

    def on_report(self, report: dict) -> None:
        report["plan"] = "plan.md"


class RecentHistoryComponent(HarnessComponent):
    """Supplies a sliding window of recent decision-result pairs."""

    def __init__(self, limit: int = 10) -> None:
        self.limit = limit
        self.name = f"recent_history:{limit}"

    def instructions(self) -> str:
        return _HISTORY_INSTRUCTIONS if self.limit > 0 else ""

    def before_turn(self, ctx: TurnContext, payload: dict) -> None:
        if self.limit > 0:
            payload["recent_history"] = ctx.history.recent_decisions(limit=self.limit)


class RepeatGuardComponent(HarnessComponent):
    """Warns the model when the exact same command and output repeat."""

    def __init__(self, limit: int = 3) -> None:
        self.limit = limit
        self.name = f"repeat_guard:{limit}"
        self._counts: dict[str, int] = {}

    def on_start(self, output: Path, history: RunHistory) -> None:
        self._counts = _repeat_counts(history)

    def after_shell(
        self, ctx: TurnContext, decision: Decision, result: dict, event_fields: dict
    ) -> None:
        key = _repeat_key(decision, result)
        event_fields["repeat_key"] = key
        self._counts[key] = self._counts.get(key, 0) + 1
        if self._counts[key] >= self.limit:
            result["repeat_limit"] = (
                f"This command produced the same result {self.limit} times. "
                "Change the state or approach, "
                "or finish with deployed=false and explain the required human step in reason."
            )


class BudgetComponent(HarnessComponent):
    """Exposes remaining request/time budget and finalization nudges."""

    name = "budget"

    def instructions(self) -> str:
        return _BUDGET_INSTRUCTIONS

    def before_turn(self, ctx: TurnContext, payload: dict) -> None:
        payload["remaining_budget"] = {
            "requests": ctx.requests_left,
            "seconds": int(ctx.remaining_seconds),
        }
        if ctx.requests_left == 1:
            payload["finalization"] = (
                "Final request: emit finish now with deployed=true and verification_events "
                "or deployed=false with reason stating the required human step. "
                "Do not run another shell command."
            )


class ReflectionComponent(HarnessComponent):
    """Injects Reflexion notes from earlier failed training trials on the same task."""

    name = "reflexion"

    def __init__(self, reflections: Sequence[str]) -> None:
        self.reflections = tuple(reflections)

    def instructions(self) -> str:
        return _REFLECTION_INSTRUCTIONS if self.reflections else ""

    def before_turn(self, ctx: TurnContext, payload: dict) -> None:
        if self.reflections:
            payload["past_reflections"] = list(self.reflections)


class InsightsComponent(HarnessComponent):
    """Injects distilled DevOps insights from an insights.md file into instructions."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.name = f"insights:{path}"

    def instructions(self) -> str:
        if not self.path.is_file():
            raise FileNotFoundError(f"insights file not found: {self.path}")
        rules = [
            re.sub(r"^\s*-\s*(?:\[\d+\]\s*)?", "- ", line).strip()
            for line in self.path.read_text(encoding="utf-8").splitlines()
            if line.lstrip().startswith("- ")
        ]
        if not rules:
            return ""
        return "Learned DevOps insights (apply when relevant):\n" + "\n".join(rules)


def default_components() -> tuple[HarnessComponent, ...]:
    """Return a fresh tuple of the default HerAgent harness components."""
    return (
        PlanComponent(),
        RecentHistoryComponent(limit=10),
        RepeatGuardComponent(limit=3),
        BudgetComponent(),
    )


def resolve_components(specs: Sequence[str]) -> tuple[HarnessComponent, ...]:
    """Build HarnessComponent instances from names like 'plan' or 'recent_history:10'."""
    resolved: list[HarnessComponent] = []
    for raw in specs:
        name, _, arg = raw.strip().partition(":")
        if name == "plan":
            resolved.append(PlanComponent())
        elif name == "recent_history":
            resolved.append(RecentHistoryComponent(limit=int(arg) if arg else 10))
        elif name == "repeat_guard":
            resolved.append(RepeatGuardComponent(limit=int(arg) if arg else 3))
        elif name == "budget":
            resolved.append(BudgetComponent())
        elif name == "insights":
            if not arg:
                raise ValueError("insights component requires a file path: insights:<path>")
            resolved.append(InsightsComponent(Path(arg)))
        else:
            raise ValueError(f"unknown harness component: {raw}")
    return tuple(resolved)


def build_instructions(base: str, components: Sequence[HarnessComponent]) -> str:
    """Compose base instructions with each enabled component's self-contained block."""
    blocks = [base.strip(), *(c.instructions().strip() for c in components)]
    return "\n\n".join(block for block in blocks if block) + "\n"


def _save_plan(
    history: RunHistory,
    workspace_path: Path,
    artifact_path: Path,
    content: str,
    *,
    iteration: int,
    previous: str,
) -> None:
    if workspace_path.is_symlink() or artifact_path.is_symlink():
        raise ValueError("plan.md must be a regular file")
    content = redact_secrets(content)
    if content != previous:
        history.append("plan_updated", iteration=iteration, source="shell", content=content)
        workspace_path.write_text(content, encoding="utf-8")
        artifact_path.write_text(content, encoding="utf-8")


def _plan_text(path: Path) -> str:
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError("plan.md must be a regular file")
    return path.read_text(encoding="utf-8") if path.exists() else ""


def _repeat_key(decision: Decision, result: dict) -> str:
    execution = result.get("execution", {})
    value = [
        decision.command,
        decision.working_directory,
        result.get("status"),
        execution.get("exit_code"),
        execution.get("stdout"),
        execution.get("stderr"),
    ]
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _repeat_counts(history: RunHistory) -> dict[str, int]:
    counts: dict[str, int] = {}
    for event in history.events():
        if event["event"] == "shell_result" and event.get("repeat_key"):
            key = event["repeat_key"]
            counts[key] = counts.get(key, 0) + 1
    return counts
