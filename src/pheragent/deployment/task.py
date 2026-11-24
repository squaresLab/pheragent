"""Contracts for a deployment task and one agent decision."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SourceLocation(StrictModel):
    location: str
    revision: str | None = None


class TaskSources(StrictModel):
    repositories: list[str | SourceLocation] = Field(default_factory=list)
    documentation: list[str | SourceLocation] = Field(default_factory=list)


class Target(StrictModel):
    type: Literal["shell", "kubernetes"]
    kubeconfig: Path | None = None
    context: str | None = None
    sandbox: bool = False

    @model_validator(mode="after")
    def require_kubernetes_context(self) -> Target:
        if self.type == "kubernetes" and not self.context:
            raise ValueError("Kubernetes tasks require environment.context")
        return self


class Constraints(StrictModel):
    allow_new_infrastructure: bool = False
    allow_destructive_actions: bool = False
    allowed_namespaces: list[str] = Field(default_factory=list)


class Budgets(StrictModel):
    max_cycles: int = Field(default=30, gt=0)
    max_runtime_minutes: int = Field(default=60, gt=0)


class TaskGoal(StrictModel):
    objective: str = Field(min_length=1)
    check: list[str] = Field(default_factory=list)


class TaskInput(StrictModel):
    value: str | None = None
    from_env: str | None = None
    from_file: Path | None = None
    sensitive: bool = False

    @model_validator(mode="after")
    def require_one_source(self) -> TaskInput:
        sources = [self.value is not None, self.from_env is not None, self.from_file is not None]
        if sum(sources) != 1:
            raise ValueError("input needs exactly one of value, from_env, or from_file")
        if self.sensitive and self.value is not None:
            raise ValueError("sensitive inputs cannot be stored inline")
        return self


class InputRequest(StrictModel):
    name: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_]*$")
    prompt: str = Field(min_length=1)
    sensitive: bool = False


class DeploymentTask(StrictModel):
    task: TaskGoal
    sources: TaskSources
    environment: Target
    constraints: Constraints = Field(default_factory=Constraints)
    budgets: Budgets = Field(default_factory=Budgets)
    inputs: dict[str, TaskInput] = Field(default_factory=dict)

    @model_validator(mode="after")
    def require_sources(self) -> DeploymentTask:
        if not self.sources.repositories and not self.sources.documentation:
            raise ValueError("at least one repository or documentation source is required")
        return self


class Decision(StrictModel):
    action: Literal["shell", "ask", "record", "finish"]
    reason: str = Field(min_length=1)
    command: list[str] = Field(default_factory=list)
    working_directory: str | None = None
    component: str | None = None
    deployed: bool | None = None
    evidence_events: list[int] = Field(default_factory=list)
    verification_events: list[int] = Field(default_factory=list)
    human_action: str | None = None
    required_inputs: list[InputRequest] = Field(default_factory=list)
    stdin_input: str | None = Field(default=None, pattern=r"^[A-Za-z][A-Za-z0-9_]*$")

    @model_validator(mode="after")
    def validate_action(self) -> Decision:
        if self.action == "shell" and not self.command:
            raise ValueError("shell action requires command")
        if self.action == "ask":
            if not self.required_inputs:
                raise ValueError("ask action requires required_inputs")
            names = [item.name for item in self.required_inputs]
            if len(names) != len(set(names)):
                raise ValueError("required input names must be distinct")
        if self.action == "record":
            if not self.component or self.deployed is None:
                raise ValueError("record action requires component and deployed")
            if self.deployed is True and not self.evidence_events:
                raise ValueError("deployed component requires evidence_events")
            if self.verification_events and not set(self.verification_events) <= set(
                self.evidence_events
            ):
                raise ValueError("verification_events must be included in evidence_events")
            if self.deployed is False and not self.human_action:
                raise ValueError("not deployed component requires human_action")
        return self
