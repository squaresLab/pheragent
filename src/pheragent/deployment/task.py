"""Contracts for a deployment task and one agent decision."""

from __future__ import annotations

import shlex
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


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

    @field_validator("check", mode="after")
    @classmethod
    def normalize_check(cls, value: list[str]) -> list[str]:
        """Normalize legacy single-argv check lists (e.g. README form) into shell command strings."""
        cleaned = [item.strip() for item in value if item and item.strip()]
        if len(cleaned) > 1 and all(not any(ch.isspace() for ch in item) for item in cleaned):
            return [shlex.join(cleaned)]
        return cleaned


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
    kind: Literal["text", "choice", "confirm", "file", "secret"] = "text"
    sensitive: bool = False
    default: str | None = None
    choices: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_request(self) -> InputRequest:
        if self.kind == "secret":
            self.sensitive = True
        if self.sensitive and self.default is not None:
            raise ValueError("sensitive inputs cannot declare a default value")
        if self.kind == "choice" and not self.choices:
            raise ValueError("choice inputs require at least one option in choices")
        if self.kind == "choice" and self.default is not None and self.default not in self.choices:
            raise ValueError("choice default must be one of choices")
        if self.kind == "confirm" and self.default is not None:
            normalized = self.default.strip().lower()
            if normalized not in {"true", "false", "yes", "no", "y", "n"}:
                raise ValueError("confirm default must be true/false or yes/no")
            self.default = "true" if normalized in {"true", "yes", "y"} else "false"
        return self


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


MAX_COMMANDS_PER_TURN = 6
_MAX_WORKING_DIR_LENGTH = 200
_FORBIDDEN_WORKING_DIR_CHARS = set("{}[]\"'\n\r\t")


class Decision(StrictModel):
    action: Literal["shell", "ask", "finish"]
    reason: str = Field(min_length=1)
    working_directory: str | None = None
    commands: list[list[str]] = Field(default_factory=list)
    deployed: bool | None = None
    verification_events: list[int] = Field(default_factory=list)
    required_inputs: list[InputRequest] = Field(default_factory=list)

    @property
    def command(self) -> list[str]:
        """First command in commands for single-command callers."""
        return self.commands[0] if self.commands else []

    def shell_commands(self) -> list[list[str]]:
        """Return the normalized argv list(s) to run for a shell decision."""
        return list(self.commands)

    @model_validator(mode="before")
    @classmethod
    def normalize_legacy_command(cls, data):
        if isinstance(data, dict) and "command" in data:
            copied = dict(data)
            legacy = copied.pop("command")
            if legacy:
                if copied.get("commands"):
                    raise ValueError("specify either command or commands, not both")
                copied["commands"] = [legacy]
            return copied
        return data

    @model_validator(mode="after")
    def validate_action(self) -> Decision:
        if self.working_directory is not None:
            wd = self.working_directory
            if (
                len(wd) > _MAX_WORKING_DIR_LENGTH
                or any(ch in _FORBIDDEN_WORKING_DIR_CHARS for ch in wd)
                or not wd.isascii()
            ):
                raise ValueError(
                    "working_directory must be a short relative ASCII path inside the workspace"
                )
        if self.action == "shell":
            if not self.commands:
                raise ValueError("shell action requires commands")
            if len(self.commands) > MAX_COMMANDS_PER_TURN:
                raise ValueError(
                    f"shell action accepts at most {MAX_COMMANDS_PER_TURN} commands per turn"
                )
            if any(not item for item in self.commands):
                raise ValueError("each command in commands must be nonempty")
        if self.action == "ask":
            if not self.required_inputs:
                raise ValueError("ask action requires required_inputs")
            names = [item.name for item in self.required_inputs]
            if len(names) != len(set(names)):
                raise ValueError("required input names must be distinct")
        return self
