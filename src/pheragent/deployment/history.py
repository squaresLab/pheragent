"""Append-only deployment history and artifacts derived from it."""

from __future__ import annotations

import json
import os
import re
import shlex
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from .redaction import redact_field_value, redact_secrets
from .task import DeploymentTask
from .telemetry import record_event


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _redact(value):
    if isinstance(value, str):
        return redact_secrets(value)
    if isinstance(value, list):
        return [_redact(item) for item in value]
    if isinstance(value, dict):
        return {
            key: (
                redact_field_value(str(key), item)
                if isinstance(item, str)
                else _redact(item)
            )
            for key, item in value.items()
        }
    return value


def _preview_output(output: str, reference: str) -> str:
    if len(output) <= 1_200:
        return output
    lines = output.splitlines(keepends=True)
    if len(lines) > 7:
        head = "".join(lines[:2])[:400]
        tail = "".join(lines[-5:])[-800:]
        omitted_lines = len(lines) - 7
    else:
        head, tail = output[:400], output[-800:]
        omitted_lines = 0
    omitted_characters = len(output) - len(head) - len(tail)
    return (
        head + f"\n[{omitted_lines} complete lines and {omitted_characters} characters "
        f"omitted from history preview; read {reference}]\n" + tail
    )


def _turn_results(turn: dict) -> list[dict]:
    return turn["results"] if "results" in turn else [turn["result"]]


def _format_turn_feedback(turn: dict, *, compact: bool = False) -> str:
    """Format one turn's recorded result(s) as readable plain text for the model."""
    blocks: list[str] = []
    for result in _turn_results(turn):
        seq = result.get("event_sequence")
        status = result.get("status", "unknown")
        execution = result.get("execution") or {}
        command = result.get("command") or []
        header = [f"[event {seq}]" if seq is not None else "[result]", f"status={status}"]
        if execution.get("exit_code") is not None:
            header.append(f"exit={execution['exit_code']}")
        if execution.get("timed_out"):
            header.append("timed_out=true")
        if result.get("working_directory") not in (None, "."):
            header.append(f"cwd={result['working_directory']}")
        if command:
            header.append(f"cmd={shlex.join(command)}")
        lines = [" ".join(header)]
        if execution:
            if compact:
                ref = execution.get("output_log") or f"events.jsonl event {seq}"
                lines.append(f"[output omitted for retry; read {ref}]")
            else:
                stdout = execution.get("stdout", "")
                stderr = execution.get("stderr", "")
                if stdout:
                    lines.append(stdout.rstrip("\n"))
                if stderr:
                    lines.append(f"stderr: {stderr.rstrip()}")
        if result.get("reason"):
            lines.append(f"reason: {result['reason']}")
        if result.get("repeat_limit"):
            lines.append(f"repeat_limit: {result['repeat_limit']}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _comment(text: str) -> list[str]:
    return [f"# {line}" for line in redact_secrets(text).splitlines()]


def _source_location(location: str) -> str:
    parsed = urlsplit(location)
    if "@" in parsed.netloc:
        return urlunsplit(parsed._replace(netloc=parsed.netloc.rsplit("@", 1)[1]))
    return location


def _is_plan_command(event: dict) -> bool:
    command = event.get("command") or []
    return any("plan.md" in part for part in command)


def _quote_runbook_arg(part: str, workspace_prefix: str) -> str:
    if part == workspace_prefix:
        return '"$WORKSPACE"'
    if part.startswith(workspace_prefix + "/"):
        return f'"$WORKSPACE"/{shlex.quote(part[len(workspace_prefix) + 1 :])}'
    return shlex.quote(part)


def _runbook_command(event: dict, run_dir: Path) -> str | None:
    workspace_prefix = str((run_dir / "workspace").resolve())
    directory = event.get("working_directory") or "."
    dir_path = Path(directory)
    if dir_path.is_absolute():
        try:
            dir_path = dir_path.resolve().relative_to((run_dir / "workspace").resolve())
        except ValueError:
            return None
    if ".." in dir_path.parts:
        return None
    directory = str(dir_path)
    command = event.get("command") or []
    quoted_parts = [_quote_runbook_arg(part, workspace_prefix) for part in command]
    if not command or any(
        str(run_dir) in part or "[REDACTED]" in part for part in quoted_parts
    ):
        return None
    joined = " ".join(quoted_parts)
    line = f'(cd "$WORKSPACE"/{shlex.quote(directory)} && {joined})'
    return line if redact_secrets(line) == line else None


class RunHistory:
    def __init__(self, run_dir: Path):
        self.path = run_dir / "events.jsonl"
        self._sequence = sum(1 for _ in self._events())

    def append(self, event: str, **data) -> dict:
        self._sequence += 1
        record = {"sequence": self._sequence, "time": _now(), "event": event, **data}
        safe_record = _redact(json.loads(json.dumps(record, ensure_ascii=False, default=str)))
        encoded = json.dumps(safe_record, ensure_ascii=False)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(encoded + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        record_event(event, {key: value for key, value in safe_record.items() if key != "event"})
        return safe_record

    def events(self) -> list[dict]:
        return list(self._events())

    def recent_decisions(self, limit: int = 10) -> list[dict]:
        """Pair recent decisions with their recorded results."""
        recent = list(self._collect_turns().values())[-limit:] if limit > 0 else []
        seen: dict[tuple, int] = {}
        for turn in recent[:-1]:
            for result in _turn_results(turn):
                execution = result.get("execution")
                if not execution:
                    continue
                output = execution.get("stdout", "")
                command = result.get("command") or turn["decision"].get("command") or []
                key = (
                    tuple(command),
                    result.get("working_directory", turn["decision"].get("working_directory")),
                    result.get("status"),
                    execution.get("exit_code"),
                    output,
                    execution.get("stderr", ""),
                )
                if output and key in seen:
                    execution["stdout"] = f"[same output as result event {seen[key]}]"
                else:
                    seen[key] = result["event_sequence"]
                    reference = execution.get("output_log") or (
                        f"events.jsonl event {result['event_sequence']}"
                    )
                    execution["stdout"] = _preview_output(output, reference)
        return recent

    def conversation_messages(
        self,
        task_context: dict,
        *,
        limit: int | None = None,
        max_cycles: int | None = None,
        tail_notes: dict | None = None,
        compact_outputs: bool = False,
    ) -> list[dict[str, str]]:
        """Render run history as append-only user/assistant messages for KV prompt caching.

        Every prior turn stays byte-for-byte identical across iterations so provider
        prefix caches hit on the entire conversation history.
        """
        collected, initial_notes = self._collect_turns_and_notes()
        all_turns = list(collected.values())
        if limit is None:
            turns = all_turns
        elif limit > 0:
            turns = all_turns[-limit:]
        else:
            turns = []
        task_blob = json.dumps(task_context, ensure_ascii=False)
        task_content = f"Task context:\n{task_blob}"
        if initial_notes:
            task_content += "\n\n" + "\n\n".join(
                f"[operator guidance]\n{note}" for note in initial_notes
            )
        messages: list[dict[str, str]] = [{"role": "user", "content": task_content}]
        for turn in turns:
            messages.append(
                {"role": "assistant", "content": json.dumps(turn["decision"], ensure_ascii=False)}
            )
            feedback = _format_turn_feedback(turn, compact=compact_outputs)
            if max_cycles is not None and isinstance(turn.get("iteration"), int):
                remaining = max(0, max_cycles - turn["iteration"])
                feedback += f"\n\nRemaining requests: {remaining}/{max_cycles}"
            if turn.get("operator_notes"):
                feedback += "\n\n" + "\n\n".join(
                    f"[operator guidance]\n{note}" for note in turn["operator_notes"]
                )
            messages.append({"role": "user", "content": feedback})
        if tail_notes:
            messages[-1]["content"] += (
                f"\n\nCurrent turn context:\n{json.dumps(tail_notes, ensure_ascii=False)}"
            )
        return messages

    def _collect_turns(self) -> dict[int, dict]:
        turns, _ = self._collect_turns_and_notes()
        return turns

    def _collect_turns_and_notes(self) -> tuple[dict[int, dict], list[str]]:
        turns: dict[int, dict] = {}
        initial_notes: list[str] = []
        last_turn: dict | None = None
        for event in self._events():
            iteration = event.get("iteration")
            if event["event"] == "decision":
                turn = {
                    "iteration": iteration,
                    "decision_event": event["sequence"],
                    "decision": {
                        key: value
                        for key, value in event["value"].items()
                        if key not in {"notes", "plan_update"} and value is not None and value != []
                    },
                    "result": {"status": "not_recorded"},
                }
                turns[iteration] = turn
                last_turn = turn
            elif (
                event["event"]
                in {"shell_result", "input_result", "record_result", "finish_result"}
                and iteration in turns
            ):
                entry = {"event_sequence": event["sequence"], **event["result"]}
                turn = turns[iteration]
                if "results" in turn:
                    turn["results"].append(entry)
                elif turn["result"] == {"status": "not_recorded"}:
                    turn["result"] = entry
                else:
                    turn["results"] = [turn.pop("result"), entry]
            elif event["event"] == "operator_note":
                message = str(event.get("message", "")).strip()
                if not message:
                    continue
                if last_turn is not None:
                    last_turn.setdefault("operator_notes", []).append(message)
                else:
                    initial_notes.append(message)
        return turns, initial_notes

    def usage(self) -> dict[str, int]:
        total: dict[str, int] = {}
        for event in self._events():
            for key, value in event.get("usage", {}).items():
                total[key] = total.get(key, 0) + value
        return total

    def latest_plan(self) -> str:
        plan = ""
        for event in self._events():
            if event["event"] == "plan_updated":
                plan = event["content"]
        return plan

    def runbook_header(self, task: DeploymentTask) -> tuple[list[str], list[str]]:
        """Build the deterministic runbook header (target guards, pinned sources, inputs)."""
        events = self.events()
        inputs = task.inputs
        gaps: list[str] = []
        lines = [
            "#!/bin/sh",
            "set -eu",
            'RUN_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)',
            'WORKSPACE=${RUNBOOK_WORKSPACE:-"$RUN_DIR/workspace"}',
            "# Candidate runbook: replay on a clean target before relying on it.",
            "",
            "# Prerequisites",
            'mkdir -p "$WORKSPACE"',
            'CONFIG_FILE="${1:-$RUN_DIR/config.env}"',
            'if [ -r "$CONFIG_FILE" ]; then',
            "  set -a",
            '  . "$CONFIG_FILE"',
            "  set +a",
            "fi",
            'if [ -r "$RUN_DIR/config.env.example" ]; then',
            '  while IFS= read -r _cfg_line || [ -n "$_cfg_line" ]; do',
            '    _cfg_line=${_cfg_line#export }',
            '    case "$_cfg_line" in',
            "      ''|'#'*) continue ;;",
            "      *=*)",
            '        _cfg_key=${_cfg_line%%=*}',
            '        _cfg_val=${_cfg_line#*=}',
            '        case "$_cfg_key" in',
            "          ''|*[!A-Za-z0-9_]*|[0-9]*) continue ;;",
            "        esac",
            '        eval "_cfg_cur=\\${$_cfg_key+set}"',
            '        if [ -z "$_cfg_cur" ]; then',
            '          eval "$_cfg_key=$_cfg_val"',
            '          export "$_cfg_key"',
            "        fi",
            "        ;;",
            "    esac",
            '  done < "$RUN_DIR/config.env.example"',
            "  unset _cfg_line _cfg_key _cfg_val _cfg_cur",
            "fi",
            'SECRETS_FILE="${SECRETS_FILE:-$WORKSPACE/.secrets.env}"',
            "ensure_secret() {",
            '  case "$1" in',
            "    ''|*[!A-Za-z0-9_]*|[0-9]*) return 1 ;;",
            "  esac",
            '  eval "_sec_val=\\${$1:-}"',
            '  if [ -z "$_sec_val" ] && [ -r "$SECRETS_FILE" ]; then',
            '    _sec_val=$(awk -F= -v k="$1" \'$1 == k {sub(/^[^=]*=/, ""); v=$0} END {printf "%s", v}\' "$SECRETS_FILE")',
            "  fi",
            '  if [ -z "$_sec_val" ]; then',
            "    _sec_val=$(openssl rand -hex 32 2>/dev/null || python3 -c 'import secrets; print(secrets.token_hex(32))')",
            '    mkdir -p "$(dirname "$SECRETS_FILE")"',
            '    (umask 077 && printf \'%s=%s\\n\' "$1" "$_sec_val" >> "$SECRETS_FILE")',
            "  fi",
            '  eval "$1=\\$_sec_val; export $1"',
            "}",
            "# Provide a clean target and the pinned sources under WORKSPACE.",
        ]
        if task.environment.type == "kubernetes":
            ctx = shlex.quote(task.environment.context or "")
            lines.extend(
                [
                    "# HUMAN INPUT KUBECONFIG: credentials for the declared Kubernetes target.",
                    'KUBECONFIG="${KUBECONFIG:-$HOME/.kube/config}"',
                    "export KUBECONFIG",
                    'test -r "$KUBECONFIG"',
                    f'KUBE_CONTEXT="${{KUBE_CONTEXT:-{ctx}}}"',
                    "export KUBE_CONTEXT",
                    'kubectl config get-contexts "$KUBE_CONTEXT" >/dev/null',
                ]
            )
        source_event = next((e for e in events if e["event"] == "sources_acquired"), None)
        if not source_event:
            gaps.append("No pinned source manifest was recorded")
        for source in source_event["sources"]["sources"] if source_event else []:
            source_id = source["id"]
            location = _source_location(source["location"])
            revision = source.get("resolved_revision") or source.get("content_hash")
            path = f'"$WORKSPACE"/{shlex.quote(source_id)}'
            lines.append(f"# Source {source_id}: {location} @ {revision}")
            is_git = source.get("kind") == "git" or bool(source.get("resolved_revision"))
            if is_git and source.get("resolved_revision"):
                git_revision = shlex.quote(source["resolved_revision"])
                git_url = shlex.quote(location)
                lines.extend(
                    [
                        f"if [ ! -d {path}/.git ]; then",
                        f"  git init -q {path}",
                        f"  git -C {path} remote add origin {git_url}",
                        "fi",
                        f'if [ "$(git -C {path} rev-parse HEAD 2>/dev/null || true)" '
                        f"!= {git_revision} ]; then",
                        f"  git -C {path} fetch -q --depth 1 origin {git_revision} 2>/dev/null "
                        f"|| git -C {path} fetch -q --filter=blob:none origin 2>/dev/null "
                        f"|| git -C {path} fetch -q origin",
                        f"  git -C {path} checkout -q {git_revision}",
                        "fi",
                        f'test "$(git -C {path} rev-parse HEAD)" = {git_revision}',
                    ]
                )
            else:
                lines.append(f"test -e {path}")
        prompts = {
            item["name"]: item["prompt"]
            for event in events
            if event["event"] == "decision" and event["value"].get("action") == "ask"
            for item in event["value"].get("required_inputs", [])
        }
        for name in sorted(inputs):
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
                gaps.append(f"Input name cannot be used in a shell script: {name}")
                continue
            prompt = prompts.get(name, "Provide the value used in the original run.")
            lines.extend(_comment(f"HUMAN INPUT {name}: {prompt}"))
            item = inputs.get(name)
            if item and item.value is not None:
                quoted_val = shlex.quote(item.value)
                value = f': "${{{name}:={quoted_val}}}"; export {name}'
                if redact_secrets(value) != value:
                    gaps.append(f"Input {name} may contain a secret; provide it at replay time")
                else:
                    lines.append(value)
            elif item and item.from_file:
                lines.extend(
                    [
                        f': "${{{name}_FILE:?Set {name}_FILE to a readable input file}}"',
                        f'test -r "${name}_FILE"',
                    ]
                )
            else:
                variable = item.from_env if item and item.from_env else name
                if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", variable):
                    gaps.append(f"Invalid environment variable for {name}")
                    continue
                lines.append(f': "${{{variable}:?Provide {name}}}"')
                lines.append(f"export {variable}")
        return lines, gaps

    @staticmethod
    def runbook_footer(task: DeploymentTask) -> list[str]:
        """Build the deterministic final acceptance check lines from task.check."""
        if not task.task.check:
            return []
        lines = ["", "# Final acceptance check"]
        ctx = task.environment.context if task.environment.type == "kubernetes" else None
        for check_cmd in task.task.check:
            rendered = check_cmd
            if ctx:
                rendered = re.sub(
                    rf"(--(?:kube-)?context(?:=|\s+)){re.escape(ctx)}(?=\s|$)",
                    r'\1"$KUBE_CONTEXT"',
                    rendered,
                )
            lines.append(f'(cd "$WORKSPACE" && {rendered})')
        return lines

    def runbook(self, task: DeploymentTask) -> str:
        events = self.events()
        shell_events = {
            event["sequence"]: event for event in events if event["event"] == "shell_result"
        }
        decisions = {
            event["iteration"]: event["value"]
            for event in events
            if event["event"] == "decision" and "iteration" in event
        }
        gaps: list[str] = []
        body: list[str] = ["", "# Deployment and component checks"]

        def add_command(sequence: int, label: str) -> None:
            event = shell_events.get(sequence)
            if not event or event.get("exit_code") != 0:
                gaps.append(f"{label} has no successful command at event {sequence}")
                return
            command = _runbook_command(event, self.path.parent)
            if command is None:
                gaps.append(f"{label} command at event {sequence} is not portable")
            else:
                if event.get("result", {}).get("policy", "").startswith("high_risk_approval"):
                    body.extend(
                        [
                            *_comment(f"HUMAN APPROVAL required for {label} (event {sequence})"),
                            'if [ "${RUNBOOK_AUTO_APPROVE:-}" != "1" ]; then',
                            "  printf 'Type approve to continue: ' >&2",
                            "  IFS= read -r RUNBOOK_APPROVAL </dev/tty || exit 1",
                            '  test "$RUNBOOK_APPROVAL" = approve',
                            "fi",
                        ]
                    )
                body.append(command)

        components: dict[str, dict] = {}
        for event in events:
            if event["event"] == "component_recorded":
                components.pop(event["component"], None)
                components[event["component"]] = event
        emitted_actions: set[int] = set()
        previous_record = 0
        for component in components.values():
            body.extend(["", *_comment(f"Component: {component['component']}")])
            if not component["deployed"]:
                reason = component.get("human_action") or component.get("reason", "")
                body.extend(_comment(f"Not deployed: {reason}"))
                previous_record = component["sequence"]
                continue
            evidence = set(component.get("evidence_events", []))
            checks = set(component.get("verification_events", []))
            if not checks <= evidence:
                gaps.append(f"{component['component']} has verification outside its evidence")
            # Deterministically include all successful state-changing commands in this window
            # so workspace edits and repairs are never dropped when old events leave context.
            actions = sorted(
                {
                    event["sequence"]
                    for event in shell_events.values()
                    if previous_record < event["sequence"] < component["sequence"]
                    and event.get("exit_code") == 0
                    and event.get("state_changing")
                    and not _is_plan_command(event)
                }
                | (evidence - checks)
            )
            if actions and checks and max(checks) <= max(actions):
                gaps.append(f"{component['component']} check predates its last action")
            for sequence in actions:
                event = shell_events.get(sequence)
                if not event or event.get("exit_code") != 0:
                    gaps.append(f"{component['component']} has invalid action event {sequence}")
                    continue
                if (
                    not event.get("state_changing")
                    or sequence in emitted_actions
                    or _is_plan_command(event)
                ):
                    continue
                emitted_actions.add(sequence)
                body.extend(
                    _comment(
                        decisions.get(event.get("iteration"), {}).get(
                            "reason", "Apply recorded change"
                        )
                    )
                )
                add_command(sequence, component["component"])
            if not checks:
                gaps.append(f"{component['component']} has no recorded component check")
            post_checks = [seq for seq in sorted(checks) if not actions or seq > max(actions)]
            for sequence in post_checks or sorted(checks):
                if _is_plan_command(shell_events.get(sequence, {})):
                    continue
                body.extend(_comment(f"Verify {component['component']} (event {sequence})"))
                if shell_events.get(sequence, {}).get("state_changing"):
                    gaps.append(f"{component['component']} check changes state")
                add_command(sequence, component["component"])
            previous_record = component["sequence"]

        lines, header_gaps = self.runbook_header(task)
        gaps = [*header_gaps, *gaps]
        lines.extend(body)
        lines.extend(self.runbook_footer(task))
        if gaps:
            warning = [line for gap in gaps for line in _comment(f"INCOMPLETE: {gap}")]
            lines[4:4] = warning + ["exit 1  # Resolve runbook gaps before replaying changes."]
        return "\n".join(lines) + "\n"

    def _events(self):
        if not self.path.is_file():
            return
        with self.path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)
