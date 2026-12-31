"""Run one model-selected command inside the declared deployment boundary."""

from __future__ import annotations

import codecs
import hashlib
import os
import re
import select
import shlex
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from contextlib import nullcontext, suppress
from pathlib import Path

from .console import console
from .interaction import task_environment
from .redaction import redact_secrets
from .sandbox import Sandbox
from .sources import SourceWorkspace
from .task import Decision, DeploymentTask

_POST_EXIT_DRAIN_SECONDS = 0.5
COMMAND_TIMEOUT_SECONDS = 360
DEFAULT_OUTPUT_LIMIT = 3_000
_OUTPUT_HEAD_DENOMINATOR = 5  # Keep 20% head / 80% tail so stack traces at the end survive.

_READ_COMMANDS = {
    "cat",
    "df",
    "du",
    "env",
    "find",
    "free",
    "grep",
    "head",
    "id",
    "ls",
    "lsblk",
    "lscpu",
    "nl",
    "printenv",
    "ps",
    "pwd",
    "rg",
    "stat",
    "tail",
    "test",
    "uname",
    "wc",
    "whoami",
}
_READ_VERBS = {
    "check",
    "config",
    "describe",
    "diff",
    "events",
    "explain",
    "get",
    "history",
    "images",
    "info",
    "inspect",
    "list",
    "logs",
    "output",
    "plan",
    "ps",
    "show",
    "status",
    "template",
    "top",
    "validate",
    "version",
    "wait",
}
_VALUE_FLAGS = {
    "-n",
    "--namespace",
    "--context",
    "--kube-context",
    "--kubeconfig",
    "-f",
    "--file",
    "-p",
    "--project-name",
    "--profile",
    "-l",
    "--selector",
    "-o",
    "--output",
}
_DESTRUCTIVE = {
    "cleanup",
    "delete",
    "destroy",
    "disable",
    "drain",
    "drop",
    "erase",
    "kill",
    "mkfs",
    "prune",
    "purge",
    "reboot",
    "remove",
    "reset",
    "rm",
    "rollback",
    "shutdown",
    "stop",
    "truncate",
    "uninstall",
    "wipe",
}


def _run(command: list[str], task: DeploymentTask, *, timeout: int = 30) -> dict:
    env, _, _ = task_environment(task)
    try:
        result = subprocess.run(
            command,
            env=env,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
            check=False,
        )
        return {
            "exit_code": result.returncode,
            "stdout": redact_secrets(result.stdout),
            "stderr": redact_secrets(result.stderr),
        }
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"exit_code": None, "stdout": "", "stderr": redact_secrets(str(exc))}


def run_acceptance_checks(
    task: DeploymentTask,
    *,
    cwd: Path,
    base: Path | None = None,
    timeout: int = 120,
    fast: bool = False,
) -> tuple[bool, str]:
    """Run task.check under task_environment and return (passed, redacted_detail)."""
    if not task.task.check:
        return True, ""
    env, _, _ = task_environment(task, base=base)
    for index, raw_cmd in enumerate(task.task.check, start=1):
        cmd = re.sub(r"--retry\s+\d+", "--retry 0 --max-time 3", raw_cmd) if fast else raw_cmd
        try:
            completed = subprocess.run(
                ["sh", "-c", cmd],
                cwd=cwd,
                env=env,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False, f"check #{index} timed out after {timeout}s"
        except OSError as exc:
            return False, redact_secrets(str(exc))
        if completed.returncode != 0:
            raw_out = (completed.stderr or completed.stdout or "").strip()
            last_line = raw_out.splitlines()[-1] if raw_out else f"exit {completed.returncode}"
            return (
                False,
                f"check #{index} exited {completed.returncode}: {redact_secrets(last_line)}",
            )
    return True, ""


def probe_clean_target(
    task: DeploymentTask,
    *,
    cwd: Path,
    base: Path | None = None,
    timeout: int = 15,
) -> tuple[bool, str]:
    """Run task.check quickly before deployment to verify checks fail on a clean target.

    Returns (already_passing, detail):
    - (False, "") when task.check is empty.
    - (False, detail) when at least one check fails (clean target, as expected).
    - (True, detail) when all checks already pass before deployment.
    """
    if not task.task.check:
        return False, ""
    passed, detail = run_acceptance_checks(
        task, cwd=cwd, base=base, timeout=timeout, fast=True
    )
    if passed:
        return True, "all acceptance checks already passed before deployment"
    return False, detail


def _stream_command(
    command: list[str],
    task: DeploymentTask,
    *,
    cwd: Path | None,
    timeout: int,
    log_path: Path,
    sandbox: Sandbox | None = None,
    task_base: Path | None = None,
    output_limit: int = DEFAULT_OUTPUT_LIMIT,
) -> dict:
    env, ro_files, input_keys = task_environment(task, base=task_base)
    exec_command = command
    exec_cwd = cwd
    if sandbox is not None:
        exec_command, env = sandbox.wrap(
            command,
            env,
            cwd=cwd,
            extra_env_keys=input_keys,
            ro_files=ro_files,
        )
        exec_cwd = None

    started = time.monotonic()
    try:
        process = subprocess.Popen(
            exec_command,
            cwd=exec_cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    except OSError as exc:
        return {
            "exit_code": None,
            "stdout": "",
            "stderr": redact_secrets(str(exc)),
            "duration_seconds": round(time.monotonic() - started, 2),
            "timed_out": False,
        }

    assert process.stdout is not None
    stdout_fd = process.stdout.fileno()
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    head = tail = pending = ""
    head_limit = output_limit // _OUTPUT_HEAD_DENOMINATOR
    tail_limit = output_limit - head_limit
    output_characters = output_lines = 0
    finished = timed_out = False
    exited_at: float | None = None
    verbose = console.verbose
    phase_cm = (
        nullcontext()
        if verbose
        else console.phase(f"Running: {redact_secrets(shlex.join(command))}")
    )
    with log_path.open("a", encoding="utf-8") as log, phase_cm as phase:

        def consume(line: str) -> None:
            nonlocal head, tail, output_characters, output_lines
            line = redact_secrets(line)
            if verbose:
                print(line, end="", file=sys.stderr, flush=True)
            elif phase is not None:
                phase.update(line)
            log.write(line)
            log.flush()
            output_characters += len(line)
            output_lines += 1
            if len(head) < head_limit:
                head = (head + line)[:head_limit]
            tail = (tail + line)[-output_limit:]

        try:
            while not finished:
                ready, _, _ = select.select([stdout_fd], [], [], 0.1)
                if ready:
                    raw = os.read(stdout_fd, 4096)
                    if not raw:
                        pending = (pending + decoder.decode(b"", final=True)).replace("\r\n", "\n")
                        if pending:
                            consume(pending)
                            pending = ""
                        finished = True
                        continue
                    pending = (pending + decoder.decode(raw)).replace("\r\n", "\n")
                    while "\n" in pending:
                        line, pending = pending.split("\n", 1)
                        consume(line + "\n")
                elif (
                    exited_at is not None
                    and time.monotonic() - exited_at >= _POST_EXIT_DRAIN_SECONDS
                ):
                    pending = (pending + decoder.decode(b"", final=True)).replace("\r\n", "\n")
                    if pending:
                        consume(pending)
                        pending = ""
                    finished = True
                    continue
                if process.poll() is not None:
                    if exited_at is None:
                        exited_at = time.monotonic()
                elif time.monotonic() - started >= timeout:
                    timed_out = True
                    _terminate_process_group(process)
                    exited_at = time.monotonic()
        except KeyboardInterrupt:
            _terminate_process_group(process, grace_seconds=2)
            with suppress(OSError):
                process.stdout.close()
            raise
    process.wait()
    with suppress(OSError):
        process.stdout.close()
    with log_path.open("rb") as output_log:
        output_sha256 = hashlib.file_digest(output_log, "sha256").hexdigest()
    truncated = output_characters > output_limit
    if truncated:
        end = output_characters - tail_limit
        tail = (
            head
            + f"\n[output characters {len(head) + 1}-{end} omitted; full output: {log_path}]\n"
            + (tail[-tail_limit:] if tail_limit > 0 else "")
        )
    return {
        "exit_code": None if timed_out else process.returncode,
        "stdout": tail,
        "stderr": f"command timed out after {timeout} seconds" if timed_out else "",
        "duration_seconds": round(time.monotonic() - started, 2),
        "timed_out": timed_out,
        "output_log": str(log_path),
        "output_sha256": output_sha256,
        "output_truncated": truncated,
        "output_characters": output_characters,
        "output_lines": output_lines,
    }


def _terminate_process_group(process: subprocess.Popen, *, grace_seconds: float = 5) -> None:
    """Terminate a spawned command's process group cleanly on timeout or Ctrl+C."""
    if process.poll() is not None:
        return
    with suppress(ProcessLookupError, PermissionError):
        os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=grace_seconds)
    except subprocess.TimeoutExpired:
        with suppress(ProcessLookupError, PermissionError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def is_state_changing(command: list[str]) -> bool:
    """Return True when a shell command may mutate workspace or target state."""
    return bool(command) and not _read_only(command)


def _without_target_context(command: list[str], task: DeploymentTask) -> list[str]:
    if task.environment.type != "kubernetes" or command[0] not in {"kubectl", "helm"}:
        return command
    flag = "--context" if command[0] == "kubectl" else "--kube-context"
    arguments = command[1:]
    matches = [
        index for index, part in enumerate(arguments) if part == flag or part.startswith(flag + "=")
    ]
    if len(matches) > 1:
        raise ValueError(f"specify {flag} only once")
    if not matches:
        return command
    index = matches[0]
    supplied = (
        arguments[index + 1]
        if arguments[index] == flag and index + 1 < len(arguments)
        else arguments[index].partition("=")[2]
    )
    if supplied != task.environment.context:
        raise ValueError(f"{flag} must match the declared target context")
    width = 2 if arguments[index] == flag else 1
    return [command[0], *arguments[:index], *arguments[index + width :]]


def target_command(command: list[str], task: DeploymentTask) -> list[str]:
    command = _without_target_context(command, task)
    if task.environment.type == "kubernetes" and command[0] in {"kubectl", "helm"}:
        flag = "--context" if command[0] == "kubectl" else "--kube-context"
        return [command[0], flag, task.environment.context or "", *command[1:]]
    return command


def _subcommand_words(args: list[str]) -> list[str]:
    """Return positional subcommand tokens, skipping flags and their values."""
    words: list[str] = []
    skip_next = False
    for part in args:
        if skip_next:
            skip_next = False
            continue
        if part in _VALUE_FLAGS:
            skip_next = True
            continue
        if part.startswith("-"):
            continue
        words.append(part.casefold().replace("_", "-"))
    return words


def _read_only(command: list[str]) -> bool:
    executable = Path(command[0]).name
    if executable == "sed":
        return (
            len(command) >= 4
            and command[1] == "-n"
            and re.fullmatch(r"\d+(?:,\d+)?p", command[2]) is not None
            and not any(arg == "-i" or arg.startswith("-i") for arg in command)
        )
    if executable in {"curl", "wget"}:
        mutating_flags = {
            "-d",
            "--data",
            "--data-raw",
            "--data-binary",
            "--data-urlencode",
            "-F",
            "--form",
            "-T",
            "--upload-file",
            "--post-data",
            "--post-file",
        }
        has_mutating = any(
            part in mutating_flags or any(part.startswith(m + "=") for m in mutating_flags)
            for part in command[1:]
        )
        methods = {part.upper() for part in command[1:]}
        return not has_mutating and not (methods & {"POST", "PUT", "DELETE", "PATCH"})
    if (
        executable in {"sh", "bash"}
        and len(command) >= 3
        and command[1] == "-c"
        and command[2].strip().startswith(("test ", "[ "))
    ):
        return True
    if executable in _READ_COMMANDS:
        return True
    words = _subcommand_words(command[1:])
    if executable == "git":
        return bool(words and words[0] in {"diff", "log", "rev-parse", "show", "status"})
    if executable == "kubectl" and words[:1] == ["rollout"]:
        return len(words) > 1 and words[1] in {"status", "history"}
    if executable == "docker" and words[:1] == ["compose"]:
        words = words[1:]
    if executable in {"aws", "az", "gcloud"}:
        return any(
            word in _READ_VERBS or word.startswith(("describe-", "get-", "list-"))
            for word in words[:3]
        )
    if executable == "terraform" and words[:1] == ["state"]:
        return len(words) > 1 and words[1] in {"list", "show"}
    return bool(words and words[0] in _READ_VERBS)


_PUBLIC_TOKENS = frozenset({"dns", "expose", "ingress", "loadbalancer", "nodeport", "public"})
_HOST_COMMANDS = frozenset(
    {
        "sudo",
        "apt",
        "apt-get",
        "dnf",
        "yum",
        "zypper",
        "snap",
        "systemctl",
        "service",
    }
)
_CLOUD_COMMANDS = frozenset({"aws", "az", "gcloud", "terraform"})
_FILE_COMMANDS = frozenset(
    {"chmod", "chown", "cp", "install", "ln", "mkdir", "mv", "sed", "tee", "touch"}
)
_SHELL_KEYWORDS = frozenset(
    {
        "if",
        "then",
        "else",
        "elif",
        "fi",
        "do",
        "done",
        "for",
        "while",
        "until",
        "in",
        "time",
        "!",
        "{",
        "}",
    }
)


def _strip_heredocs(script: str) -> str:
    """Remove heredoc payload bodies so written file data is not scanned as shell commands."""
    kept: list[str] = []
    delimiter: str | None = None
    strip_tabs = False
    for line in script.splitlines():
        if delimiter is not None:
            candidate = line.lstrip("\t") if strip_tabs else line
            if candidate == delimiter:
                delimiter = None
            continue
        kept.append(line)
        match = re.search(r"<<(-)?\s*['\"]?([A-Za-z_][A-Za-z0-9_-]*)['\"]?", line)
        if match:
            strip_tabs = bool(match.group(1))
            delimiter = match.group(2)
    return "\n".join(kept)


def _split_shell_commands(script: str) -> list[list[str]]:
    """Split a `sh -c` snippet into simple command argv lists with heredoc bodies stripped."""
    cleaned = _strip_heredocs(script)
    commands: list[list[str]] = []
    for raw in re.split(r"(?:&&|\|\||[;\n|`]|\$\()", cleaned):
        segment = raw.strip().rstrip(")")
        if not segment or segment.startswith("#"):
            continue
        try:
            parts = shlex.split(segment)
        except ValueError:
            parts = segment.split()
        idx = 0
        while idx < len(parts):
            tok = parts[idx]
            if tok in _SHELL_KEYWORDS or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", tok):
                idx += 1
                continue
            break
        if idx < len(parts):
            commands.append(parts[idx:])
    return commands


def _unwrap_command(command: list[str]) -> list[str]:
    """Strip transparent command wrappers (nohup, env, timeout, command, exec)."""
    parts = list(command)
    while parts:
        head = Path(parts[0]).name.casefold()
        if head in {"nohup", "command", "builtin", "exec"}:
            parts = parts[1:]
            continue
        if head == "env":
            idx = 1
            while idx < len(parts) and (
                parts[idx].startswith("-") or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", parts[idx])
            ):
                idx += 1
            parts = parts[idx:]
            continue
        if head == "timeout":
            idx = 1
            while idx < len(parts) and parts[idx].startswith("-"):
                idx += 1
            parts = parts[idx + 1 :] if idx < len(parts) else []
            continue
        break
    return parts


def _single_command_risk(command: list[str]) -> str | None:
    unwrapped = _unwrap_command(command)
    if not unwrapped:
        return None
    executable = Path(unwrapped[0]).name.casefold()
    args = unwrapped[1:]
    subcommands = [
        word
        for word in _subcommand_words(args)
        if "=" not in word and "/" not in word and ":" not in word
    ]
    if executable in _DESTRUCTIVE or any(word in _DESTRUCTIVE for word in subcommands[:3]):
        return "potentially destructive operation"
    if executable in _PUBLIC_TOKENS or (set(subcommands) & _PUBLIC_TOKENS):
        return "public endpoint change"
    if executable in _HOST_COMMANDS:
        return "host-level change"
    if executable in _CLOUD_COMMANDS:
        return "cloud or infrastructure change"
    system_path = any(
        part.startswith(("/boot/", "/dev/", "/etc/", "/opt/", "/usr/", "/var/"))
        for part in args
    )
    if (executable in _FILE_COMMANDS or any(p in {">", ">>"} for p in args)) and system_path:
        return "host-level change"
    return None


def _risk(command: list[str]) -> str | None:
    executable = Path(command[0]).name.casefold()
    if executable in {"sh", "bash"} and len(command) >= 3 and command[1] == "-c":
        for sub_cmd in _split_shell_commands(command[2]):
            risk = _single_command_risk(sub_cmd)
            if risk is not None:
                return risk
        return None
    return _single_command_risk(command)


def _exposes_secret(command: list[str]) -> bool:
    return Path(command[0]).name in {"env", "printenv"} or (
        command[0] == "kubectl"
        and {part.casefold() for part in command} & {"secret", "secrets"}
        and any(part.startswith(("json", "yaml", "go-template")) for part in command)
    )


def classify_command(command: list[str], task: DeploymentTask, *, mutating: bool = True) -> str:
    if not command or any(not item or "\x00" in item for item in command):
        return "denied: command must be a nonempty argv list"
    try:
        normalized = _without_target_context(command, task)
    except ValueError as exc:
        return f"denied: {exc}"
    if normalized[:2] == ["kubectl", "config"] and normalized[2:3] not in (
        ["current-context"],
        ["get-contexts"],
    ):
        return "high_risk_approval: Kubernetes target change"
    if _exposes_secret(normalized):
        return "high_risk_approval: command can expose secrets"
    if _read_only(normalized):
        return "allowed"
    if mutating and normalized[0] in {"kubectl", "helm"}:
        namespace = next(
            (
                normalized[index + 1]
                for index, part in enumerate(normalized[:-1])
                if part in {"-n", "--namespace"}
            ),
            None,
        )
        allowed = task.constraints.allowed_namespaces
        if allowed and "*" not in allowed and namespace not in allowed:
            return "high_risk_approval: namespace outside declared scope or not explicit"
        if normalized[:3] == ["kubectl", "create", "namespace"]:
            return "high_risk_approval: namespace boundary change"
    allowed = task.constraints.allowed_namespaces
    opaque_kubernetes = (
        task.environment.type == "kubernetes"
        and allowed
        and "*" not in allowed
        and normalized[0] not in {"kubectl", "helm"}
        and not _read_only(normalized)
    )
    if opaque_kubernetes:
        return "high_risk_approval: command can cross the declared namespace boundary"
    risk = _risk(normalized)
    return f"high_risk_approval: {risk}" if risk else "allowed"


def execute_command(
    decision: Decision,
    task: DeploymentTask,
    sources: SourceWorkspace,
    workspace: Path,
    *,
    enabled: bool,
    timeout: int,
    log_path: Path,
    command: list[str] | None = None,
    sandbox: Sandbox | None = None,
    task_base: Path | None = None,
    on_event: Callable[[str, dict], None] | None = None,
) -> dict:
    def record(event: str, **data) -> None:
        if on_event:
            on_event(event, data)

    active_command = decision.command if command is None else command
    policy = classify_command(active_command, task)
    record("policy_decision", command=active_command, policy=policy)
    if policy.startswith("denied"):
        return {"status": "policy_denied", "reason": policy}
    if not enabled and not _read_only(active_command):
        return {"status": "dry_run", "reason": "pass --execute", "policy": policy}
    if policy.startswith("high_risk_approval"):
        record("approval_requested", command=active_command, policy=policy)
        if os.getenv("PHERAGENT_AUTO_APPROVE", "").lower() in {"1", "true", "yes"}:
            approved = True
            record("approval_answered", approved=True, command=active_command, auto=True)
        else:
            if not sys.stdin.isatty():
                record("approval_unavailable", reason="interactive terminal required")
                return {"status": "approval_required", "reason": policy}
            target = task.environment.context or task.environment.type
            print(
                f"Approve HIGH-RISK action on {target}?\n"
                f"Command: {shlex.join(target_command(active_command, task))}\n"
                f"Reason: {decision.reason}\nPolicy: {policy}\n[type approve/N] ",
                end="",
                flush=True,
            )
            try:
                approved = input().strip().casefold() == "approve"
            except (EOFError, KeyboardInterrupt):
                approved = False
            record("approval_answered", approved=approved, command=active_command)
        if not approved:
            return {"status": "declined", "reason": "human declined action"}
    if task.environment.type == "kubernetes" and active_command[0] not in {"kubectl", "helm"}:
        current = _run(["kubectl", "config", "current-context"], task)
        if current["exit_code"] != 0 or current["stdout"].strip() != task.environment.context:
            return {
                "status": "policy_denied",
                "reason": "source command would use a different Kubernetes context",
            }
    try:
        cwd = sources.working_directory(decision.working_directory, workspace)
        resolved_command = target_command(active_command, task)
    except ValueError as exc:
        return {"status": "needs_revision", "reason": str(exc)}
    effective_timeout = max(1, min(COMMAND_TIMEOUT_SECONDS, timeout))
    record(
        "command_started",
        command=resolved_command,
        working_directory=str(cwd),
        output_log=str(log_path),
    )
    stream_kwargs = {"task_base": task_base} if task_base is not None else {}
    execution = _stream_command(
        resolved_command,
        task,
        cwd=cwd,
        timeout=effective_timeout,
        log_path=log_path,
        sandbox=sandbox,
        **stream_kwargs,
    )
    return {
        "status": "succeeded" if execution["exit_code"] == 0 else "command_failed",
        "policy": policy,
        "state_changing": not _read_only(active_command),
        "command": resolved_command,
        "working_directory": str(cwd.relative_to(workspace.resolve())),
        "execution": execution,
    }
