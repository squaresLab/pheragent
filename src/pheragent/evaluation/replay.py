"""External task.check verification and zero-token runbook.sh replay."""

from __future__ import annotations

import contextlib
import json
import os
import shlex
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from pydantic import BaseModel

from ..deployment.interaction import task_environment
from ..deployment.redaction import redact_secrets
from ..deployment.task import DeploymentTask


class CheckOutcome(BaseModel):
    passed: bool | None = None
    commands_run: int = 0
    failed_command: str | None = None
    exit_code: int | None = None
    duration_seconds: float = 0.0
    error: str | None = None


class ReplayOutcome(BaseModel):
    passed: bool
    exit_code: int
    duration_seconds: float
    check: CheckOutcome | None = None
    error: str | None = None


def load_run_task(run_dir: Path) -> DeploymentTask | None:
    """Load task.json from a run directory, tolerating legacy invariants fields."""
    path = run_dir / "task.json"
    if not path.exists():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw.get("task"), dict):
        raw["task"].pop("invariants", None)
    return DeploymentTask.model_validate(raw)


def verify_checks(
    task: DeploymentTask,
    cwd: Path,
    *,
    timeout: int = 120,
    task_base: Path | None = None,
    config_env: Path | None = None,
) -> CheckOutcome:
    """Run deterministic task.check commands outside the agent loop."""
    if not task.task.check:
        return CheckOutcome(passed=None, commands_run=0)
    env, _, _ = task_environment(task, base=task_base, config_env=config_env)
    started = time.monotonic()
    for index, command in enumerate(task.task.check, start=1):
        code, _err = _run_shell(command, cwd=cwd, env=env, timeout=timeout)
        if code != 0:
            return CheckOutcome(
                passed=False,
                commands_run=index,
                failed_command=command,
                exit_code=code,
                duration_seconds=round(time.monotonic() - started, 2),
                error=_err or None,
            )
    return CheckOutcome(
        passed=True,
        commands_run=len(task.task.check),
        exit_code=0,
        duration_seconds=round(time.monotonic() - started, 2),
    )


def replay_runbook(
    run_dir: Path,
    task: DeploymentTask | None = None,
    *,
    setup: str | None = None,
    teardown: str | None = None,
    timeout: int = 600,
    source_base: Path | None = None,
    config_env: Path | None = None,
) -> ReplayOutcome:
    """Replay runbook.sh into a fresh RUNBOOK_WORKSPACE with zero LLM calls."""
    run_dir = run_dir.resolve()
    runbook = run_dir / "runbook.sh"
    if not runbook.exists():
        return ReplayOutcome(
            passed=False, exit_code=127, duration_seconds=0.0, error="runbook.sh not found"
        )

    started = time.monotonic()
    if teardown:
        code, err = _run_shell(teardown, cwd=run_dir, env=os.environ, timeout=timeout)
        if code != 0:
            return ReplayOutcome(
                passed=False,
                exit_code=code,
                duration_seconds=round(time.monotonic() - started, 2),
                error=f"teardown failed: {err or f'exit {code}'}",
            )
    if setup:
        code, err = _run_shell(setup, cwd=run_dir, env=os.environ, timeout=timeout)
        if code != 0:
            return ReplayOutcome(
                passed=False,
                exit_code=code,
                duration_seconds=round(time.monotonic() - started, 2),
                error=f"setup failed: {err or f'exit {code}'}",
            )

    workspace = Path(tempfile.mkdtemp(prefix="pheragent-replay-"))
    try:
        _seed_local_sources(run_dir, workspace, source_base=source_base)
        extra = {"RUNBOOK_WORKSPACE": str(workspace), "RUNBOOK_AUTO_APPROVE": "1"}
        if task is not None:
            env, _, _ = task_environment(
                task, base=source_base, config_env=config_env, extra_env=extra
            )
        else:
            env = {**os.environ, **extra}
        replay_cmd = f"sh {shlex.quote(str(runbook))}"
        if config_env is not None:
            replay_cmd += f" {shlex.quote(str(config_env.resolve()))}"
        code, err = _run_shell(replay_cmd, cwd=workspace, env=env, timeout=timeout)
        if code != 0:
            diag = _replay_diagnostics(
                task, runbook.read_text(encoding="utf-8", errors="replace"), workspace=workspace
            )
            base_err = err or f"runbook exited with code {code}"
            return ReplayOutcome(
                passed=False,
                exit_code=code,
                duration_seconds=round(time.monotonic() - started, 2),
                error=f"{base_err}\n{diag}".strip() if diag else base_err,
            )
        check = (
            verify_checks(
                task,
                workspace,
                timeout=timeout,
                task_base=source_base,
                config_env=config_env,
            )
            if task
            else None
        )
        passed = check.passed is not False if check else True
        error = None
        if not passed and check is not None:
            parts = [f"post-replay check failed: {check.failed_command}"]
            if check.error:
                parts.append(check.error)
            diag = _replay_diagnostics(
                task, runbook.read_text(encoding="utf-8", errors="replace"), workspace=workspace
            )
            if diag:
                parts.append(diag)
            error = "\n".join(parts)
        return ReplayOutcome(
            passed=passed,
            exit_code=0 if passed else (check.exit_code or 1 if check else 1),
            duration_seconds=round(time.monotonic() - started, 2),
            check=check,
            error=error,
        )
    finally:
        force_rmtree(workspace)


def _seed_local_sources(
    run_dir: Path, workspace: Path, *, source_base: Path | None = None
) -> None:
    """Copy local non-git sources into a fresh replay workspace so runbook.sh stays portable."""
    manifest_path = run_dir / "sources.json"
    if not manifest_path.exists():
        return
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for source in manifest.get("sources") or []:
        if source.get("kind") == "git" or source.get("resolved_revision"):
            continue
        raw_location = Path(str(source.get("location") or ""))
        location = (
            raw_location
            if raw_location.is_absolute() or source_base is None
            else (source_base / raw_location)
        )
        source_id = str(source.get("id") or "")
        if not source_id or not location.exists():
            continue
        destination = workspace / source_id
        if destination.exists():
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        if location.is_dir():
            shutil.copytree(location, destination)
        else:
            shutil.copy2(location, destination)


def force_rmtree(path: Path) -> None:
    """Remove a directory completely, including read-only or container root-owned files."""
    if not path.exists():
        return

    def _make_writable(func, target: str, _exc: BaseException) -> None:
        try:
            os.chmod(os.path.dirname(target), 0o700)
            os.chmod(target, 0o700)
            func(target)
        except OSError:
            pass

    shutil.rmtree(path, onexc=_make_writable)
    if not path.exists():
        return
    # Container bind mounts (e.g. Fineract logs) can leave root-owned subdirs that a non-root
    # host user cannot unlink. Mount ONLY `path` itself so blast radius is strictly bounded.
    resolved = path.resolve()
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                "-v",
                f"{resolved}:/target",
                "alpine:latest",
                "sh",
                "-c",
                "rm -rf /target/* /target/.[!.]* /target/..?*",
            ],
            capture_output=True,
            timeout=30,
            check=False,
        )
    shutil.rmtree(path, onexc=_make_writable)
    if path.exists():
        stale = path.parent / f".stale-{path.name}-{int(time.time() * 1000)}"
        with contextlib.suppress(OSError):
            path.rename(stale)


_SKIP_LOG_DIRS = frozenset({".git", "node_modules", ".venv", "__pycache__"})


def _workspace_log_tails(workspace: Path | None) -> str:
    """Capture tails of recently written *.log files so daemon crashes are visible to repair."""
    if workspace is None or not workspace.is_dir():
        return ""
    candidates: list[tuple[float, Path]] = []
    for root, dirs, files in os.walk(workspace):
        dirs[:] = [d for d in dirs if d not in _SKIP_LOG_DIRS]
        for fname in files:
            if not fname.endswith(".log"):
                continue
            path = Path(root) / fname
            with contextlib.suppress(OSError):
                stat = path.stat()
                if stat.st_size > 0:
                    candidates.append((stat.st_mtime, path))
    if not candidates:
        return ""
    candidates.sort(key=lambda item: item[0], reverse=True)
    chunks: list[str] = []
    for _, path in candidates[:2]:
        with contextlib.suppress(OSError):
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            tail = "\n".join(lines[-20:]).strip()
            if tail:
                rel = path.relative_to(workspace)
                chunks.append(f"[{rel}]\n{redact_secrets(tail)}")
    return "workspace_logs:\n" + "\n".join(chunks) if chunks else ""


_FAILING_POD_STATES = (
    "CrashLoopBackOff",
    "Error",
    "Init:CrashLoopBackOff",
    "Init:Error",
    "CreateContainerConfigError",
    "ImagePullBackOff",
    "ErrImagePull",
)


def _k8s_failing_pod_logs(context: str | None, pod_rows: list[str]) -> str:
    """Capture redacted log tails from up to 2 crashing pods so replay repair sees stack traces."""
    chunks: list[str] = []
    for row in pod_rows:
        parts = row.split()
        if len(parts) < 4:
            continue
        namespace, pod, _ready, status = parts[0], parts[1], parts[2], parts[3]
        if not any(state in status for state in _FAILING_POD_STATES):
            continue
        cmd = ["kubectl"]
        if context:
            cmd.extend(["--context", context])
        cmd.extend(["-n", namespace, "logs", pod, "--all-containers=true", "--tail=25"])
        out = _quick_capture(cmd)
        if not out:
            cmd_prev = [*cmd, "--previous"]
            out = _quick_capture(cmd_prev)
        if out:
            tail = "\n".join(out.splitlines()[-20:]).strip()
            if tail:
                chunks.append(f"[{namespace}/{pod} ({status})]\n{redact_secrets(tail)}")
        if len(chunks) >= 2:
            break
    return "k8s_failing_pod_logs:\n" + "\n".join(chunks) if chunks else ""


def _replay_diagnostics(
    task: DeploymentTask | None, runbook_text: str, *, workspace: Path | None = None
) -> str:
    """Capture a compact read-only snapshot of target state when replay fails."""
    sections: list[str] = []
    if task is not None and task.environment.type == "kubernetes":
        cmd = ["kubectl"]
        if task.environment.context:
            cmd.extend(["--context", task.environment.context])
        cmd.extend(["get", "pods", "-A", "--no-headers"])
        out = _quick_capture(cmd)
        if out:
            rows = [
                line
                for line in out.splitlines()
                if not line.startswith(("kube-system ", "local-path-storage "))
            ]
            if rows:
                sections.append("k8s_pods:\n" + "\n".join(rows[:20]))
                pod_logs = _k8s_failing_pod_logs(task.environment.context, rows)
                if pod_logs:
                    sections.append(pod_logs)
    if "docker" in runbook_text:
        out = _quick_capture(["docker", "ps", "-a", "--format", "{{.Names}}\t{{.Status}}"])
        if out:
            sections.append("docker_ps:\n" + "\n".join(out.splitlines()[:20]))
    logs = _workspace_log_tails(workspace)
    if logs:
        sections.append(logs)
    return "\n".join(sections)[:2400]


def _quick_capture(argv: list[str]) -> str:
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        completed = subprocess.run(
            argv, capture_output=True, text=True, timeout=10, check=False
        )
        if completed.returncode == 0:
            return completed.stdout.strip()
    return ""


def _run_shell(
    command: str, *, cwd: Path, env: os._Environ[str] | dict[str, str], timeout: int
) -> tuple[int, str]:
    try:
        completed = subprocess.run(
            ["sh", "-c", command],
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return 124, f"timed out after {timeout}s"
    stdout = (completed.stdout or "").strip()
    stderr = (completed.stderr or "").strip()
    if stdout and stderr:
        output = f"stdout:\n{stdout[-800:]}\nstderr:\n{stderr[-1500:]}"
    else:
        output = (stderr or stdout)[-1500:]
    return completed.returncode, output
