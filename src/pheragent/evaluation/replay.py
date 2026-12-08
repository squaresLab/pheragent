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


def verify_checks(task: DeploymentTask, cwd: Path, *, timeout: int = 120) -> CheckOutcome:
    """Run deterministic task.check commands outside the agent loop."""
    if not task.task.check:
        return CheckOutcome(passed=None, commands_run=0)
    commands = (
        [shlex.join(task.task.check)]
        if len(task.task.check) > 1
        and all(not any(ch.isspace() for ch in item) for item in task.task.check)
        else task.task.check
    )
    started = time.monotonic()
    for index, command in enumerate(commands, start=1):
        code, _err = _run_shell(command, cwd=cwd, env=os.environ, timeout=timeout)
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
        commands_run=len(commands),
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
        env = {**os.environ, "RUNBOOK_WORKSPACE": str(workspace), "RUNBOOK_AUTO_APPROVE": "1"}
        code, err = _run_shell(
            f"sh {shlex.quote(str(runbook))}", cwd=workspace, env=env, timeout=timeout
        )
        if code != 0:
            diag = _replay_diagnostics(task, runbook.read_text(encoding="utf-8", errors="replace"))
            base_err = err or f"runbook exited with code {code}"
            return ReplayOutcome(
                passed=False,
                exit_code=code,
                duration_seconds=round(time.monotonic() - started, 2),
                error=f"{base_err}\n{diag}".strip() if diag else base_err,
            )
        check = verify_checks(task, workspace, timeout=timeout) if task else None
        passed = check.passed is not False if check else True
        error = None
        if not passed and check is not None:
            parts = [f"post-replay check failed: {check.failed_command}"]
            if check.error:
                parts.append(check.error)
            diag = _replay_diagnostics(task, runbook.read_text(encoding="utf-8", errors="replace"))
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


def _replay_diagnostics(task: DeploymentTask | None, runbook_text: str) -> str:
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
    if "docker" in runbook_text:
        out = _quick_capture(["docker", "ps", "-a", "--format", "{{.Names}}\t{{.Status}}"])
        if out:
            sections.append("docker_ps:\n" + "\n".join(out.splitlines()[:20]))
    return "\n".join(sections)[:1000]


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
