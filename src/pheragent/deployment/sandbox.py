"""Bubblewrap (bwrap) mount-namespace isolation for HerAgent shell commands."""

from __future__ import annotations

import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from .task import DeploymentTask

_SAFE_ENV_KEYS = (
    "PATH",
    "LANG",
    "LC_ALL",
    "TERM",
    "DOCKER_HOST",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "no_proxy",
)

_SENSITIVE_HOME_DIRS = (
    ".ssh",
    ".aws",
    ".kube",
    ".gnupg",
    ".config/gcloud",
)


def sandbox_supported() -> bool:
    """Return True when bubblewrap sandboxing is natively available (Linux + bwrap)."""
    return sys.platform == "linux" and shutil.which("bwrap") is not None


def _repo_root() -> Path | None:
    """Return the pheragent repository root if running from a source checkout."""
    candidate = Path(__file__).resolve().parents[3]
    return candidate if (candidate / "pyproject.toml").is_file() else None


def _default_hide_paths() -> tuple[Path, ...]:
    paths: list[Path] = []
    repo = _repo_root()
    if repo is not None:
        paths.append(repo)
    home = Path.home()
    for rel in _SENSITIVE_HOME_DIRS:
        target = home / rel
        if target.is_dir():
            paths.append(target)
    return tuple(paths)


def _export_scoped_kubeconfig(task: DeploymentTask, target_path: Path) -> Path | None:
    """Export only the declared context into a temporary kubeconfig file."""
    if task.environment.type != "kubernetes":
        return None
    context = task.environment.context
    if not context:
        return None
    command = ["kubectl", "config", "view"]
    if task.environment.kubeconfig:
        command.extend(["--kubeconfig", str(task.environment.kubeconfig.resolve())])
    command.extend(["--context", context, "--minify", "--flatten"])
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    if result.returncode != 0 or not result.stdout.strip():
        detail = result.stderr.strip() or f"exit {result.returncode}"
        raise RuntimeError(
            f"failed to export scoped kubeconfig for context {context!r}: {detail}"
        )
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(result.stdout, encoding="utf-8")
    target_path.chmod(0o600)
    return target_path.resolve()


@dataclass(frozen=True)
class Sandbox:
    """Encapsulates bwrap mount isolation, env scrubbing, and scoped kubeconfig.

    Mount order is load-bearing: `/` is bound read-only first, sensitive host
    paths (including the pheragent repo) are masked with empty tmpfs mounts,
    and only the per-run workspace, ephemeral HOME, scoped kubeconfig, and
    Docker socket are re-bound afterward.

    Known limit: binding `/var/run/docker.sock` allows commands to talk to the
    host Docker daemon; bwrap does not isolate actions through that socket, so
    Docker runs still require a disposable host for adversarial isolation.
    """

    workspace: Path
    home_dir: Path
    hide_paths: tuple[Path, ...]
    kubeconfig: Path | None = None
    bwrap_bin: str = "bwrap"
    tmp_dir: Path | None = None

    @classmethod
    def for_run(
        cls,
        workspace: Path,
        task: DeploymentTask,
        *,
        hide_paths: Sequence[Path] = (),
    ) -> Sandbox:
        """Prepare ephemeral sandbox dirs and fail loudly if bwrap cannot run."""
        bwrap_bin = shutil.which("bwrap")
        if not bwrap_bin:
            raise RuntimeError(
                "bwrap is required for sandboxed runs; install bubblewrap or pass --no-sandbox"
            )
        probe = subprocess.run(
            [bwrap_bin, "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--", "true"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if probe.returncode != 0:
            detail = (probe.stderr or probe.stdout or f"exit {probe.returncode}").strip()
            raise RuntimeError(
                f"bwrap sandbox preflight failed ({detail}); run from a non-confined terminal "
                "or pass --no-sandbox"
            )
        resolved_workspace = workspace.resolve()
        (resolved_workspace.parent / "actions").mkdir(parents=True, exist_ok=True)
        sandbox_root = resolved_workspace.parent / ".sandbox"
        home_dir = sandbox_root / "home"
        home_dir.mkdir(parents=True, exist_ok=True)
        tmp_dir = sandbox_root / "tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        kubeconfig = _export_scoped_kubeconfig(task, sandbox_root / "kubeconfig")
        hidden = tuple(
            dict.fromkeys([*_default_hide_paths(), *(p.resolve() for p in hide_paths)])
        )
        return cls(
            workspace=resolved_workspace,
            home_dir=home_dir.resolve(),
            tmp_dir=tmp_dir.resolve(),
            hide_paths=hidden,
            kubeconfig=kubeconfig,
            bwrap_bin=bwrap_bin,
        )

    def wrap(
        self,
        command: list[str],
        env: Mapping[str, str],
        *,
        cwd: Path | None = None,
        extra_env_keys: Sequence[str] = (),
        ro_files: Sequence[Path] = (),
    ) -> tuple[list[str], dict[str, str]]:
        """Return a bwrap-wrapped argv and a scrubbed environment dictionary."""
        target_cwd = (cwd or self.workspace).resolve()
        argv = [
            self.bwrap_bin,
            "--die-with-parent",
            "--ro-bind",
            "/",
            "/",
            "--dev",
            "/dev",
            "--proc",
            "/proc",
            *(("--bind", str(self.tmp_dir), "/tmp") if self.tmp_dir else ("--tmpfs", "/tmp")),
        ]
        for hidden in self.hide_paths:
            if hidden.is_dir():
                argv.extend(["--tmpfs", str(hidden)])
        if Path("/run/user").is_dir():
            argv.extend(["--tmpfs", "/run/user"])
        argv.extend(["--bind", str(self.workspace), str(self.workspace)])
        actions_dir = self.workspace.parent / "actions"
        if actions_dir.is_dir():
            argv.extend(["--ro-bind", str(actions_dir), str(actions_dir)])
        argv.extend(["--bind", str(self.home_dir), str(self.home_dir)])
        if self.kubeconfig:
            argv.extend(["--ro-bind", str(self.kubeconfig), str(self.kubeconfig)])
        for ro_file in ro_files:
            resolved_file = ro_file.resolve()
            if resolved_file.is_file():
                argv.extend(["--ro-bind", str(resolved_file), str(resolved_file)])
        docker_sock = Path("/var/run/docker.sock")
        if docker_sock.exists():
            resolved_sock = docker_sock.resolve()
            argv.extend(["--bind", str(resolved_sock), str(resolved_sock)])
        argv.extend(["--chdir", str(target_cwd), "--", *command])

        allowed_keys = (*_SAFE_ENV_KEYS, *extra_env_keys)
        scrubbed = {key: env[key] for key in allowed_keys if key in env}
        scrubbed["HOME"] = str(self.home_dir)
        if self.kubeconfig:
            scrubbed["KUBECONFIG"] = str(self.kubeconfig)
        return argv, scrubbed
