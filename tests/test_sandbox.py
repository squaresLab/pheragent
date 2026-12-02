"""Tests for bwrap sandbox isolation, env scrubbing, and opt-out behavior."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from pheragent.deployment.sandbox import Sandbox, _export_scoped_kubeconfig
from pheragent.deployment.task import DeploymentTask
from pheragent.evaluation.runner import EvalSuite


def _shell_task() -> DeploymentTask:
    return DeploymentTask.model_validate(
        {
            "task": {"objective": "Deploy demo"},
            "sources": {"repositories": ["demo"]},
            "environment": {"type": "shell"},
        }
    )


def _bwrap_supported() -> bool:
    if not shutil.which("bwrap"):
        return False
    probe = subprocess.run(
        ["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--", "true"],
        capture_output=True,
        check=False,
    )
    return probe.returncode == 0


def test_eval_suite_enables_sandbox_by_default() -> None:
    suite = EvalSuite.model_validate(
        {
            "name": "default-check",
            "tasks": [{"name": "a", "task": "a.yaml"}],
            "variants": {"base": ["plan"]},
        }
    )
    assert suite.sandbox is True


def test_sandbox_for_run_fails_loudly_when_bwrap_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    with pytest.raises(RuntimeError, match="bwrap is required"):
        Sandbox.for_run(tmp_path / "workspace", _shell_task())


def test_sandbox_for_run_fails_loudly_when_bwrap_preflight_denied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/bwrap")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_a, **_kw: subprocess.CompletedProcess(
            args=["bwrap"],
            returncode=1,
            stdout="",
            stderr="bwrap: setting up uid map: Permission denied",
        ),
    )
    with pytest.raises(RuntimeError, match="setting up uid map"):
        Sandbox.for_run(tmp_path / "workspace", _shell_task())


def test_sandbox_wrap_hides_repo_scrubs_secrets_and_orders_mounts(tmp_path: Path) -> None:
    secret_repo = tmp_path / "secret-repo"
    secret_repo.mkdir()
    workspace = tmp_path / "run" / "workspace"
    workspace.mkdir(parents=True)
    actions_dir = tmp_path / "run" / "actions"
    actions_dir.mkdir(parents=True)
    home_dir = tmp_path / "run" / ".sandbox" / "home"
    home_dir.mkdir(parents=True)

    sb = Sandbox(
        workspace=workspace,
        home_dir=home_dir,
        hide_paths=(secret_repo,),
        bwrap_bin="/usr/bin/bwrap",
    )
    argv, env = sb.wrap(
        ["ls", "-la"],
        {
            "PATH": "/usr/bin:/bin",
            "OPENAI_API_KEY": "sk-secret",
            "AWS_SECRET_ACCESS_KEY": "aws-secret",
            "TERM": "xterm",
        },
        cwd=workspace,
    )

    assert argv[0] == "/usr/bin/bwrap"
    assert "--die-with-parent" in argv
    assert argv.index("--tmpfs") < argv.index("--bind")
    assert str(secret_repo) in argv
    # Truncated command output logs in actions/ must be readable (read-only) after hiding repo.
    ro_actions = [
        i
        for i in range(len(argv) - 2)
        if argv[i : i + 3] == ["--ro-bind", str(actions_dir), str(actions_dir)]
    ]
    assert ro_actions
    assert ro_actions[0] > argv.index(str(secret_repo))
    if Path("/run/user").is_dir():
        assert "/run/user" in argv
    assert argv[-3:] == ["--", "ls", "-la"]
    assert env == {"PATH": "/usr/bin:/bin", "TERM": "xterm", "HOME": str(home_dir)}


@pytest.mark.skipif(not shutil.which("kubectl"), reason="kubectl unavailable")
def test_sandbox_scopes_explicit_multi_context_kubeconfig(tmp_path: Path) -> None:
    multi_kubeconfig = tmp_path / "multi.kubeconfig"
    multi_kubeconfig.write_text(
        "apiVersion: v1\n"
        "kind: Config\n"
        "current-context: prod-gke\n"
        "clusters:\n"
        "  - name: eval-cluster\n"
        "    cluster: {server: https://127.0.0.1:6443}\n"
        "  - name: prod-cluster\n"
        "    cluster: {server: https://prod.example.invalid}\n"
        "users:\n"
        "  - name: eval-user\n"
        "    user: {token: eval-token}\n"
        "  - name: prod-user\n"
        "    user: {token: prod-secret-token}\n"
        "contexts:\n"
        "  - name: kind-eval\n"
        "    context: {cluster: eval-cluster, user: eval-user}\n"
        "  - name: prod-gke\n"
        "    context: {cluster: prod-cluster, user: prod-user}\n",
        encoding="utf-8",
    )
    k8s_task = DeploymentTask.model_validate(
        {
            "task": {"objective": "Deploy on kind-eval"},
            "sources": {"repositories": ["demo"]},
            "environment": {
                "type": "kubernetes",
                "context": "kind-eval",
                "kubeconfig": str(multi_kubeconfig),
            },
        }
    )
    scoped = _export_scoped_kubeconfig(k8s_task, tmp_path / "scoped.kubeconfig")

    assert scoped is not None
    assert scoped != multi_kubeconfig.resolve()
    scoped_text = scoped.read_text(encoding="utf-8")
    assert "kind-eval" in scoped_text
    assert "eval-token" in scoped_text
    assert "prod-gke" not in scoped_text
    assert "prod-secret-token" not in scoped_text


@pytest.mark.skipif(not _bwrap_supported(), reason="bwrap user namespaces unavailable here")
def test_sandbox_live_hides_repo_and_strips_api_keys(tmp_path: Path) -> None:
    hidden_repo = tmp_path / "hidden-repo"
    hidden_repo.mkdir()
    (hidden_repo / "holdout.yaml").write_text("SECRET_TEST_TASK", encoding="utf-8")
    # Nest workspace inside hidden_repo (mirrors .pheragent/evals/<run>/workspace).
    workspace = hidden_repo / ".pheragent" / "evals" / "run" / "workspace"
    workspace.mkdir(parents=True)

    sb = Sandbox.for_run(workspace, _shell_task(), hide_paths=(hidden_repo,))

    # Hidden repo files outside workspace are invisible inside sandbox.
    argv, env = sb.wrap(
        ["test", "-e", str(hidden_repo / "holdout.yaml")],
        {"PATH": "/usr/bin:/bin", "OPENAI_API_KEY": "sk-live-secret"},
    )
    assert subprocess.run(argv, env=env, check=False).returncode != 0

    # Host secrets are stripped from env.
    argv, env = sb.wrap(
        ["env"],
        {"PATH": "/usr/bin:/bin", "OPENAI_API_KEY": "sk-live-secret"},
    )
    res = subprocess.run(argv, env=env, capture_output=True, text=True, check=False)
    assert res.returncode == 0
    assert "OPENAI_API_KEY" not in res.stdout

    # Writing inside workspace succeeds; writing outside fails (read-only root).
    argv, env = sb.wrap(["touch", str(workspace / "ok.txt")], {"PATH": "/usr/bin:/bin"})
    assert subprocess.run(argv, env=env, check=False).returncode == 0
    assert (workspace / "ok.txt").is_file()

    # Writing to /tmp stays inside isolated tmpfs (never hits host); host root is read-only.
    argv, env = sb.wrap(["touch", str(tmp_path / "escape.txt")], {"PATH": "/usr/bin:/bin"})
    subprocess.run(argv, env=env, capture_output=True, check=False)
    assert not (tmp_path / "escape.txt").exists()

    argv, env = sb.wrap(
        ["touch", str(Path.home() / ".pheragent-sandbox-probe")], {"PATH": "/usr/bin:/bin"}
    )
    assert subprocess.run(argv, env=env, capture_output=True, check=False).returncode != 0
