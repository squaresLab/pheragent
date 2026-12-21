from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

from pheragent.cli import _build_parser
from pheragent.deployment import cli as deploy_cli
from pheragent.deployment import init_task, sandbox
from pheragent.deployment.llm import LLMClient
from pheragent.deployment.task import DeploymentTask


def test_init_subcommand_parses_flags(tmp_path: Path) -> None:
    args = _build_parser().parse_args(
        [
            "init",
            "--repo",
            "https://github.com/example/app.git",
            "--target",
            "kubernetes",
            "--context",
            "prod-eks",
            "--namespace",
            "app",
            "--objective",
            "Deploy example app",
            "--output",
            str(tmp_path / "task.yaml"),
            "--yes",
        ]
    )
    assert args.command == "init"
    assert args.repo == ["https://github.com/example/app.git"]
    assert args.target == "kubernetes"
    assert args.context == "prod-eks"
    assert args.namespace == ["app"]
    assert args.yes is True


def test_collect_repo_context_reads_local_repo_signals(tmp_path: Path) -> None:
    repo = tmp_path / "demo-app"
    repo.mkdir()
    (repo / "README.md").write_text("# Demo App\nRun `docker compose up -d`.\n", encoding="utf-8")
    (repo / "docker-compose.yml").write_text(
        "services:\n  web:\n    image: demo:1.0\n    ports: ['8080:8080']\n",
        encoding="utf-8",
    )

    context, warnings = init_task.collect_repo_context([str(repo)], base=tmp_path)
    assert warnings == []
    assert "Demo App" in context
    assert "docker-compose.yml" in context
    assert "8080:8080" in context


def test_draft_and_critique_task_tightens_checks_and_validates_posix_syntax(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    weak_task = DeploymentTask.model_validate(
        {
            "task": {
                "objective": "Deploy demo",
                "check": ["curl -fsS -o /dev/null http://localhost:8080/"],
            },
            "sources": {"repositories": ["https://github.com/example/demo.git"]},
            "environment": {"type": "shell"},
        }
    )
    strong_task = DeploymentTask.model_validate(
        {
            "task": {
                "objective": "Deploy demo",
                "check": [
                    "docker ps --filter publish=8080 -q | grep -q .",
                    "curl -fsS http://localhost:8080/health | grep -q UP",
                ],
            },
            "sources": {"repositories": ["https://github.com/example/demo.git"]},
            "environment": {"type": "shell"},
        }
    )

    def _fake_complete(self, model_cls, **_kw):
        if model_cls is init_task.TaskDraft:
            return init_task.TaskDraft(task=weak_task, notes=["Uses Docker Compose"]), {}
        assert model_cls is init_task.TaskCritique
        return (
            init_task.TaskCritique(
                issues=["Replaced bare -o /dev/null with docker ps + /health UP check"],
                revised_task=strong_task,
            ),
            {},
        )

    monkeypatch.setattr(LLMClient, "complete", _fake_complete)
    final_task, issues, notes = init_task.draft_and_critique_task(
        repos=["https://github.com/example/demo.git"],
        target_type="shell",
        context=None,
        allowed_namespaces=[],
        objective="Deploy demo",
        repo_context="README: demo",
        model="gpt-5.6-terra",
    )
    assert len(final_task.task.check) == 2
    assert any("docker ps" in c for c in final_task.task.check)
    assert any("-o /dev/null" in item for item in issues)
    assert notes == ["Uses Docker Compose"]

    # Broken POSIX sh syntax in task.check is caught deterministically.
    bad_task = DeploymentTask.model_validate(
        {
            "task": {"objective": "Broken", "check": ["if true; then echo missing_fi"]},
            "sources": {"repositories": ["demo"]},
            "environment": {"type": "shell"},
        }
    )
    syntax_errs = init_task.validate_checks_syntax(bad_task)
    assert len(syntax_errs) == 1
    assert "POSIX sh syntax error" in syntax_errs[0]


def test_run_init_command_supports_revision_and_save(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "svc"
    repo.mkdir()
    (repo / "README.md").write_text("# Svc\n", encoding="utf-8")
    out_file = tmp_path / "task.yaml"

    monkeypatch.setattr(init_task, "check_credentials", lambda _m: None)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)

    seen_feedback: list[str | None] = []

    def _fake_draft_and_critique(**kwargs):
        seen_feedback.append(kwargs.get("feedback"))
        obj = "Deploy svc with TLS" if kwargs.get("feedback") else "Deploy svc"
        t = DeploymentTask.model_validate(
            {
                "task": {"objective": obj, "check": ["curl -fsS http://localhost:8080/health | grep -q UP"]},
                "sources": {"repositories": [str(repo)]},
                "environment": {"type": "shell"},
            }
        )
        return t, [], []

    monkeypatch.setattr(init_task, "draft_and_critique_task", _fake_draft_and_critique)

    responses = iter(["r", "Add TLS requirement", "s"])
    monkeypatch.setattr("builtins.input", lambda _p="": next(responses))

    args = _build_parser().parse_args(
        [
            "init",
            "--repo",
            str(repo),
            "--target",
            "shell",
            "--objective",
            "Deploy svc",
            "--output",
            str(out_file),
        ]
    )
    rc = init_task.run_init_command(args)
    assert rc == 0
    assert seen_feedback == [None, "Add TLS requirement"]
    saved = DeploymentTask.model_validate(yaml.safe_load(out_file.read_text(encoding="utf-8")))
    assert saved.task.objective == "Deploy svc with TLS"


def test_macos_sandbox_defaults_off_and_explicit_sandbox_errors_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sandbox.sys, "platform", "darwin")
    assert sandbox.sandbox_supported() is False
    assert deploy_cli._resolve_sandbox_flag(None) is False
    assert deploy_cli._resolve_sandbox_flag(False) is False
    with pytest.raises(RuntimeError, match="requires Linux with bubblewrap"):
        deploy_cli._resolve_sandbox_flag(True)


def test_probe_clean_target_and_init_test_action(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from pheragent.deployment.runtime import probe_clean_target

    repo = tmp_path / "svc"
    repo.mkdir()
    (repo / "README.md").write_text("# Svc\n", encoding="utf-8")

    # Vacuous check passes on empty target -> already_passing=True.
    vacuous = DeploymentTask.model_validate(
        {
            "task": {"objective": "Vacuous", "check": ['test "${host_port:-}" = "8088"']},
            "sources": {"repositories": [str(repo)]},
            "environment": {"type": "shell"},
            "inputs": {"host_port": {"value": "8088"}},
        }
    )
    assert probe_clean_target(vacuous, cwd=tmp_path)[0] is True

    # Real check fails on empty target -> already_passing=False with diagnostic detail.
    clean = DeploymentTask.model_validate(
        {
            "task": {"objective": "Real", "check": ["test -f does-not-exist-yet"]},
            "sources": {"repositories": [str(repo)]},
            "environment": {"type": "shell"},
        }
    )
    already_passing, detail = probe_clean_target(clean, cwd=tmp_path)
    assert already_passing is False
    assert "check #1 exited 1" in detail

    # In `pheragent init`, [t] flags vacuous check and feeds probe warning into [r] revise.
    out_file = tmp_path / "task.yaml"
    monkeypatch.setattr(init_task, "check_credentials", lambda _m: None)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    seen_feedback: list[str | None] = []

    def _fake_draft(**kwargs):
        seen_feedback.append(kwargs.get("feedback"))
        return (clean if kwargs.get("feedback") else vacuous), [], []

    monkeypatch.setattr(init_task, "draft_and_critique_task", _fake_draft)
    responses = iter(["t", "r", "Check the actual file", "t", "s"])
    monkeypatch.setattr("builtins.input", lambda _p="": next(responses))
    args = _build_parser().parse_args(
        [
            "init",
            "--repo",
            str(repo),
            "--target",
            "shell",
            "--objective",
            "Deploy svc",
            "--output",
            str(out_file),
        ]
    )
    assert init_task.run_init_command(args) == 0
    captured = capsys.readouterr()
    assert "Clean-target preflight probe FAILED" in captured.err
    assert "OK (clean-target invariant)" in captured.out
    assert seen_feedback[1] is not None
    assert "Clean-target preflight probe FAILED" in seen_feedback[1]
    assert "Check the actual file" in seen_feedback[1]


def test_deploy_preflight_warns_and_aborts_when_check_already_passes(tmp_path: Path) -> None:
    from pheragent.deployment.agent import run_deployment_agent
    from pheragent.deployment.task import Decision

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "README.md").write_text("# Demo\n", encoding="utf-8")
    task_file = tmp_path / "task.yaml"
    task_file.write_text(
        yaml.safe_dump(
            {
                "task": {"objective": "Demo", "check": ["true"]},
                "sources": {"repositories": [str(repo)]},
                "environment": {"type": "shell"},
                "budgets": {"max_cycles": 4, "max_runtime_minutes": 2},
            }
        ),
        encoding="utf-8",
    )

    called = {"decide": 0}

    def _decide(_payload, _iteration):
        called["decide"] += 1
        return Decision(action="finish", reason="done", deployed=False), {}

    report = run_deployment_agent(
        task_file,
        tmp_path / "run-abort",
        execute=True,
        decide=_decide,
        preflight_handler=lambda: False,
    )
    assert report["status"] == "ABORTED"
    assert report["preflight_passed"] is True
    assert called["decide"] == 0
