from pathlib import Path

from pheragent.deployment.history import RunHistory, _runbook_command, _source_location
from pheragent.deployment.task import DeploymentTask


def test_history_is_append_only_and_accumulates_usage(tmp_path: Path) -> None:
    history = RunHistory(tmp_path)
    history.append("decision", usage={"requests": 1, "input_tokens": 20})
    history.append("decision", usage={"requests": 1, "input_tokens": 10})

    restored = RunHistory(tmp_path)

    assert restored.usage() == {"requests": 2, "input_tokens": 30}
    assert [event["sequence"] for event in restored.events()] == [1, 2]


def test_runbook_source_location_omits_url_credentials() -> None:
    assert _source_location("https://user:secret@example.org/repo.git") == (
        "https://example.org/repo.git"
    )


def test_latest_plan_rebuilds_from_append_only_events(tmp_path: Path) -> None:
    history = RunHistory(tmp_path)
    history.append("plan_updated", content="- [ ] Database", source="shell")
    history.append("plan_updated", content="- [x] Database", source="shell")

    restored = RunHistory(tmp_path)
    assert restored.latest_plan() == "- [x] Database"
    assert len(restored.events()) == 2


def test_recent_decisions_pairs_results_and_keeps_ten(tmp_path: Path) -> None:
    history = RunHistory(tmp_path)
    for iteration in range(12):
        history.append(
            "decision",
            iteration=iteration,
            value={"action": "shell", "reason": "inspect", "command": ["ls"]},
            usage={"input_tokens": 20},
        )
        history.append(
            "shell_result",
            iteration=iteration,
            result={"status": "succeeded", "execution": {"stdout": "source file contents"}},
        )

    recent = RunHistory(tmp_path).recent_decisions()

    assert [turn["iteration"] for turn in recent] == list(range(2, 12))
    assert recent[-1]["decision"] == {"action": "shell", "reason": "inspect", "command": ["ls"]}
    assert recent[-1]["result"] == {
        "event_sequence": 24,
        "status": "succeeded",
        "execution": {"stdout": "source file contents"},
    }


def test_recent_decisions_includes_input_record_and_unfinished_actions(tmp_path: Path) -> None:
    history = RunHistory(tmp_path)
    for iteration, action, result_event in (
        (1, "ask", "input_result"),
        (2, "record", "record_result"),
        (3, "shell", None),
    ):
        history.append("decision", iteration=iteration, value={"action": action, "reason": action})
        if result_event:
            history.append(result_event, iteration=iteration, result={"status": "recorded"})

    recent = RunHistory(tmp_path).recent_decisions()

    assert [turn["result"]["status"] for turn in recent] == [
        "recorded",
        "recorded",
        "not_recorded",
    ]
    assert recent[-1]["decision_event"] == 5


def test_recent_decisions_previews_old_output_without_changing_events(tmp_path: Path) -> None:
    history = RunHistory(tmp_path)
    output = "first line\nsecond line\n" + "middle\n" * 300 + "last line\n"
    history.append("decision", iteration=1, value={"action": "shell", "command": ["inspect"]})
    history.append(
        "shell_result",
        iteration=1,
        result={
            "status": "succeeded",
            "execution": {
                "exit_code": 0,
                "stdout": output,
                "output_log": str(tmp_path / "actions/0001.log"),
                "output_lines": 303,
            },
        },
    )
    history.append("decision", iteration=2, value={"action": "shell", "command": ["verify"]})
    latest_output = "fresh error\n" * 200
    history.append(
        "shell_result",
        iteration=2,
        result={"status": "failed", "execution": {"stdout": latest_output, "exit_code": 1}},
    )

    recent = history.recent_decisions()

    preview = recent[0]["result"]["execution"]["stdout"]
    assert preview.startswith("first line\nsecond line\n")
    assert "296 complete lines" in preview
    assert "actions/0001.log" in preview
    assert preview.endswith("last line\n")
    assert recent[0]["result"]["execution"]["output_lines"] == 303
    assert recent[-1]["result"]["execution"]["stdout"] == latest_output
    assert history.events()[1]["result"]["execution"]["stdout"] == output


def test_recent_decisions_previews_long_line_and_deduplicates_exact_results(tmp_path: Path) -> None:
    history = RunHistory(tmp_path)
    output = '{"details":"' + "x" * 3_000 + '"}'
    for iteration in range(1, 5):
        history.append(
            "decision", iteration=iteration, value={"action": "shell", "command": ["inspect"]}
        )
        history.append(
            "shell_result",
            iteration=iteration,
            result={
                "status": "failed" if iteration == 3 else "succeeded",
                "execution": {"exit_code": 1 if iteration == 3 else 0, "stdout": output},
            },
        )

    recent = history.recent_decisions()

    assert "0 complete lines" in recent[0]["result"]["execution"]["stdout"]
    assert "events.jsonl event 2" in recent[0]["result"]["execution"]["stdout"]
    assert recent[1]["result"]["execution"]["stdout"] == "[same output as result event 2]"
    assert "same output" not in recent[2]["result"]["execution"]["stdout"]
    assert recent[3]["result"]["execution"]["stdout"] == output


def test_runbook_contains_only_successful_recorded_changes(tmp_path: Path) -> None:
    history = RunHistory(tmp_path)
    history.append(
        "sources_acquired",
        sources={
            "sources": [
                {
                    "id": "repo",
                    "location": "https://example.invalid/repo.git",
                    "resolved_revision": "a" * 40,
                    "content_hash": "b" * 64,
                }
            ]
        },
    )
    history.append(
        "shell_result",
        command=["sed", "-i", "s/old/new/", "install.sh"],
        working_directory="repo/deploy",
        state_changing=True,
        exit_code=0,
    )
    changed = history.append(
        "shell_result",
        command=["./install.sh"],
        working_directory="repo/deploy",
        state_changing=True,
        exit_code=0,
    )
    history.append(
        "shell_result",
        command=["appctl", "status"],
        working_directory="repo/deploy",
        state_changing=False,
        exit_code=0,
    )
    history.append(
        "component_recorded",
        component="database",
        deployed=True,
        evidence_events=[changed["sequence"]],
    )

    task = DeploymentTask.model_validate(
        {
            "task": {"objective": "Deploy the database"},
            "sources": {"repositories": ["https://example.invalid/repo.git"]},
            "environment": {"type": "shell"},
        }
    )
    runbook = history.runbook(task)

    assert "https://example.invalid/repo.git @ " + "a" * 40 in runbook
    assert 'git init -q "$WORKSPACE"/repo' in runbook
    assert 'git -C "$WORKSPACE"/repo remote add origin https://example.invalid/repo.git' in runbook
    assert 'git -C "$WORKSPACE"/repo fetch -q --depth 1 origin ' + "a" * 40 in runbook
    assert 'git -C "$WORKSPACE"/repo checkout -q ' + "a" * 40 in runbook
    # Deterministic extraction captures earlier config tweaks automatically.
    assert "sed -i s/old/new/ install.sh" in runbook
    assert "./install.sh" in runbook
    assert runbook.index("sed -i") < runbook.index("./install.sh")
    assert "appctl status" not in runbook
    assert "INCOMPLETE" in runbook
    assert "has no recorded component check" in runbook
    assert runbook.index("exit 1") < runbook.index("./install.sh")


def test_runbook_names_sensitive_input_without_storing_its_value(tmp_path: Path) -> None:
    history = RunHistory(tmp_path)
    history.append(
        "sources_acquired",
        sources={
            "sources": [
                {
                    "id": "repo",
                    "kind": "local_directory",
                    "location": "repo",
                    "content_hash": "a" * 64,
                }
            ]
        },
    )
    history.append(
        "decision",
        iteration=1,
        value={
            "action": "ask",
            "required_inputs": [
                {"name": "INSTALL_ANSWER", "prompt": "Confirm installation", "sensitive": True}
            ],
        },
    )
    history.append("decision", iteration=2, value={"action": "shell"})
    installed = history.append(
        "shell_result",
        iteration=2,
        command=["./install.sh"],
        working_directory="repo",
        state_changing=True,
        exit_code=0,
        result={"policy": "high_risk_approval: host-level change"},
    )
    checked = history.append(
        "shell_result",
        iteration=3,
        command=["test", "-f", "ready"],
        working_directory="repo",
        state_changing=False,
        exit_code=0,
    )
    history.append(
        "component_recorded",
        component="application",
        deployed=True,
        evidence_events=[installed["sequence"], checked["sequence"]],
        verification_events=[checked["sequence"]],
    )
    task = DeploymentTask.model_validate(
        {
            "task": {
                "objective": "Deploy application",
                "check": ["curl", "-fsS", "http://localhost:8080/"],
            },
            "sources": {"repositories": ["repo"]},
            "environment": {"type": "shell"},
            "inputs": {"INSTALL_ANSWER": {"from_env": "SECRET_ANSWER", "sensitive": True}},
        }
    )

    runbook = history.runbook(task)

    assert "HUMAN INPUT INSTALL_ANSWER: Confirm installation" in runbook
    assert "${SECRET_ANSWER:?Provide INSTALL_ANSWER}" in runbook
    assert "export SECRET_ANSWER" in runbook
    assert "./install.sh" in runbook
    assert "HUMAN APPROVAL required for application" in runbook
    assert "Final acceptance check" in runbook
    assert "curl -fsS http://localhost:8080/" in runbook
    assert "INCOMPLETE" not in runbook

    history.append(
        "component_recorded",
        component="application",
        deployed=True,
        evidence_events=[installed["sequence"]],
        verification_events=[installed["sequence"]],
    )
    assert "application check changes state" in history.runbook(task)


def test_runbook_command_normalizes_absolute_working_directory(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    workspace = run_dir / "workspace"
    workspace.mkdir(parents=True)
    event = {
        "command": ["./install.sh", str(workspace / "repo" / "config.yaml")],
        "working_directory": str(workspace / "repo"),
    }
    command = _runbook_command(event, run_dir)
    assert command == '(cd "$WORKSPACE"/repo && ./install.sh "$WORKSPACE"/repo/config.yaml)'

    event_escaping = {
        "command": ["./install.sh"],
        "working_directory": "/etc",
    }
    assert _runbook_command(event_escaping, run_dir) is None


def test_runbook_ignores_plan_edits_in_uncited_changes(tmp_path: Path) -> None:
    history = RunHistory(tmp_path)
    history.append(
        "sources_acquired",
        sources={
            "sources": [
                {
                    "id": "repo",
                    "location": "https://example.invalid/repo.git",
                    "resolved_revision": "a" * 40,
                }
            ]
        },
    )
    history.append(
        "shell_result",
        command=["python3", "-c", "Path('plan.md').write_text('# plan')"],
        working_directory="repo",
        state_changing=True,
        exit_code=0,
    )
    installed = history.append(
        "shell_result",
        command=["./install.sh"],
        working_directory="repo",
        state_changing=True,
        exit_code=0,
    )
    history.append(
        "shell_result",
        command=["sed", "-i", "s/a/b/", "plan.md"],
        working_directory="repo",
        state_changing=True,
        exit_code=0,
    )
    checked = history.append(
        "shell_result",
        command=["test", "-f", "ready"],
        working_directory="repo",
        state_changing=False,
        exit_code=0,
    )
    history.append(
        "component_recorded",
        component="application",
        deployed=True,
        evidence_events=[installed["sequence"], checked["sequence"]],
        verification_events=[checked["sequence"]],
    )
    task = DeploymentTask.model_validate(
        {
            "task": {
                "objective": "Deploy application",
            },
            "sources": {"repositories": ["repo"]},
            "environment": {"type": "shell"},
        }
    )
    runbook = history.runbook(task)
    assert "omits successful changes" not in runbook
    assert "plan.md" not in runbook
    assert "./install.sh" in runbook


def test_runbook_ignores_rejected_stdin_keeps_source_name_and_guards_approval(
    tmp_path: Path,
) -> None:
    history = RunHistory(tmp_path)
    history.append(
        "sources_acquired",
        sources={
            "sources": [
                {
                    "id": "unwired-secret",
                    "location": "unwired-secret",
                    "content_hash": "abc123",
                }
            ]
        },
    )
    # Rejected stdin_input from an attempted plan.md write must not leak into runbook.sh.
    history.append(
        "decision",
        iteration=1,
        value={"action": "shell", "reason": "bad plan write", "stdin_input": "ChecklistText"},
    )
    history.append(
        "shell_result",
        iteration=1,
        command=["cat"],
        working_directory="unwired-secret",
        state_changing=True,
        exit_code=None,
        result={"status": "needs_revision"},
    )
    history.append("decision", iteration=2, value={"action": "shell", "reason": "install"})
    installed = history.append(
        "shell_result",
        iteration=2,
        command=["./install.sh"],
        working_directory="unwired-secret",
        state_changing=True,
        exit_code=0,
        result={"policy": "high_risk_approval: host"},
    )
    checked = history.append(
        "shell_result",
        iteration=3,
        command=["test", "-f", "ready"],
        working_directory="unwired-secret",
        state_changing=False,
        exit_code=0,
    )
    history.append(
        "component_recorded",
        component="app",
        deployed=True,
        evidence_events=[installed["sequence"], checked["sequence"]],
        verification_events=[checked["sequence"]],
    )
    task = DeploymentTask.model_validate(
        {
            "task": {"objective": "Deploy unwired-secret"},
            "sources": {"repositories": ["unwired-secret"]},
            "environment": {"type": "shell"},
        }
    )

    runbook = history.runbook(task)
    assert "ChecklistText" not in runbook
    assert "# Source unwired-secret: unwired-secret @ abc123" in runbook
    assert 'if [ "${RUNBOOK_AUTO_APPROVE:-}" != "1" ]; then' in runbook


def test_runbook_accepts_final_check_after_fix_and_rejects_stale_only_check(
    tmp_path: Path,
) -> None:
    history = RunHistory(tmp_path)
    history.append(
        "sources_acquired",
        sources={"sources": [{"id": "repo", "location": "repo", "content_hash": "abc"}]},
    )
    a1 = history.append(
        "shell_result",
        command=["docker", "compose", "up", "-d"],
        working_directory="repo",
        state_changing=True,
        exit_code=0,
    )
    c1 = history.append(
        "shell_result",
        command=["curl", "-fsS", "http://localhost:3000/health"],
        working_directory="repo",
        state_changing=False,
        exit_code=0,
    )
    a2 = history.append(
        "shell_result",
        command=["docker", "compose", "restart"],
        working_directory="repo",
        state_changing=True,
        exit_code=0,
    )
    c2 = history.append(
        "shell_result",
        command=["curl", "-fsS", "http://localhost:3000/health"],
        working_directory="repo",
        state_changing=False,
        exit_code=0,
    )
    history.append(
        "component_recorded",
        component="web",
        deployed=True,
        evidence_events=[a1["sequence"], c1["sequence"], a2["sequence"], c2["sequence"]],
        verification_events=[c1["sequence"], c2["sequence"]],
    )
    task = DeploymentTask.model_validate(
        {
            "task": {"objective": "Deploy web"},
            "sources": {"repositories": ["repo"]},
            "environment": {"type": "shell"},
        }
    )
    runbook = history.runbook(task)
    assert "INCOMPLETE" not in runbook
    assert "docker compose up -d" in runbook
    assert "docker compose restart" in runbook

    # If only the stale check (c1) is recorded after a2, it must still be flagged.
    history.append(
        "component_recorded",
        component="web",
        deployed=True,
        evidence_events=[a1["sequence"], c1["sequence"], a2["sequence"]],
        verification_events=[c1["sequence"]],
    )
    assert "check predates its last action" in history.runbook(task)


def test_synthesize_runbook_preserves_deterministic_envelope_and_logs_usage(
    tmp_path: Path, monkeypatch
) -> None:
    from pheragent.deployment.llm import LLMClient
    from pheragent.deployment.runbook import RunbookDraft, synthesize_runbook

    history = RunHistory(tmp_path)
    history.append(
        "sources_acquired",
        sources={
            "sources": [
                {
                    "id": "app",
                    "kind": "git",
                    "location": "https://example.org/app.git",
                    "resolved_revision": "deadbeef1234",
                }
            ]
        },
    )
    history.append(
        "shell_result",
        iteration=1,
        command=["helm", "upgrade", "--install", "app", "./chart"],
        working_directory="app",
        state_changing=True,
        exit_code=0,
        result={"status": "succeeded", "execution": {"exit_code": 0}},
    )
    (tmp_path / "workspace.diff").write_text("+replicas: 2\n", encoding="utf-8")

    task = DeploymentTask.model_validate(
        {
            "task": {
                "objective": "Deploy app to kind-eval",
                "check": ["kubectl --context kind-eval -n app get pods"],
            },
            "sources": {"repositories": ["app"]},
            "environment": {"type": "kubernetes", "context": "kind-eval"},
        }
    )

    seen_payloads: list[dict] = []

    def _fake_complete(self, _model_cls, *, instructions, payload, **_kw):
        seen_payloads.append(payload)
        if len(seen_payloads) == 1:
            return (
                RunbookDraft(
                    script=(
                        "```sh\n"
                        "#!/bin/sh\n"
                        "set -eu\n"
                        '(cd "$WORKSPACE"/app && helm upgrade --install app ./chart --wait)\n'
                        "export API_TOKEN=super-secret-value\n"
                        "```"
                    )
                ),
                {"input_tokens": 120, "output_tokens": 40, "total_tokens": 160, "requests": 1},
            )
        return (
            RunbookDraft(
                script=(
                    '(cd "$WORKSPACE"/app && helm upgrade --install app ./chart --wait)\n'
                    'export API_TOKEN="$(openssl rand -hex 16)"\n'
                )
            ),
            {"input_tokens": 100, "output_tokens": 30, "total_tokens": 130, "requests": 1},
        )

    monkeypatch.setattr(LLMClient, "complete", _fake_complete)
    script = synthesize_runbook(tmp_path, history, task, model="gpt-5.6-terra")

    assert 'KUBECONFIG="${KUBECONFIG:-$HOME/.kube/config}"' in script
    assert 'git -C "$WORKSPACE"/app checkout -q deadbeef1234' in script
    assert '(cd "$WORKSPACE"/app && helm upgrade --install app ./chart --wait)' in script
    assert "super-secret-value" not in script
    assert "[REDACTED]" not in script
    assert "openssl rand -hex 16" in script
    assert "```" not in script
    assert script.count("#!/bin/sh") == 1
    assert 'KUBE_CONTEXT="${KUBE_CONTEXT:-kind-eval}"' in script
    assert '(cd "$WORKSPACE" && kubectl --context "$KUBE_CONTEXT" -n app get pods)' in script
    assert seen_payloads[0]["workspace_diff"] == "+replicas: 2\n"
    assert "[REDACTED]" in seen_payloads[1]["validation_error"]
    assert history.usage()["total_tokens"] == 290


def test_history_append_redacts_flag_and_dict_secrets_without_corrupting_json(
    tmp_path: Path,
) -> None:
    history = RunHistory(tmp_path)
    saved = history.append(
        "shell_result",
        iteration=1,
        command=["cli", "--password=supersecret", "--token", "abc", "next"],
        auth={"password": "dict-secret", "token": "${TOKEN_REF}"},
    )

    assert saved["command"] == ["cli", "--password=[REDACTED]", "--token", "abc", "next"]
    assert saved["auth"] == {"password": "[REDACTED]", "token": "${TOKEN_REF}"}
    reloaded = RunHistory(tmp_path).events()
    assert len(reloaded) == 1
    assert reloaded[0]["command"][1] == "--password=[REDACTED]"
    assert reloaded[0]["auth"]["password"] == "[REDACTED]"
    assert reloaded[0]["auth"]["token"] == "${TOKEN_REF}"


def test_history_multiturn_messages_preserve_batches_prefix_and_compaction(tmp_path: Path) -> None:
    history = RunHistory(tmp_path)
    history.append(
        "decision",
        iteration=1,
        value={"action": "shell", "reason": "inspect", "commands": [["ls"], ["pwd"]]},
    )
    history.append(
        "shell_result",
        iteration=1,
        command=["ls"],
        exit_code=0,
        result={
            "status": "succeeded",
            "command": ["ls"],
            "execution": {
                "exit_code": 0,
                "stdout": "README.md\n",
                "output_log": "actions/0001-01.log",
            },
        },
    )
    history.append(
        "shell_result",
        iteration=1,
        command=["pwd"],
        exit_code=0,
        result={
            "status": "succeeded",
            "command": ["pwd"],
            "execution": {"exit_code": 0, "stdout": "/work\n", "output_log": "actions/0001-02.log"},
        },
    )

    recent = history.recent_decisions(limit=10)
    assert len(recent) == 1
    assert [r["command"] for r in recent[0]["results"]] == [["ls"], ["pwd"]]

    task_ctx = {"objective": "Deploy app"}
    msgs = history.conversation_messages(
        task_ctx, limit=10, tail_notes={"remaining_budget": {"requests": 9}}
    )
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"]
    assert "Deploy app" in msgs[0]["content"]
    assert "remaining_budget" not in msgs[0]["content"]
    assert "README.md" in msgs[2]["content"]
    assert "/work" in msgs[2]["content"]
    assert "remaining_budget" in msgs[2]["content"]

    compact = history.conversation_messages(task_ctx, limit=10, compact_outputs=True)
    assert "[output omitted for retry; read actions/0001-01.log]" in compact[2]["content"]
    assert "README.md" not in compact[2]["content"]


def test_redact_secrets_preserves_nested_paren_runtime_generators() -> None:
    from pheragent.deployment.redaction import redact_secrets

    gen = "MINIO_ROOT_PASSWORD=$(python3 -c 'import secrets; print(secrets.token_urlsafe(16))')"
    assert redact_secrets(gen) == gen

    inline = (
        "docker run -d -p 9000:9000 "
        "-e MINIO_ROOT_PASSWORD=$(python3 -c 'import secrets; print(secrets.token_hex(16))') "
        "minio:latest"
    )
    assert redact_secrets(inline) == inline

    leaked = "MINIO_ROOT_PASSWORD=$(echo literal-secret)"
    assert redact_secrets(leaked) == "MINIO_ROOT_PASSWORD=[REDACTED]"


def test_synthesize_and_repair_runbook_validate_posix_syntax(tmp_path: Path, monkeypatch) -> None:
    from pheragent.deployment.llm import LLMClient
    from pheragent.deployment.runbook import RunbookDraft, repair_runbook, synthesize_runbook

    history = RunHistory(tmp_path)
    task = DeploymentTask.model_validate(
        {
            "task": {"objective": "Deploy demo"},
            "sources": {"repositories": ["demo"]},
            "environment": {"type": "shell"},
        }
    )
    calls: list[dict] = []

    def _fake_complete(self, _model_cls, *, instructions, payload, **_kw):
        calls.append(payload)
        if len(calls) == 1:
            # Missing closing brace — should fail sh -n and trigger syntax repair.
            return (
                RunbookDraft(script='(cd "$WORKSPACE" && {\n  echo hi\n)'),
                {"input_tokens": 50, "output_tokens": 20, "total_tokens": 70, "requests": 1},
            )
        return (
            RunbookDraft(script='(cd "$WORKSPACE" && echo hi)'),
            {"input_tokens": 60, "output_tokens": 20, "total_tokens": 80, "requests": 1},
        )

    monkeypatch.setattr(LLMClient, "complete", _fake_complete)
    script = synthesize_runbook(tmp_path, history, task, model="gpt-5.6-terra")

    assert len(calls) == 2
    assert "POSIX sh syntax error" in calls[1]["validation_error"]
    assert '(cd "$WORKSPACE" && echo hi)' in script

    repaired = repair_runbook(
        tmp_path,
        history,
        task,
        model="gpt-5.6-terra",
        current_script=script,
        error="exit 1: container unhealthy",
    )
    assert '(cd "$WORKSPACE" && echo hi)' in repaired
    assert calls[2]["validation_error"] == "exit 1: container unhealthy"
    assert history.usage()["total_tokens"] == 230


def test_runbook_header_shallow_git_fetch_checks_out_pinned_sha(tmp_path: Path) -> None:
    import subprocess

    remote = tmp_path / "remote"
    remote.mkdir()
    subprocess.run(["git", "init", "-q", str(remote)], check=True)
    subprocess.run(["git", "-C", str(remote), "config", "user.email", "t@e.st"], check=True)
    subprocess.run(["git", "-C", str(remote), "config", "user.name", "Test"], check=True)
    (remote / "app.txt").write_text("v1\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(remote), "add", "app.txt"], check=True)
    subprocess.run(["git", "-C", str(remote), "commit", "-q", "-m", "v1"], check=True)
    sha1 = subprocess.check_output(
        ["git", "-C", str(remote), "rev-parse", "HEAD"], text=True
    ).strip()
    (remote / "app.txt").write_text("v2\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(remote), "commit", "-q", "-am", "v2"], check=True)

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    history = RunHistory(run_dir)
    history.append(
        "sources_acquired",
        sources={
            "sources": [
                {
                    "id": "demo",
                    "kind": "git",
                    "location": str(remote),
                    "resolved_revision": sha1,
                }
            ]
        },
    )
    task = DeploymentTask.model_validate(
        {
            "task": {"objective": "Deploy demo"},
            "sources": {"repositories": ["demo"]},
            "environment": {"type": "shell"},
        }
    )
    header_lines, gaps = history.runbook_header(task)
    assert not gaps
    script_path = run_dir / "runbook.sh"
    script_path.write_text("\n".join(header_lines) + "\n", encoding="utf-8")

    ws = tmp_path / "ws"
    completed = subprocess.run(
        ["sh", str(script_path)],
        env={"PATH": "/usr/bin:/bin", "RUNBOOK_WORKSPACE": str(ws)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert (ws / "demo" / "app.txt").read_text(encoding="utf-8") == "v1\n"


def test_synthesize_runbook_includes_failed_state_changing_commands_only(
    tmp_path: Path, monkeypatch
) -> None:
    from pheragent.deployment.llm import LLMClient
    from pheragent.deployment.runbook import RunbookDraft, synthesize_runbook

    history = RunHistory(tmp_path)
    history.append(
        "shell_result",
        iteration=1,
        command=["ls", "missing"],
        working_directory=".",
        state_changing=False,
        exit_code=2,
        result={"status": "failed", "execution": {"exit_code": 2, "stderr": "No such file"}},
    )
    history.append(
        "shell_result",
        iteration=2,
        command=["kubectl", "apply", "-k", "manifests/crds"],
        working_directory="argo-cd",
        state_changing=True,
        exit_code=1,
        result={
            "status": "failed",
            "execution": {
                "exit_code": 1,
                "stderr": "metadata.annotations: Too long: must have at most 262144 bytes",
            },
        },
    )
    history.append(
        "shell_result",
        iteration=3,
        command=["kubectl", "apply", "--server-side", "-f", "manifests/crds/applicationset-crd.yaml"],
        working_directory="argo-cd",
        state_changing=True,
        exit_code=0,
        result={"status": "succeeded", "execution": {"exit_code": 0}},
    )

    task = DeploymentTask.model_validate(
        {
            "task": {"objective": "Deploy Argo CD"},
            "sources": {"repositories": ["argo-cd"]},
            "environment": {"type": "kubernetes", "context": "kind-eval"},
        }
    )

    seen_payloads: list[dict] = []

    def _fake_complete(self, _model_cls, *, instructions, payload, **_kw):
        seen_payloads.append(payload)
        return (
            RunbookDraft(script='(cd "$WORKSPACE"/argo-cd && kubectl apply --server-side -k manifests/crds)'),
            {"input_tokens": 50, "output_tokens": 20, "total_tokens": 70, "requests": 1},
        )

    monkeypatch.setattr(LLMClient, "complete", _fake_complete)
    synthesize_runbook(tmp_path, history, task, model="gpt-5.6-terra")

    cmds = seen_payloads[0]["state_changing_commands"]
    assert len(cmds) == 2
    assert "kubectl apply -k manifests/crds" in cmds[0]["command"]
    assert cmds[0]["exit_code"] == 1
    assert "Too long" in cmds[0]["error_tail"]
    assert cmds[1]["exit_code"] == 0


def test_synthesize_and_repair_runbook_continue_agent_kv_session(
    tmp_path: Path, monkeypatch
) -> None:
    from pheragent.deployment.llm import LLMClient, format_system_prompt
    from pheragent.deployment.runbook import RunbookDraft, repair_runbook, synthesize_runbook
    from pheragent.deployment.task import Decision

    history = RunHistory(tmp_path)
    agent_instructions = "You are a senior DevOps engineer."
    task_context = {
        "objective": "Deploy demo",
        "target": {"type": "shell"},
        "sources": ["demo"],
        "workspace": "/tmp/run/workspace",
    }
    history.append(
        "model_request",
        iteration=1,
        model="gpt-5.6-terra",
        instructions=agent_instructions,
        payload={"task": task_context},
    )
    history.append(
        "decision",
        iteration=1,
        value={"action": "shell", "reason": "Install", "commands": [["./install.sh"]]},
    )
    history.append(
        "shell_result",
        iteration=1,
        command=["./install.sh"],
        working_directory="demo",
        state_changing=True,
        exit_code=0,
        result={"status": "succeeded", "execution": {"exit_code": 0, "stdout": "ok"}},
    )
    history.append(
        "model_request",
        iteration=2,
        model="gpt-5.6-terra",
        instructions=agent_instructions,
        payload={"task": task_context},
    )
    history.append(
        "decision",
        iteration=2,
        value={"action": "finish", "reason": "Done", "deployed": True, "verification_events": [3]},
    )
    history.append(
        "finish_result",
        iteration=2,
        result={"status": "finished", "name": "deployment", "deployed": True},
    )

    task = DeploymentTask.model_validate(
        {
            "task": {"objective": "Deploy demo", "check": ["test -f demo/ok"]},
            "sources": {"repositories": ["demo"]},
            "environment": {"type": "shell"},
        }
    )

    calls: list[dict] = []

    def _fake_complete(self, _model_cls, *, system_prompt=None, messages=None, **_kw):
        calls.append({"system_prompt": system_prompt, "messages": list(messages or [])})
        if len(calls) == 1:
            return (
                RunbookDraft(script='(cd "$WORKSPACE"/demo && ./install.sh)'),
                {"input_tokens": 200, "cached_tokens": 180, "output_tokens": 30, "total_tokens": 230, "requests": 1},
            )
        return (
            RunbookDraft(script='(cd "$WORKSPACE"/demo && ./install.sh --wait)'),
            {"input_tokens": 250, "cached_tokens": 225, "output_tokens": 35, "total_tokens": 285, "requests": 1},
        )

    monkeypatch.setattr(LLMClient, "complete", _fake_complete)
    expected_system = format_system_prompt(agent_instructions, Decision)
    expected_prefix = history.conversation_messages(
        {k: v for k, v in task_context.items() if k != "workspace"},
        max_cycles=task.budgets.max_cycles,
    )

    first = synthesize_runbook(tmp_path, history, task, model="gpt-5.6-terra")
    assert len(calls) == 1
    assert calls[0]["system_prompt"] == expected_system
    # Every prior turn before the final finish_result stays byte-for-byte identical for KV caching
    assert calls[0]["messages"][:-1] == expected_prefix[:-1]
    assert calls[0]["messages"][-1]["role"] == "user"
    assert [m["role"] for m in calls[0]["messages"]] == ["user", "assistant", "user", "assistant", "user"]

    repaired = repair_runbook(
        tmp_path, history, task, model="gpt-5.6-terra", current_script=first, error="exit 1: not ready"
    )
    assert len(calls) == 2
    assert calls[1]["system_prompt"] == expected_system
    assert calls[1]["messages"][: len(calls[0]["messages"])] == calls[0]["messages"]
    assert calls[1]["messages"][-2]["role"] == "assistant"
    assert "./install.sh" in calls[1]["messages"][-2]["content"]
    assert calls[1]["messages"][-1]["role"] == "user"
    assert "exit 1: not ready" in calls[1]["messages"][-1]["content"]
    assert "./install.sh --wait" in repaired


def test_synthesize_runbook_falls_back_when_session_continuation_fails(
    tmp_path: Path, monkeypatch
) -> None:
    from pheragent.deployment.llm import LLMClient, LLMError
    from pheragent.deployment.runbook import RunbookDraft, synthesize_runbook

    history = RunHistory(tmp_path)
    history.append(
        "model_request",
        iteration=1,
        model="gpt-5.6-terra",
        instructions="Deploy app.",
        payload={"task": {"objective": "Deploy app", "target": {"type": "shell"}}},
    )
    history.append(
        "shell_result",
        iteration=1,
        command=["./deploy.sh"],
        working_directory="app",
        state_changing=True,
        exit_code=0,
        result={"status": "succeeded", "execution": {"exit_code": 0}},
    )
    task = DeploymentTask.model_validate(
        {
            "task": {"objective": "Deploy app"},
            "sources": {"repositories": ["app"]},
            "environment": {"type": "shell"},
        }
    )

    modes: list[str] = []

    def _fake_complete(self, _model_cls, *, messages=None, payload=None, **_kw):
        if messages is not None:
            modes.append("session")
            raise LLMError("schema mismatch", status="invalid_response")
        modes.append("fallback")
        assert payload is not None
        assert len(payload["state_changing_commands"]) == 1
        return (
            RunbookDraft(script='(cd "$WORKSPACE"/app && ./deploy.sh)'),
            {"input_tokens": 60, "output_tokens": 20, "total_tokens": 80, "requests": 1},
        )

    monkeypatch.setattr(LLMClient, "complete", _fake_complete)
    script = synthesize_runbook(tmp_path, history, task, model="gpt-5.6-terra")
    assert modes == ["session", "fallback"]
    assert "./deploy.sh" in script


def test_typed_inputs_defaults_noninteractive_and_sandbox_passthrough(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    from pheragent.deployment import interaction
    from pheragent.deployment.sandbox import Sandbox
    from pheragent.deployment.task import Decision, InputRequest

    cert = tmp_path / "tls.crt"
    cert.write_text("CERT\n", encoding="utf-8")
    task = DeploymentTask.model_validate(
        {
            "task": {"objective": "Deploy with typed inputs"},
            "sources": {"repositories": ["app"]},
            "environment": {"type": "shell"},
        }
    )
    reqs = [
        InputRequest(name="DOMAIN", prompt="Domain (blank for internal)", kind="text", default=""),
        InputRequest(
            name="DB_MODE",
            prompt="Database mode",
            kind="choice",
            choices=["in-cluster", "external-rds"],
            default="in-cluster",
        ),
        InputRequest(name="PERSIST", prompt="Enable PVCs", kind="confirm", default="false"),
        InputRequest(name="TLS_CERT", prompt="TLS cert path", kind="file"),
        InputRequest(name="API_SECRET", prompt="API secret", kind="secret"),
    ]
    ask = Decision(action="ask", reason="Collect external config", required_inputs=reqs)

    # Autonomous mode auto-applies defaults without blocking even if stdin is a TTY.
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    state = {"inputs": interaction.input_state(task, tmp_path)}
    auto = interaction.prompt_for_inputs(task, state, ask, interactive=False)
    assert auto == ["DOMAIN", "DB_MODE", "PERSIST"]
    assert task.inputs["DOMAIN"].value == ""
    assert task.inputs["DB_MODE"].value == "in-cluster"
    assert task.inputs["PERSIST"].value == "false"

    # Interactive mode prompts for the remaining file + secret inputs.
    monkeypatch.setattr("builtins.input", lambda _p="": str(cert))
    monkeypatch.setattr(interaction, "getpass", lambda _p="": "top-secret-xyz")
    rest = interaction.prompt_for_inputs(task, state, ask, interactive=True)
    assert rest == ["TLS_CERT", "API_SECRET"]
    assert task.inputs["TLS_CERT"].from_file == cert.resolve()
    assert task.inputs["API_SECRET"].from_env == "API_SECRET"

    feedback = interaction.input_feedback_values(task, ["DOMAIN", "DB_MODE", "TLS_CERT", "API_SECRET"])
    assert feedback["DOMAIN"] == ""
    assert feedback["DB_MODE"] == "in-cluster"
    assert feedback["TLS_CERT"] == "$TLS_CERT_FILE"
    assert "top-secret-xyz" not in feedback["API_SECRET"]

    # Sandbox passes declared inputs + read-only file bind + persistent tmp_dir while hiding host secrets.
    input_env, ro_files = interaction.resolved_input_env(task, tmp_path)
    assert input_env["API_SECRET"] == "top-secret-xyz"
    assert input_env["TLS_CERT_FILE"] == str(cert.resolve())
    assert ro_files == (cert.resolve(),)

    ws = tmp_path / "run" / "workspace"
    ws.mkdir(parents=True)
    sb_home = tmp_path / "run" / ".sandbox" / "home"
    sb_home.mkdir(parents=True)
    sb_tmp = tmp_path / "run" / ".sandbox" / "tmp"
    sb_tmp.mkdir(parents=True)
    sb = Sandbox(workspace=ws, home_dir=sb_home, tmp_dir=sb_tmp, hide_paths=(), bwrap_bin="/usr/bin/bwrap")
    argv, scrubbed = sb.wrap(
        ["env"],
        {"PATH": "/usr/bin", "OPENAI_API_KEY": "sk-host-secret", **input_env},
        extra_env_keys=tuple(input_env),
        ro_files=ro_files,
    )
    assert "OPENAI_API_KEY" not in scrubbed
    assert scrubbed["API_SECRET"] == "top-secret-xyz"
    assert scrubbed["TLS_CERT_FILE"] == str(cert.resolve())
    assert "--bind" in argv and str(sb_tmp) in argv
    assert str(cert.resolve()) in argv
    monkeypatch.delenv("API_SECRET", raising=False)


def test_runbook_ensure_secret_is_idempotent_0600_and_respects_env_override(tmp_path: Path) -> None:
    import stat
    import subprocess

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    history = RunHistory(run_dir)
    history.append("sources_acquired", sources={"sources": []})
    task = DeploymentTask.model_validate(
        {
            "task": {"objective": "Test ensure_secret"},
            "sources": {"repositories": ["demo"]},
            "environment": {"type": "shell"},
        }
    )
    header_lines, _ = history.runbook_header(task)
    script = run_dir / "runbook.sh"
    script.write_text(
        "\n".join(header_lines) + "\nensure_secret DB_PASSWORD\nprintf '%s' \"$DB_PASSWORD\"\n",
        encoding="utf-8",
    )
    ws = tmp_path / "ws"
    env = {"PATH": "/usr/bin:/bin", "RUNBOOK_WORKSPACE": str(ws)}

    r1 = subprocess.run(["sh", str(script)], env=env, capture_output=True, text=True, check=True)
    r2 = subprocess.run(["sh", str(script)], env=env, capture_output=True, text=True, check=True)
    assert len(r1.stdout) >= 32
    assert r1.stdout == r2.stdout  # idempotent across re-runs

    secrets_file = ws / ".secrets.env"
    assert secrets_file.is_file()
    assert stat.S_IMODE(secrets_file.stat().st_mode) == 0o600

    # Explicit env override wins without overwriting .secrets.env
    r3 = subprocess.run(
        ["sh", str(script)],
        env={**env, "DB_PASSWORD": "operator-provided-pass"},
        capture_output=True,
        text=True,
        check=True,
    )
    assert r3.stdout == "operator-provided-pass"


def test_handover_bundle_writes_config_env_and_handover_md(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pheragent.deployment.llm import LLMClient
    from pheragent.deployment.runbook import (
        HandoverDraft,
        RunbookDraft,
        generate_handover,
        synthesize_runbook,
    )

    history = RunHistory(tmp_path)
    history.append(
        "model_request",
        iteration=1,
        model="gpt-5.6-terra",
        instructions="Deploy app.",
        payload={"task": {"objective": "Deploy app", "target": {"type": "shell"}}},
    )
    history.append(
        "decision",
        iteration=1,
        value={"action": "finish", "reason": "Done", "deployed": True, "verification_events": []},
    )
    history.append("finish_result", iteration=1, result={"status": "finished", "deployed": True})
    task = DeploymentTask.model_validate(
        {
            "task": {"objective": "Deploy app"},
            "sources": {"repositories": ["app"]},
            "environment": {"type": "shell"},
        }
    )

    def _fake_complete(self, model_cls, **_kw):
        if model_cls is RunbookDraft:
            return (
                RunbookDraft(
                    script="# 1. Secrets\nensure_secret DB_PASSWORD\n# WHY: start app\necho up",
                    config_env="DOMAIN=app.local\nINGRESS_ENABLED=false",
                ),
                {"input_tokens": 100, "cached_tokens": 90, "output_tokens": 30, "total_tokens": 130, "requests": 1},
            )
        assert model_cls is HandoverDraft
        return (
            HandoverDraft(markdown="# Handover\n- Service: app\n- Secrets: `$WORKSPACE/.secrets.env`"),
            {"input_tokens": 140, "cached_tokens": 125, "output_tokens": 40, "total_tokens": 180, "requests": 1},
        )

    monkeypatch.setattr(LLMClient, "complete", _fake_complete)
    synthesize_runbook(tmp_path, history, task, model="gpt-5.6-terra")
    assert (tmp_path / "config.env.example").read_text(encoding="utf-8") == "DOMAIN=app.local\nINGRESS_ENABLED=false\n"

    handover_path = generate_handover(
        tmp_path,
        history,
        task,
        model="gpt-5.6-terra",
        replay_passed=True,
        replay_duration_seconds=42.3,
    )
    assert handover_path == tmp_path / "HANDOVER.md"
    content = handover_path.read_text(encoding="utf-8")
    assert "# Handover" in content
    assert "**Replay Verification:** `PASS` in 42.3s" in content


def test_k8s_failing_pod_logs_captures_redacted_crashloop_logs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pheragent.evaluation import replay as replay_mod

    monkeypatch.setattr(
        replay_mod,
        "_quick_capture",
        lambda argv: "FATAL: Connection refused DB_PASSWORD=supersecretpassword123\n",
    )
    rows = [
        "egov egov-mdms-service-1 1/1 Running 0 5m",
        "egov egov-user-1 0/1 CrashLoopBackOff 5 5m",
    ]
    out = replay_mod._k8s_failing_pod_logs("digit-hcm", rows)
    assert "k8s_failing_pod_logs:" in out
    assert "[egov/egov-user-1 (CrashLoopBackOff)]" in out
    assert "Connection refused" in out
    assert "supersecretpassword123" not in out


def test_runbook_shared_draft_loop_handles_syntax_repair_and_config_env_in_both_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pheragent.deployment.llm import LLMClient
    from pheragent.deployment.runbook import RunbookDraft, synthesize_runbook

    task = DeploymentTask.model_validate(
        {
            "task": {"objective": "Deploy demo"},
            "sources": {"repositories": ["demo"]},
            "environment": {"type": "shell"},
        }
    )

    for mode in ("session", "fallback"):
        run_dir = tmp_path / mode
        run_dir.mkdir()
        history = RunHistory(run_dir)
        if mode == "session":
            history.append(
                "model_request",
                iteration=1,
                model="gpt-5.6-terra",
                instructions="Deploy demo.",
                payload={"task": {"objective": "Deploy demo", "target": {"type": "shell"}}},
            )
            history.append(
                "decision",
                iteration=1,
                value={"action": "finish", "reason": "ok", "deployed": True, "verification_events": []},
            )
            history.append("finish_result", iteration=1, result={"status": "finished", "deployed": True})

        calls = 0

        def _fake_complete(self, _model_cls, **_kw):
            nonlocal calls
            calls += 1
            if calls == 1:
                # Broken shell syntax + config_env must NOT be written on failed validation.
                return (
                    RunbookDraft(script="if true; then\n  echo oops\n", config_env="BAD=1"),
                    {"input_tokens": 50, "output_tokens": 10, "total_tokens": 60, "requests": 1},
                )
            return (
                RunbookDraft(script="echo ok", config_env="APP_PORT=8080"),
                {"input_tokens": 60, "output_tokens": 12, "total_tokens": 72, "requests": 1},
            )

        monkeypatch.setattr(LLMClient, "complete", _fake_complete)
        script = synthesize_runbook(run_dir, history, task, model="gpt-5.6-terra")
        assert calls == 2
        assert "echo ok" in script
        assert (run_dir / "config.env.example").read_text(encoding="utf-8") == "APP_PORT=8080\n"
        synth_events = [e for e in history.events() if e.get("event") == "runbook_synthesized"]
        assert [e["mode"] for e in synth_events] == [mode, mode]
        assert [e["syntax_ok"] for e in synth_events] == [False, True]





def test_replay_diagnostics_captures_workspace_log_tails_on_failure(tmp_path: Path) -> None:
    from pheragent.evaluation.replay import replay_runbook

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    runbook = run_dir / "runbook.sh"
    runbook.write_text(
        "#!/bin/sh\n"
        "set -eu\n"
        'WORKSPACE=${RUNBOOK_WORKSPACE:-"$PWD"}\n'
        'mkdir -p "$WORKSPACE/app"\n'
        'echo "FATAL: sqlite native addon mismatch API_TOKEN=secret1234567890" > "$WORKSPACE/app/daemon.log"\n'
        "exit 1\n",
        encoding="utf-8",
    )
    runbook.chmod(0o755)
    task = DeploymentTask.model_validate(
        {
            "task": {"objective": "Run daemon"},
            "sources": {"repositories": ["app"]},
            "environment": {"type": "shell"},
        }
    )

    outcome = replay_runbook(run_dir, task)
    assert outcome.passed is False
    assert outcome.error is not None
    assert "workspace_logs:" in outcome.error
    assert "[app/daemon.log]" in outcome.error
    assert "sqlite native addon mismatch" in outcome.error
    assert "secret1234567890" not in outcome.error


def test_runbook_header_loads_unset_defaults_from_config_env_example(tmp_path: Path) -> None:
    import subprocess

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    history = RunHistory(run_dir)
    history.append("sources_acquired", sources={"sources": []})
    task = DeploymentTask.model_validate(
        {
            "task": {"objective": "Deploy demo"},
            "sources": {"repositories": ["demo"]},
            "environment": {"type": "shell"},
        }
    )
    (run_dir / "config.env.example").write_text(
        "# defaults\n"
        "VOTE_PORT=5000\n"
        "RESULT_PORT=5001\n"
        "XROAD_IMAGE_TAG=\n"
        'export GITEA_URL="http://localhost:3000/"\n',
        encoding="utf-8",
    )
    header_lines, gaps = history.runbook_header(task)
    assert gaps == []
    script = run_dir / "runbook.sh"
    script.write_text(
        "\n".join(header_lines)
        + '\nprintf "%s|%s|%s|%s\\n" "$VOTE_PORT" "$RESULT_PORT" "$XROAD_IMAGE_TAG" "$GITEA_URL"\n',
        encoding="utf-8",
    )

    # 1. Default replay (no config.env): fills all unset defaults without tripping set -u.
    res1 = subprocess.run(
        ["sh", str(script)],
        capture_output=True,
        text=True,
        check=False,
        env={"PATH": "/usr/bin:/bin"},
    )
    assert res1.returncode == 0, res1.stderr
    assert res1.stdout.strip() == "5000|5001||http://localhost:3000/"

    # 2. staging.env override wins while unspecified vars keep config.env.example defaults.
    staging = tmp_path / "staging.env"
    staging.write_text("VOTE_PORT=15000\nXROAD_IMAGE_TAG=v2\n", encoding="utf-8")
    res2 = subprocess.run(
        ["sh", str(script), str(staging)],
        capture_output=True,
        text=True,
        check=False,
        env={"PATH": "/usr/bin:/bin"},
    )
    assert res2.returncode == 0, res2.stderr
    assert res2.stdout.strip() == "15000|5001|v2|http://localhost:3000/"

    # 3. Caller environment variable is NOT clobbered by config.env.example.
    res3 = subprocess.run(
        ["sh", str(script)],
        capture_output=True,
        text=True,
        check=False,
        env={"PATH": "/usr/bin:/bin", "RESULT_PORT": "15001", "XROAD_IMAGE_TAG": ""},
    )
    assert res3.returncode == 0, res3.stderr
    assert res3.stdout.strip() == "5000|15001||http://localhost:3000/"







