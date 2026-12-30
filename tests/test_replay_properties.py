"""Unit tests for Phase 2.2 replay^3, idempotency, and config.env portability runner."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

from pheragent.deployment.task import DeploymentTask


def _load_script_module():
    path = Path(__file__).resolve().parents[1] / "scripts/eval_replay_properties.py"
    spec = importlib.util.spec_from_file_location("eval_replay_properties", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["eval_replay_properties"] = module
    spec.loader.exec_module(module)
    return module


def test_phase2_replay_idempotency_and_portability_end_to_end(tmp_path: Path) -> None:
    mod = _load_script_module()

    task_dir = tmp_path / "task"
    task_dir.mkdir()
    state_file = tmp_path / "deployed.state"
    (task_dir / "teardown.sh").write_text(f"#!/bin/sh\nrm -f {state_file}\n", encoding="utf-8")
    (task_dir / "setup.sh").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    task = DeploymentTask.model_validate(
        {
            "task": {"objective": "Demo", "check": [f"grep -qx '8080' {state_file}"]},
            "sources": {"repositories": [str(task_dir)]},
            "environment": {"type": "shell"},
        }
    )
    (run_dir / "task.json").write_text(task.model_dump_json(), encoding="utf-8")
    runbook = run_dir / "runbook.sh"
    runbook.write_text(
        "\n".join(
            [
                "#!/bin/sh",
                "set -eu",
                'WORKSPACE=${RUNBOOK_WORKSPACE:-"$(pwd)"}',
                'CONFIG_FILE="${1:-}"',
                'if [ -n "$CONFIG_FILE" ] && [ -r "$CONFIG_FILE" ]; then . "$CONFIG_FILE"; fi',
                'SECRETS_FILE="$WORKSPACE/.secrets.env"',
                'if [ ! -f "$SECRETS_FILE" ]; then '
                'printf "DB_PASS=fixed123\\n" > "$SECRETS_FILE"; fi',
                ': "${APP_PORT:=8080}"',
                f'printf "%s\\n" "$APP_PORT" > {state_file}',
                "",
                "# Final acceptance check",
                f'grep -qx "8080" {state_file}',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    runbook.chmod(0o755)

    suite_yaml = tmp_path / "suite.yaml"
    suite_yaml.write_text(
        "\n".join(
            [
                "name: test-phase2",
                "repeats: 3",
                "timeout: 30",
                "tasks:",
                "  - name: demo",
                f"    run_dir: {run_dir}",
                f"    task_dir: {task_dir}",
                "    portability:",
                "      label: 'port 8080 -> 9090'",
                "      env:",
                "        APP_PORT: '9090'",
                "      strip_footer: true",
                "      check:",
                f"        - \"grep -qx '9090' {state_file}\"",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    out_json = tmp_path / "report.json"

    rc = mod.main([str(suite_yaml), "--output", str(out_json)])
    assert rc == 0
    data = json.loads(out_json.read_text(encoding="utf-8"))
    row = data["results"][0]
    assert row["replay_k"]["passes"] == 3
    assert row["replay_k"]["all_passed"] is True
    assert row["idempotency"]["passed"] is True
    assert row["idempotency"]["secrets_created"] is True
    assert row["idempotency"]["secrets_preserved"] is True
    assert row["portability"]["passed"] is True
    assert row["portability"]["zero_edit"] is False
    assert not state_file.exists()
