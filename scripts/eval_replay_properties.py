#!/usr/bin/env python3
"""Evaluate Phase 2.2 replay properties: replay^3 determinism, idempotency, and portability.

Zero LLM calls. Reuses pheragent.evaluation.replay primitives directly so teardown,
workspace isolation, source seeding, and verification stay consistent with the harness.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from pheragent.deployment.interaction import task_environment
from pheragent.deployment.serialization import load_yaml
from pheragent.evaluation.replay import (
    _run_shell,
    _seed_local_sources,
    force_rmtree,
    load_run_task,
    replay_runbook,
    verify_checks,
)


class PortabilitySpec(BaseModel):
    label: str
    env: dict[str, str] = Field(default_factory=dict)
    setup: str | None = None
    teardown: str | None = None
    check: list[str] = Field(default_factory=list)
    strip_footer: bool = False


class PropertyTaskSpec(BaseModel):
    name: str
    run_dir: Path
    task_dir: Path
    portability: PortabilitySpec | None = None


class PropertySuite(BaseModel):
    name: str = "phase2-replay-properties"
    repeats: int = 3
    timeout: int = 600
    tasks: list[PropertyTaskSpec]


PropertyTaskSpec.model_rebuild()
PropertySuite.model_rebuild()


def _read_script(path: Path) -> str | None:
    return path.read_text(encoding="utf-8") if path.is_file() else None


def _file_sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run_hook(script: str | None, *, cwd: Path, timeout: int) -> tuple[bool, str | None]:
    if not script:
        return True, None
    code, err = _run_shell(script, cwd=cwd, env=os.environ, timeout=timeout)
    return (code == 0), (None if code == 0 else (err or f"exit {code}"))


def eval_replay_k(
    spec: PropertyTaskSpec, *, repeats: int, timeout: int
) -> dict[str, Any]:
    """2.2a: Replay the exact same runbook.sh `repeats` times from clean resets."""
    run_dir = spec.run_dir.resolve()
    task = load_run_task(run_dir)
    setup = _read_script(spec.task_dir / "setup.sh")
    teardown = _read_script(spec.task_dir / "teardown.sh")
    attempts: list[dict[str, Any]] = []
    for idx in range(1, repeats + 1):
        print(f"    attempt {idx}/{repeats} ...", end=" ", file=sys.stderr, flush=True)
        outcome = replay_runbook(
            run_dir,
            task,
            setup=setup,
            teardown=teardown,
            timeout=timeout,
            source_base=spec.task_dir.resolve(),
        )
        verdict = "PASS" if outcome.passed else f"FAIL (exit={outcome.exit_code})"
        print(f"{verdict} ({outcome.duration_seconds:.1f}s)", file=sys.stderr, flush=True)
        attempts.append(
            {
                "attempt": idx,
                "passed": outcome.passed,
                "exit_code": outcome.exit_code,
                "duration_seconds": outcome.duration_seconds,
                "error": outcome.error,
            }
        )
    # Leave host clean after last attempt.
    _run_hook(teardown, cwd=run_dir, timeout=timeout)
    passes = sum(1 for a in attempts if a["passed"])
    return {
        "passes": passes,
        "repeats": repeats,
        "all_passed": passes == repeats,
        "durations": [a["duration_seconds"] for a in attempts],
        "attempts": attempts,
    }


def eval_idempotency(spec: PropertyTaskSpec, *, timeout: int) -> dict[str, Any]:
    """2.2b: Run runbook.sh twice in the same workspace without teardown and check secrets."""
    run_dir = spec.run_dir.resolve()
    runbook = run_dir / "runbook.sh"
    task = load_run_task(run_dir)
    setup = _read_script(spec.task_dir / "setup.sh")
    teardown = _read_script(spec.task_dir / "teardown.sh")

    ok, err = _run_hook(teardown, cwd=run_dir, timeout=timeout)
    if not ok:
        return {"passed": False, "error": f"pre-teardown failed: {err}"}
    ok, err = _run_hook(setup, cwd=run_dir, timeout=timeout)
    if not ok:
        return {"passed": False, "error": f"setup failed: {err}"}

    workspace = Path(tempfile.mkdtemp(prefix="pheragent-idem-"))
    try:
        _seed_local_sources(run_dir, workspace, source_base=spec.task_dir.resolve())
        extra = {"RUNBOOK_WORKSPACE": str(workspace), "RUNBOOK_AUTO_APPROVE": "1"}
        env = (
            task_environment(task, base=spec.task_dir.resolve(), extra_env=extra)[0]
            if task
            else {**os.environ, **extra}
        )
        cmd = f"sh {shlex.quote(str(runbook))}"
        runs: list[dict[str, Any]] = []
        secrets_hashes: list[str | None] = []
        for idx in (1, 2):
            started = time.monotonic()
            code, run_err = _run_shell(cmd, cwd=workspace, env=env, timeout=timeout)
            chk = (
                verify_checks(task, workspace, timeout=timeout, task_base=spec.task_dir.resolve())
                if (code == 0 and task is not None)
                else None
            )
            passed = code == 0 and (chk is None or chk.passed is not False)
            runs.append(
                {
                    "run": idx,
                    "passed": passed,
                    "exit_code": code,
                    "duration_seconds": round(time.monotonic() - started, 2),
                    "error": run_err or (chk.error if chk and not chk.passed else None),
                }
            )
            secrets_hashes.append(_file_sha256(workspace / ".secrets.env"))
            if not passed:
                break
        secrets_created = secrets_hashes[0] is not None
        secrets_preserved = (
            (len(secrets_hashes) == 2 and secrets_hashes[0] == secrets_hashes[1])
            if secrets_created
            else None
        )
        both_passed = len(runs) == 2 and all(r["passed"] for r in runs)
        return {
            "passed": both_passed and (secrets_preserved is not False),
            "run1_passed": runs[0]["passed"] if runs else False,
            "run2_passed": runs[1]["passed"] if len(runs) > 1 else False,
            "secrets_created": secrets_created,
            "secrets_preserved": secrets_preserved,
            "durations": [r["duration_seconds"] for r in runs],
            "runs": runs,
        }
    finally:
        _run_hook(teardown, cwd=run_dir, timeout=timeout)
        force_rmtree(workspace)


def _without_footer(runbook_text: str) -> str:
    marker = "\n# Final acceptance check"
    idx = runbook_text.find(marker)
    return (runbook_text[:idx].rstrip() + "\n") if idx != -1 else runbook_text


def eval_portability(spec: PropertyTaskSpec, *, timeout: int) -> dict[str, Any] | None:
    """2.2c: Replay runbook.sh with a modified staging.env onto a different target/port/context."""
    port = spec.portability
    if port is None:
        return None
    run_dir = spec.run_dir.resolve()
    runbook = run_dir / "runbook.sh"
    task = load_run_task(run_dir)
    default_teardown = _read_script(spec.task_dir / "teardown.sh")
    default_setup = _read_script(spec.task_dir / "setup.sh")
    active_teardown = port.teardown if port.teardown is not None else default_teardown
    active_setup = port.setup if port.setup is not None else default_setup

    _run_hook(active_teardown, cwd=run_dir, timeout=timeout)
    ok, err = _run_hook(active_setup, cwd=run_dir, timeout=timeout)
    if not ok:
        return {"label": port.label, "passed": False, "error": f"portability setup failed: {err}"}

    workspace = Path(tempfile.mkdtemp(prefix="pheragent-port-"))
    cfg_path = workspace / "staging.env"
    cfg_lines = [f"{k}={shlex.quote(v)}" for k, v in port.env.items()]
    cfg_path.write_text("\n".join(cfg_lines) + "\n", encoding="utf-8")

    active_runbook = runbook
    if port.strip_footer:
        active_runbook = workspace / "runbook-body.sh"
        body_only = _without_footer(runbook.read_text(encoding="utf-8"))
        active_runbook.write_text(body_only, encoding="utf-8")
        active_runbook.chmod(0o755)

    started = time.monotonic()
    try:
        _seed_local_sources(run_dir, workspace, source_base=spec.task_dir.resolve())
        extra = {"RUNBOOK_WORKSPACE": str(workspace), "RUNBOOK_AUTO_APPROVE": "1"}
        env = (
            task_environment(
                task, base=spec.task_dir.resolve(), config_env=cfg_path, extra_env=extra
            )[0]
            if task
            else {**os.environ, **port.env, **extra}
        )
        cmd = f"sh {shlex.quote(str(active_runbook))} {shlex.quote(str(cfg_path))}"
        code, run_err = _run_shell(cmd, cwd=workspace, env=env, timeout=timeout)
        check_err: str | None = None
        checks_passed = True
        if code == 0 and port.check:
            for check_cmd in port.check:
                c_code, c_err = _run_shell(check_cmd, cwd=workspace, env=env, timeout=120)
                if c_code != 0:
                    checks_passed = False
                    detail = c_err or f"exit {c_code}"
                    check_err = f"portability check failed ({check_cmd}): {detail}"
                    break
        passed = code == 0 and checks_passed
        return {
            "label": port.label,
            "zero_edit": not port.strip_footer,
            "env": port.env,
            "passed": passed,
            "exit_code": code,
            "duration_seconds": round(time.monotonic() - started, 2),
            "error": None if passed else (run_err or check_err),
        }
    finally:
        _run_hook(active_teardown, cwd=run_dir, timeout=timeout)
        force_rmtree(workspace)


def _render_table(results: list[dict[str, Any]]) -> str:
    lines = [
        "| Task | `replay^3` | Idempotent (2×) | `.secrets.env` | Portability (`config.env`) |",
        "| :--- | :---: | :---: | :---: | :--- |",
    ]
    for row in results:
        r3 = row.get("replay_k")
        if r3:
            durs = "/".join(f"{d:.0f}s" for d in r3["durations"])
            r3_s = f"{r3['passes']}/{r3['repeats']} ({durs})"
        else:
            r3_s = "-"
        id_r = row.get("idempotency")
        id_s = ("PASS" if id_r["passed"] else "FAIL") if id_r else "-"
        sec_s = (
            "n/a"
            if (not id_r or id_r.get("secrets_preserved") is None)
            else ("YES" if id_r["secrets_preserved"] else "NO")
        )
        p_r = row.get("portability")
        if p_r is None:
            p_s = "-"
        else:
            mode = "zero-edit" if p_r.get("zero_edit") else "body+port-check"
            verdict = "PASS" if p_r["passed"] else "FAIL"
            dur = p_r.get("duration_seconds", 0)
            p_s = f"{verdict} ({p_r['label']}, {mode}, {dur:.0f}s)"
        lines.append(f"| `{row['name']}` | {r3_s} | {id_s} | {sec_s} | {p_s} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Phase 2.2 replay property evaluations.")
    parser.add_argument(
        "suite",
        type=Path,
        help="YAML suite manifest (e.g. research/properties/phase2-replay-properties.yaml).",
    )
    parser.add_argument(
        "--only",
        default="replay3,idempotency,portability",
        help="Comma-separated checks to run.",
    )
    parser.add_argument(
        "--tasks",
        default=None,
        help="Optional comma-separated subset of task names.",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=None,
        help="Override repeat count for replay^k.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output JSON report path.",
    )
    args = parser.parse_args(argv)

    suite = PropertySuite.model_validate(load_yaml(args.suite))
    enabled = {part.strip() for part in args.only.split(",") if part.strip()}
    selected = {t.strip() for t in args.tasks.split(",") if t.strip()} if args.tasks else None
    repeats = args.repeats or suite.repeats

    results: list[dict[str, Any]] = []
    for spec in suite.tasks:
        if selected and spec.name not in selected:
            continue
        print(f"\n==> {spec.name}", file=sys.stderr, flush=True)
        entry: dict[str, Any] = {"name": spec.name, "run_dir": str(spec.run_dir)}
        if "replay3" in enabled:
            print(f"  [2.2a] replay^{repeats} ...", file=sys.stderr, flush=True)
            entry["replay_k"] = eval_replay_k(spec, repeats=repeats, timeout=suite.timeout)
            print(
                f"         -> {entry['replay_k']['passes']}/{repeats} "
                f"({entry['replay_k']['durations']})",
                file=sys.stderr,
                flush=True,
            )
        if "idempotency" in enabled:
            print("  [2.2b] idempotency (2x without teardown) ...", file=sys.stderr, flush=True)
            entry["idempotency"] = eval_idempotency(spec, timeout=suite.timeout)
            print(
                f"         -> passed={entry['idempotency']['passed']} "
                f"secrets_preserved={entry['idempotency'].get('secrets_preserved')}",
                file=sys.stderr,
                flush=True,
            )
        if "portability" in enabled and spec.portability is not None:
            print(
                f"  [2.2c] portability ({spec.portability.label}) ...",
                file=sys.stderr,
                flush=True,
            )
            entry["portability"] = eval_portability(spec, timeout=suite.timeout)
            print(
                f"         -> passed={entry['portability']['passed']} "
                f"err={entry['portability'].get('error') or 'none'}",
                file=sys.stderr,
                flush=True,
            )
        results.append(entry)

    out_path = args.output or (
        Path(".pheragent/trajectories/test")
        / f"phase2-replay-properties-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps({"suite": suite.name, "results": results}, indent=2)
    out_path.write_text(payload, encoding="utf-8")
    print("\n" + _render_table(results))
    print(f"\nSaved JSON report: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
