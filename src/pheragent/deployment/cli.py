"""Progressive deployment command."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from .agent import run_deployment_agent
from .console import format_duration
from .sandbox import sandbox_supported
from .telemetry import flush, set_output, span

_ARTIFACT_NAMES = ("HANDOVER.md", "runbook.sh", "config.env.example", "workspace.diff")


def add_deployment_parser(subparsers) -> None:
    deploy = subparsers.add_parser(
        "deploy", help="Deploy progressively from source and live state."
    )
    deploy.add_argument("task", type=Path)
    deploy.add_argument("--output", type=Path)
    deploy.add_argument("--model", default="gpt-5.6-terra")
    deploy.add_argument("--execute", action="store_true", help="Run model-selected commands.")
    deploy.add_argument("--resume", action="store_true", help="Continue an existing output run.")
    deploy.add_argument(
        "--sandbox",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Isolate shell commands with bwrap "
            "(default: enabled on Linux with bwrap, disabled on macOS)."
        ),
    )
    deploy.add_argument(
        "--non-interactive",
        action="store_true",
        help="Run autonomously using declared input defaults without prompting on stdin.",
    )
    deploy.add_argument(
        "--step",
        action="store_true",
        help="Confirm each state-changing shell turn before execution (run, skip, message, pause).",
    )


def add_replay_parser(subparsers) -> None:
    replay = subparsers.add_parser(
        "replay",
        help="Replay a compiled runbook.sh deterministically at zero LLM tokens.",
    )
    replay.add_argument(
        "target",
        type=Path,
        help="Path to a deployment run directory (with runbook.sh) or directly to runbook.sh.",
    )
    replay.add_argument(
        "config_env",
        nargs="?",
        type=Path,
        default=None,
        help="Optional config.env file passed to runbook.sh.",
    )
    replay.add_argument(
        "--workspace",
        type=Path,
        default=None,
        help="Override RUNBOOK_WORKSPACE for this replay.",
    )


def add_runs_parser(subparsers) -> None:
    runs = subparsers.add_parser(
        "runs",
        help="List past deployment runs and their handover artifacts.",
    )
    runs.add_argument(
        "runs_dir",
        nargs="?",
        type=Path,
        default=Path(".pheragent/agent-runs"),
        help="Directory containing agent run subdirectories (default: .pheragent/agent-runs).",
    )
    runs.add_argument(
        "--limit",
        type=int,
        default=20,
        help="Maximum number of recent runs to display (default: 20).",
    )


def _resolve_sandbox_flag(requested: bool | None) -> bool:
    if requested is True:
        if not sandbox_supported():
            raise RuntimeError(
                "--sandbox requires Linux with bubblewrap (bwrap); "
                "omit --sandbox or pass --no-sandbox on macOS"
            )
        return True
    if requested is False:
        return False
    return sandbox_supported()


def run_deployment_command(args: argparse.Namespace) -> int:
    output = args.output or (
        Path(".pheragent/agent-runs") / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    )
    sandbox_requested = getattr(args, "sandbox", None)
    interactive = not bool(getattr(args, "non_interactive", False))
    try:
        use_sandbox = (
            _resolve_sandbox_flag(sandbox_requested) if sandbox_requested is not None else False
        )
        if sandbox_requested is None and hasattr(args, "sandbox"):
            use_sandbox = sandbox_supported()
        with span(
            "pheragent.deploy",
            input={"task": str(args.task), "output": str(output)},
            task=str(args.task),
        ) as active_span:
            deploy_kwargs: dict = {
                "model": args.model,
                "execute": args.execute,
                "resume": args.resume,
            }
            if hasattr(args, "sandbox"):
                deploy_kwargs["sandbox"] = use_sandbox
            if hasattr(args, "non_interactive"):
                deploy_kwargs["interactive"] = interactive
            if getattr(args, "step", False):
                deploy_kwargs["step"] = True
            report = run_deployment_agent(args.task, output, **deploy_kwargs)
            set_output(
                active_span,
                {"status": report["status"], "reason": report["reason"]},
                report["usage"],
            )
    except (OSError, RuntimeError, ValueError) as exc:
        flush()
        print(f"deployment error: {exc}", file=sys.stderr)
        return 2
    resolved_out = output.resolve()
    print(f"run: {resolved_out}")
    print(f"result: {report['status']} — {report['reason']}")
    usage = report["usage"]
    print(
        "LLM: "
        f"{usage.get('requests', 0)} requests; "
        f"{usage.get('total_tokens', 0)} tokens "
        f"(input {usage.get('input_tokens', 0)}, output {usage.get('output_tokens', 0)})"
    )
    deployed = [item["name"] for item in report["components"] if item["deployed"]]
    not_deployed = [item["name"] for item in report["components"] if not item["deployed"]]
    print(f"Deployed components: {', '.join(deployed) or 'none'}")
    print(f"Not deployed: {', '.join(not_deployed) or 'none'}")
    artifacts = [name for name in _ARTIFACT_NAMES if (resolved_out / name).is_file()]
    if artifacts:
        print("Artifacts:")
        for name in artifacts:
            print(f"  - {resolved_out / name}")
        if "runbook.sh" in artifacts:
            runbook_quoted = shlex.quote(str(resolved_out / "runbook.sh"))
            print(f"Redeploy (0 LLM tokens): pheragent replay {shlex.quote(str(resolved_out))}")
            print(f"  or standalone shell:   sh {runbook_quoted} [config.env]")
    if report["status"] == "PAUSED":
        resume_parts = [
            "pheragent",
            "deploy",
            str(args.task),
            "--output",
            str(resolved_out),
        ]
        if args.execute:
            resume_parts.append("--execute")
        if getattr(args, "step", False):
            resume_parts.append("--step")
        resume_parts.append("--resume")
        print(f"Resume: {shlex.join(resume_parts)}")
    flush()
    if report["status"] == "PAUSED":
        return 130
    return 0 if report["status"] in {"SUCCESS", "PARTIAL_SUCCESS"} else 1


def run_replay_command(args: argparse.Namespace) -> int:
    target = args.target.expanduser()
    runbook = (target / "runbook.sh") if target.is_dir() else target
    if not runbook.is_file():
        print(f"replay error: runbook not found at {runbook}", file=sys.stderr)
        return 2
    cmd = ["sh", str(runbook.resolve())]
    config_note = ""
    if args.config_env is not None:
        config_path = args.config_env.expanduser()
        if not config_path.is_file():
            print(f"replay error: config file not found at {config_path}", file=sys.stderr)
            return 2
        cmd.append(str(config_path.resolve()))
        config_note = f" with {config_path.resolve()}"
    env = os.environ.copy()
    if args.workspace is not None:
        env["RUNBOOK_WORKSPACE"] = str(args.workspace.expanduser().resolve())
    print(f"Replaying {runbook.resolve()}{config_note} (0 LLM tokens)")
    started = time.monotonic()
    try:
        result = subprocess.run(cmd, env=env, check=False)
    except KeyboardInterrupt:
        print("\nReplay interrupted by operator.", file=sys.stderr)
        return 130
    elapsed = format_duration(time.monotonic() - started)
    if result.returncode == 0:
        print(f"Replay PASS ({elapsed} · 0 LLM tokens)")
    else:
        print(f"Replay FAILED (exit {result.returncode} · {elapsed})", file=sys.stderr)
    return result.returncode


def _is_run_dir(path: Path) -> bool:
    return path.is_dir() and (
        (path / "final-report.json").is_file() or (path / "events.jsonl").is_file()
    )


def _run_summary(run_dir: Path) -> dict:
    report_path = run_dir / "final-report.json"
    events_path = run_dir / "events.jsonl"
    status = "INCOMPLETE"
    cycles = "-"
    duration = "-"
    if report_path.is_file():
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            report = {}
        status = str(report.get("status") or "UNKNOWN")
        if report.get("cycles") is not None:
            cycles = str(report["cycles"])
        if isinstance(report.get("duration_seconds"), (int, float)):
            duration = format_duration(float(report["duration_seconds"]))
    mtime_source = report_path if report_path.is_file() else events_path
    try:
        mtime = mtime_source.stat().st_mtime
    except OSError:
        mtime = 0.0
    artifacts = [name for name in _ARTIFACT_NAMES if (run_dir / name).is_file()]
    return {
        "name": run_dir.name,
        "path": run_dir.resolve(),
        "status": status,
        "cycles": cycles,
        "duration": duration,
        "artifacts": artifacts,
        "mtime": mtime,
    }


def run_runs_command(args: argparse.Namespace) -> int:
    root = args.runs_dir.expanduser()
    if not root.exists():
        print(f"No runs found in {root}")
        return 0
    if _is_run_dir(root):
        entry = _run_summary(root)
        print(f"Run:      {entry['path']}")
        print(f"Status:   {entry['status']} (cycles={entry['cycles']}, time={entry['duration']})")
        if entry["artifacts"]:
            print("Artifacts:")
            for name in entry["artifacts"]:
                print(f"  - {entry['path'] / name}")
        else:
            print("Artifacts: none")
        return 0
    run_dirs = [child for child in root.iterdir() if _is_run_dir(child)]
    if not run_dirs:
        print(f"No runs found in {root.resolve()}")
        return 0
    entries = sorted(
        (_run_summary(d) for d in run_dirs),
        key=lambda item: item["mtime"],
        reverse=True,
    )
    limit = max(1, int(args.limit))
    shown = entries[:limit]
    rows = [
        (
            item["name"],
            item["status"],
            item["cycles"],
            item["duration"],
            ", ".join(item["artifacts"]) or "-",
        )
        for item in shown
    ]
    headers = ("RUN", "STATUS", "CYCLES", "TIME", "ARTIFACTS")
    widths = [
        max(len(headers[col]), *(len(row[col]) for row in rows))
        for col in range(len(headers))
    ]
    print(f"Runs in {root.resolve()} ({len(shown)} of {len(entries)}):")
    print("  ".join(headers[col].ljust(widths[col]) for col in range(len(headers))))
    print("  ".join("-" * widths[col] for col in range(len(headers))))
    for row in rows:
        print("  ".join(row[col].ljust(widths[col]) for col in range(len(headers))))
    print(f"\nInspect one run: pheragent runs {shlex.quote(str(shown[0]['path']))}")
    if "runbook.sh" in shown[0]["artifacts"]:
        print(f"Replay latest:   pheragent replay {shlex.quote(str(shown[0]['path']))}")
    return 0
