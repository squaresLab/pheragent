"""Progressive deployment command."""

from __future__ import annotations

import argparse
import sys
from datetime import UTC, datetime
from pathlib import Path

from .agent import run_deployment_agent
from .sandbox import sandbox_supported
from .telemetry import flush, set_output, span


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
        help="Isolate shell commands with bwrap (default: enabled on Linux when bwrap is present, disabled on macOS).",
    )
    deploy.add_argument(
        "--non-interactive",
        action="store_true",
        help="Run autonomously using declared input defaults without prompting on stdin.",
    )


def _resolve_sandbox_flag(requested: bool | None) -> bool:
    if requested is True:
        if not sandbox_supported():
            raise RuntimeError(
                "--sandbox requires Linux with bubblewrap (bwrap); omit --sandbox or pass --no-sandbox on macOS"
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
        use_sandbox = _resolve_sandbox_flag(sandbox_requested) if sandbox_requested is not None else False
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
    artifacts = [
        name
        for name in ("HANDOVER.md", "runbook.sh", "config.env.example", "workspace.diff")
        if (resolved_out / name).is_file()
    ]
    if artifacts:
        print("Artifacts:")
        for name in artifacts:
            print(f"  - {resolved_out / name}")
        if "runbook.sh" in artifacts:
            print(f"Redeploy (0 LLM tokens): sh {resolved_out / 'runbook.sh'} [config.env]")
    flush()
    return 0 if report["status"] in {"SUCCESS", "PARTIAL_SUCCESS"} else 1
