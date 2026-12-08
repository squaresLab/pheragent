"""Read-only trajectory analyzer for action/intent distributions and recurring failures."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from ..deployment.history import RunHistory

_VERIFY_BINS = frozenset({"curl", "wget", "nc", "ss", "pg_isready", "redis-cli"})
_DEPLOY_BINS = frozenset({"helm", "systemctl", "ansible-playbook"})
_DOCKER_DEPLOY = frozenset({"run", "build", "pull", "compose", "stack", "start", "restart", "tag"})
_KUBECTL_DEPLOY = frozenset({"apply", "create", "patch", "delete", "scale", "set", "label"})
_KUBECTL_VERIFY = frozenset({"wait", "rollout"})

_ERROR_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("timeout", re.compile(r"timed out|context deadline exceeded", re.I)),
    ("connection_refused", re.compile(r"connection refused|couldn't connect|reset by peer", re.I)),
    (
        "registry_or_pull",
        re.compile(r"pull access denied|manifest unknown|imagepullbackoff|denied", re.I),
    ),
    ("missing_file_or_cmd", re.compile(r"no such file|not found|command not found", re.I)),
    (
        "unknown_flag_or_usage",
        re.compile(r"unknown flag|unrecognized option|usage:|requires at least", re.I),
    ),
    (
        "k8s_webhook_or_pod",
        re.compile(r"failed calling webhook|crashloopbackoff|podinitializing|not ready", re.I),
    ),
    (
        "permission_or_policy",
        re.compile(r"permission denied|operation not permitted|policy|forbidden", re.I),
    ),
    ("syntax_or_parse", re.compile(r"syntax error|invalid|parse error|badgzipfile", re.I)),
)

_REPLAY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "git_clone_or_fetch",
        re.compile(r"rpc failed|fetch-pack|early eof|could not read from remote", re.I),
    ),
    ("sh_syntax", re.compile(r"syntax error", re.I)),
    ("redaction_mangle", re.compile(r"\[redacted\]|requires at least 1 argument", re.I)),
    ("timeout_or_wait", re.compile(r"timed out|deadline exceeded", re.I)),
    ("k8s_webhook", re.compile(r"failed calling webhook", re.I)),
    ("service_unhealthy", re.compile(r"unhealthy|failed to start|port is already allocated", re.I)),
)


def _iter_run_dirs(paths: Sequence[Path]) -> list[Path]:
    run_dirs: list[Path] = []
    seen: set[Path] = set()
    for raw in paths:
        root = raw.resolve()
        if "test" in root.parts:
            raise ValueError(f"refusing to analyze holdout test trajectories: {root}")
        candidates = (
            [root]
            if (root / "eval-metrics.json").is_file() and (root / "events.jsonl").is_file()
            else sorted(
                p.parent
                for p in root.rglob("eval-metrics.json")
                if (p.parent / "events.jsonl").is_file()
            )
        )
        for run_dir in candidates:
            if "test" in run_dir.parts:
                raise ValueError(f"refusing to analyze holdout test trajectories: {run_dir}")
            if run_dir not in seen:
                seen.add(run_dir)
                run_dirs.append(run_dir)
    return run_dirs


def _classify_intent(argv: Sequence[str], state_changing: bool) -> str:
    if not argv:
        return "inspect"
    binary = Path(argv[0]).name
    args = [arg for arg in argv[1:] if not arg.startswith("-")]
    sub = args[0] if args else ""
    if binary in _VERIFY_BINS or (binary == "kubectl" and sub in _KUBECTL_VERIFY):
        return "verify"
    if not state_changing:
        return "inspect"
    if (
        binary in _DEPLOY_BINS
        or (binary == "docker" and sub in _DOCKER_DEPLOY)
        or (binary == "kubectl" and sub in _KUBECTL_DEPLOY)
    ):
        return "deploy"
    return "configure"


def _match_bucket(text: str, patterns: Sequence[tuple[str, re.Pattern[str]]]) -> str:
    for name, pattern in patterns:
        if pattern.search(text):
            return name
    return "other"


def analyze_trajectories(paths: Sequence[Path]) -> dict:
    """Aggregate intent distributions, repeat patterns, and failure modes across runs."""
    run_dirs = _iter_run_dirs(paths)
    intents: dict[str, Counter[str]] = {
        k: Counter() for k in ("inspect", "configure", "deploy", "verify")
    }
    intent_dur: Counter[str] = Counter()
    statuses: Counter[str] = Counter()
    cmd_errors: Counter[str] = Counter()
    error_samples: dict[str, str] = {}
    replay_errors: Counter[str] = Counter()
    top_bins: Counter[str] = Counter()
    recovery_cmds = 0
    total_cmds = 0
    repeat_guard_triggers = 0
    replay_pass = 0
    replay_total = 0

    for run_dir in run_dirs:
        metrics = json.loads((run_dir / "eval-metrics.json").read_text(encoding="utf-8"))
        statuses[str(metrics.get("status") or "UNKNOWN")] += 1
        if metrics.get("runbook_replay_pass") is not None:
            replay_total += 1
            if metrics["runbook_replay_pass"]:
                replay_pass += 1
            else:
                bucket = _match_bucket(str(metrics.get("replay_error") or ""), _REPLAY_PATTERNS)
                replay_errors[bucket] += 1

        seen_cmds: set[tuple[str, ...]] = set()
        prev_failed = False
        for event in RunHistory(run_dir).events():
            if event.get("event") != "shell_result":
                continue
            argv = [str(part) for part in (event.get("command") or [])]
            if not argv:
                continue
            total_cmds += 1
            top_bins[Path(argv[0]).name] += 1
            intent = _classify_intent(argv, bool(event.get("state_changing")))
            intents[intent]["count"] += 1
            result = event.get("result") or {}
            exec_info = result.get("execution") or {}
            dur = float(event.get("duration_seconds") or exec_info.get("duration_seconds") or 0.0)
            intent_dur[intent] += dur
            if prev_failed:
                recovery_cmds += 1
            key = (str(event.get("working_directory") or "."), *argv)
            if key in seen_cmds:
                intents[intent]["repeats"] += 1
            seen_cmds.add(key)
            if result.get("repeat_limit"):
                repeat_guard_triggers += 1
            failed = event.get("exit_code") not in (0, None) or bool(event.get("timed_out"))
            if failed:
                intents[intent]["failed"] += 1
                err_text = str(
                    exec_info.get("stderr") or exec_info.get("stdout") or result.get("reason") or ""
                )
                if event.get("timed_out"):
                    err_text = "timed out " + err_text
                bucket = _match_bucket(err_text, _ERROR_PATTERNS)
                cmd_errors[bucket] += 1
                error_samples.setdefault(bucket, " ".join(argv)[:90])
            prev_failed = failed

    return {
        "runs": len(run_dirs),
        "total_commands": total_cmds,
        "recovery_commands": recovery_cmds,
        "repeat_guard_triggers": repeat_guard_triggers,
        "statuses": dict(statuses.most_common()),
        "replay": {
            "passed": replay_pass,
            "attempted": replay_total,
            "failures": dict(replay_errors.most_common()),
        },
        "intents": {
            name: {
                "count": c["count"],
                "share_pct": round(c["count"] / total_cmds * 100, 1) if total_cmds else 0.0,
                "failed": c["failed"],
                "fail_pct": round(c["failed"] / c["count"] * 100, 1) if c["count"] else 0.0,
                "repeats": c["repeats"],
                "repeat_pct": round(c["repeats"] / c["count"] * 100, 1) if c["count"] else 0.0,
                "duration_seconds": round(intent_dur[name], 1),
            }
            for name, c in intents.items()
        },
        "command_errors": [
            {"bucket": b, "count": n, "example": error_samples.get(b, "")}
            for b, n in cmd_errors.most_common()
        ],
        "top_binaries": dict(top_bins.most_common(12)),
    }


def render_analysis(report: dict) -> str:
    """Render trajectory analysis into concise Markdown tables."""
    tot = report["total_commands"]
    rec_pct = round(report["recovery_commands"] / tot * 100, 1) if tot else 0.0
    repl = report["replay"]
    repl_pct = round(repl["passed"] / repl["attempted"] * 100, 1) if repl["attempted"] else 0.0
    lines = [
        f"# Trajectory Analysis ({report['runs']} runs · {tot} commands)",
        "",
        f"- **Statuses:** {report['statuses']}",
        f"- **Post-error recovery commands:** {report['recovery_commands']} ({rec_pct}%)",
        f"- **Repeat guard triggers:** {report['repeat_guard_triggers']}",
        f"- **Runbook replay:** {repl['passed']}/{repl['attempted']} ({repl_pct}%)",
        "",
        "## Command Intent Distribution",
        "| Intent | Count | Share | Failed | Fail % | Repeats | Repeat % | Shell Time |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, s in report["intents"].items():
        lines.append(
            f"| {name} | {s['count']} | {s['share_pct']:.1f}% | {s['failed']} | "
            f"{s['fail_pct']:.1f}% | {s['repeats']} | {s['repeat_pct']:.1f}% | "
            f"{s['duration_seconds']:.0f}s |"
        )
    if report["command_errors"]:
        lines.extend(
            [
                "",
                "## Recurring Command Errors",
                "| Category | Count | Example Command |",
                "| :--- | ---: | :--- |",
            ]
        )
        for item in report["command_errors"]:
            lines.append(f"| {item['bucket']} | {item['count']} | `{item['example']}` |")
    if repl["failures"]:
        lines.extend(["", "## Runbook Replay Failures", "| Category | Count |", "| :--- | ---: |"])
        for bucket, count in repl["failures"].items():
            lines.append(f"| {bucket} | {count} |")
    return "\n".join(lines) + "\n"
