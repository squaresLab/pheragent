#!/usr/bin/env python3
"""Evaluate Step 2.3: agent-agnostic compilation across HerAgent, mini-SWE-agent, and OpenHands.

Holds the trace-compiler, model, runbook header, hardened acceptance checks, and k=2 repair
loop strictly fixed while varying ONLY the verified source trajectory. Non-destructive: stages
normalized trace copies into a fresh output directory and supports resuming completed arms.
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import shlex
import shutil
import statistics
import sys
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from pheragent.deployment.history import RunHistory
from pheragent.deployment.llm import LLMError
from pheragent.deployment.runbook import _extract_body, repair_runbook, synthesize_runbook
from pheragent.deployment.serialization import load_yaml
from pheragent.deployment.task import DeploymentTask
from pheragent.evaluation.metrics import _count_secret_leaks
from pheragent.evaluation.replay import _run_shell, replay_runbook

_SHELL_OPS = frozenset({"&&", "||", "|", ";", ">", ">>", "<", "2>&1", "(", ")"})
_STAGED_EVENTS = frozenset({"run_started", "sources_acquired", "shell_result"})


class AgentTaskSpec(BaseModel):
    name: str
    task_dir: Path
    arms: dict[str, Path]
    reference_session: Path | None = None


class AgentAgnosticSuite(BaseModel):
    name: str = "phase2-3-agent-agnostic"
    model: str = "gpt-5.6-terra"
    max_repairs: int = 2
    timeout: int = 600
    tasks: list[AgentTaskSpec] = Field(default_factory=list)


AgentTaskSpec.model_rebuild()
AgentAgnosticSuite.model_rebuild()


def _read_script(path: Path) -> str | None:
    return path.read_text(encoding="utf-8") if path.is_file() else None


def _normalize_command(command: list[str]) -> list[str]:
    """Strip external harness `cd <abs>/workspace &&` wrappers and keep shell operators unquoted."""
    cmd = list(command)
    if (
        len(cmd) >= 4
        and cmd[0] == "cd"
        and cmd[1].endswith("/workspace")
        and cmd[2] == "&&"
    ):
        cmd = cmd[3:]
    if any(tok in _SHELL_OPS for tok in cmd):
        joined = " ".join(tok if tok in _SHELL_OPS else shlex.quote(tok) for tok in cmd)
        return ["sh", "-lc", joined]
    return cmd


def stage_trace_dir(source_dir: Path, work_dir: Path, task: DeploymentTask) -> RunHistory:
    """Create an isolated trace-only copy of a verified run so all arms use the exact same input."""
    work_dir.mkdir(parents=True, exist_ok=True)
    for filename in ("sources.json", "workspace.diff"):
        src = source_dir / filename
        if src.is_file():
            shutil.copy2(src, work_dir / filename)
    (work_dir / "task.json").write_text(task.model_dump_json(indent=2) + "\n", encoding="utf-8")

    staged_lines: list[str] = []
    for line in (source_dir / "events.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        ev = json.loads(line)
        if ev.get("event") not in _STAGED_EVENTS:
            continue
        if ev.get("event") == "shell_result" and isinstance(ev.get("command"), list):
            ev = dict(ev)
            ev["command"] = _normalize_command(ev["command"])
        staged_lines.append(json.dumps(ev, ensure_ascii=False))
    (work_dir / "events.jsonl").write_text("\n".join(staged_lines) + "\n", encoding="utf-8")
    return RunHistory(work_dir)


def _body_lines(runbook_path: Path) -> list[str]:
    if not runbook_path.is_file():
        return []
    body = _extract_body(runbook_path.read_text(encoding="utf-8"))
    return [
        line.strip()
        for line in body.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]


def _config_keys(run_dir: Path) -> set[str]:
    cfg = run_dir / "config.env.example"
    if not cfg.is_file():
        return set()
    keys: set[str] = set()
    for line in cfg.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key = stripped.removeprefix("export ").split("=", 1)[0].strip()
        if key:
            keys.add(key)
    return keys


def _pair_similarity(dir_a: Path, dir_b: Path) -> dict[str, float | None]:
    lines_a, lines_b = _body_lines(dir_a / "runbook.sh"), _body_lines(dir_b / "runbook.sh")
    if not lines_a or not lines_b:
        return {"line_sim": None, "token_jaccard": None, "knob_jaccard": None}
    line_sim = round(difflib.SequenceMatcher(None, lines_a, lines_b).ratio(), 3)
    tok_a = set(re.findall(r"[A-Za-z0-9_./:-]+", " ".join(lines_a)))
    tok_b = set(re.findall(r"[A-Za-z0-9_./:-]+", " ".join(lines_b)))
    tok_u = tok_a | tok_b
    tok_j = round(len(tok_a & tok_b) / len(tok_u), 3) if tok_u else 1.0
    keys_a, keys_b = _config_keys(dir_a), _config_keys(dir_b)
    keys_u = keys_a | keys_b
    knob_j = round(len(keys_a & keys_b) / len(keys_u), 3) if keys_u else None
    return {"line_sim": line_sim, "token_jaccard": tok_j, "knob_jaccard": knob_j}


def _compile_usage(history: RunHistory) -> dict[str, int]:
    total = {
        "input_tokens": 0,
        "cached_tokens": 0,
        "output_tokens": 0,
        "reasoning_tokens": 0,
        "total_tokens": 0,
        "requests": 0,
    }
    for ev in history.events():
        if ev.get("event") not in {"runbook_synthesized", "runbook_repaired"}:
            continue
        usage = ev.get("usage") or {}
        for key in total:
            total[key] += int(usage.get(key) or 0)
    return total


def _is_infra_error(error: str | None) -> bool:
    return bool(error and error.startswith(("teardown failed:", "setup failed:")))


def compile_and_eval_arm(
    *,
    task: DeploymentTask,
    task_dir: Path,
    source_dir: Path,
    work_dir: Path,
    model: str,
    max_repairs: int,
    timeout: int,
    synth_fn=synthesize_runbook,
    repair_fn=repair_runbook,
    replay_fn=replay_runbook,
) -> dict[str, Any]:
    """Compile one trajectory into runbook.sh and verify with up to max_repairs clean replays."""
    cached = work_dir / "arm-result.json"
    if cached.is_file():
        return json.loads(cached.read_text(encoding="utf-8"))

    history = stage_trace_dir(source_dir.resolve(), work_dir, task)
    setup = _read_script(task_dir / "setup.sh")
    teardown = _read_script(task_dir / "teardown.sh")
    runbook_path = work_dir / "runbook.sh"

    script = synth_fn(work_dir, history, task, model=model)
    runbook_path.write_text(script, encoding="utf-8")
    runbook_path.chmod(0o755)

    attempts: list[dict[str, Any]] = []
    for repair_idx in range(max_repairs + 1):
        label = "pass 1" if repair_idx == 0 else f"repair {repair_idx}/{max_repairs}"
        print(f"    [{label}] replaying ...", end=" ", file=sys.stderr, flush=True)
        outcome = replay_fn(
            work_dir,
            task,
            setup=setup,
            teardown=teardown,
            timeout=timeout,
            source_base=task_dir.resolve(),
        )
        verdict = "PASS" if outcome.passed else f"FAIL (exit={outcome.exit_code})"
        print(f"{verdict} ({outcome.duration_seconds:.1f}s)", file=sys.stderr, flush=True)
        attempts.append(
            {
                "attempt": repair_idx + 1,
                "passed": outcome.passed,
                "exit_code": outcome.exit_code,
                "duration_seconds": outcome.duration_seconds,
                "error": outcome.error,
            }
        )
        if outcome.passed or repair_idx == max_repairs or _is_infra_error(outcome.error):
            break
        err_msg = outcome.error or f"runbook exited with code {outcome.exit_code}"
        try:
            script = repair_fn(
                work_dir,
                history,
                task,
                model=model,
                current_script=runbook_path.read_text(encoding="utf-8"),
                error=err_msg,
            )
        except LLMError as exc:
            attempts[-1]["repair_llm_error"] = str(exc)
            break
        runbook_path.write_text(script, encoding="utf-8")
        runbook_path.chmod(0o755)

    if teardown:
        _run_shell(teardown, cwd=work_dir, env=os.environ, timeout=timeout)

    final_passed = bool(attempts and attempts[-1]["passed"])
    first_passed = bool(attempts and attempts[0]["passed"])
    repairs_used = (len(attempts) - 1) if final_passed else None
    body_lines = _body_lines(runbook_path)
    knobs = sorted(_config_keys(work_dir))
    rb_text = runbook_path.read_text(encoding="utf-8")
    result: dict[str, Any] = {
        "source_dir": str(source_dir),
        "work_dir": str(work_dir),
        "first_pass_replay_pass": first_passed,
        "final_replay_pass": final_passed,
        "repairs_used": repairs_used,
        "replay_attempts": len(attempts),
        "final_replay_duration_seconds": attempts[-1]["duration_seconds"] if attempts else None,
        "first_failure_error": None if first_passed else attempts[0]["error"],
        "final_error": None if final_passed else (attempts[-1]["error"] if attempts else None),
        "body_line_count": len(body_lines),
        "config_knob_count": len(knobs),
        "config_knobs": knobs,
        "uses_ensure_secret": "ensure_secret " in _extract_body(rb_text),
        "secret_leaks": _count_secret_leaks(work_dir),
        "compile_usage": _compile_usage(history),
        "attempts": attempts,
    }
    cached.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def _summarize_arms(task_rows: list[dict[str, Any]], arm_names: list[str]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for arm in arm_names:
        items = [row["arms"][arm] for row in task_rows if arm in row["arms"]]
        if not items:
            continue
        n = len(items)
        p1 = sum(1 for x in items if x["first_pass_replay_pass"])
        pf = sum(1 for x in items if x["final_replay_pass"])
        repairs = [x["repairs_used"] for x in items if x["repairs_used"] is not None]
        durs = [
            x["final_replay_duration_seconds"]
            for x in items
            if x["final_replay_pass"] and x["final_replay_duration_seconds"] is not None
        ]
        summary[arm] = {
            "tasks": n,
            "first_pass": p1,
            "final_pass": pf,
            "mean_repairs_on_pass": round(sum(repairs) / len(repairs), 2) if repairs else None,
            "repair_hist": {
                "0": sum(1 for x in items if x["repairs_used"] == 0),
                "1": sum(1 for x in items if x["repairs_used"] == 1),
                "2": sum(1 for x in items if x["repairs_used"] == 2),
                "fail": sum(1 for x in items if not x["final_replay_pass"]),
            },
            "median_replay_seconds": round(statistics.median(durs), 1) if durs else None,
            "mean_body_lines": round(sum(x["body_line_count"] for x in items) / n, 1),
            "mean_knobs": round(sum(x["config_knob_count"] for x in items) / n, 1),
            "secret_leaks_total": sum(x["secret_leaks"] for x in items),
            "mean_compile_tokens": round(
                sum(x["compile_usage"]["total_tokens"] for x in items) / n
            ),
        }
    return summary


def _render_tables(
    task_rows: list[dict[str, Any]], arm_summary: dict[str, Any], arm_names: list[str]
) -> str:
    lines = [
        "### Per-Agent Summary",
        (
            "| Arm | 1st-pass | Final (k<=2) | Repairs (0/1/2/fail) | Med replay | "
            "Mean lines | Mean knobs | Leaks | Mean tokens |"
        ),
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm in arm_names:
        s = arm_summary.get(arm)
        if not s:
            continue
        h = s["repair_hist"]
        hist = f"{h['0']}/{h['1']}/{h['2']}/{h['fail']}"
        med = f"{s['median_replay_seconds']}s" if s["median_replay_seconds"] is not None else "-"
        lines.append(
            f"| `{arm}` | {s['first_pass']}/{s['tasks']} | {s['final_pass']}/{s['tasks']} | "
            f"{hist} | {med} | {s['mean_body_lines']} | {s['mean_knobs']} | "
            f"{s['secret_leaks_total']} | {s['mean_compile_tokens']} |"
        )

    lines.extend(["", "### Per-Task Breakdown"])
    header = (
        "| Task | "
        + " | ".join(f"`{a}`" for a in arm_names)
        + " | Cross-arm sim (line/tok/knob) |"
    )
    sep = "| :--- | " + " | ".join(":---:" for _ in arm_names) + " | :---: |"
    lines.extend([header, sep])
    for row in task_rows:
        cells = []
        for arm in arm_names:
            item = row["arms"].get(arm)
            if not item:
                cells.append("-")
            elif item["final_replay_pass"]:
                dur = item["final_replay_duration_seconds"]
                cells.append(f"PASS (r={item['repairs_used']}, {dur:.0f}s)")
            else:
                cells.append("FAIL")
        sims = list(row["cross_arm_similarity"].values())
        if sims:
            ls = [x["line_sim"] for x in sims if x["line_sim"] is not None]
            ts = [x["token_jaccard"] for x in sims if x["token_jaccard"] is not None]
            ks = [x["knob_jaccard"] for x in sims if x["knob_jaccard"] is not None]
            sim_s = (
                f"{sum(ls)/len(ls):.2f} / {sum(ts)/len(ts):.2f} / "
                + (f"{sum(ks)/len(ks):.2f}" if ks else "n/a")
            )
        else:
            sim_s = "-"
        lines.append(f"| `{row['name']}` | " + " | ".join(cells) + f" | {sim_s} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Step 2.3 agent-agnostic compiler study.")
    parser.add_argument(
        "suite",
        type=Path,
        help="YAML manifest (e.g. research/properties/phase2-3-agent-agnostic.yaml).",
    )
    parser.add_argument("--tasks", default=None, help="Optional comma-separated task subset.")
    parser.add_argument("--arms", default=None, help="Optional comma-separated arm subset.")
    parser.add_argument("--model", default=None, help="Override compiler model.")
    parser.add_argument("--max-repairs", type=int, default=None, help="Override k repair budget.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output/resume directory (reuses completed arm-result.json files).",
    )
    args = parser.parse_args(argv)

    suite = AgentAgnosticSuite.model_validate(load_yaml(args.suite))
    model = args.model or suite.model
    max_repairs = suite.max_repairs if args.max_repairs is None else args.max_repairs
    selected_tasks = {t.strip() for t in args.tasks.split(",") if t.strip()} if args.tasks else None
    selected_arms = {a.strip() for a in args.arms.split(",") if a.strip()} if args.arms else None

    out_dir = args.out_dir or (
        Path(".pheragent/trajectories/test")
        / f"{suite.name}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    arm_order: list[str] = []
    task_rows: list[dict[str, Any]] = []
    for spec in suite.tasks:
        if selected_tasks and spec.name not in selected_tasks:
            continue
        task = DeploymentTask.model_validate(load_yaml(spec.task_dir / "task.yaml"))
        print(f"\n==> {spec.name}", file=sys.stderr, flush=True)
        row_arms: dict[str, Any] = {}
        arm_dirs: dict[str, Path] = {}
        for arm_name, src_dir in spec.arms.items():
            if selected_arms and arm_name not in selected_arms:
                continue
            if arm_name not in arm_order:
                arm_order.append(arm_name)
            work_dir = out_dir / spec.name / arm_name
            print(f"  [{arm_name}] compiling {src_dir.name} ...", file=sys.stderr, flush=True)
            row_arms[arm_name] = compile_and_eval_arm(
                task=task,
                task_dir=spec.task_dir,
                source_dir=src_dir,
                work_dir=work_dir,
                model=model,
                max_repairs=max_repairs,
                timeout=suite.timeout,
            )
            arm_dirs[arm_name] = work_dir

        cross_sim = {
            f"{a}__vs__{b}": _pair_similarity(arm_dirs[a], arm_dirs[b])
            for a, b in combinations(arm_dirs.keys(), 2)
        }
        vs_session = (
            {
                arm: _pair_similarity(wdir, spec.reference_session)
                for arm, wdir in arm_dirs.items()
            }
            if spec.reference_session and spec.reference_session.is_dir()
            else {}
        )
        task_rows.append(
            {
                "name": spec.name,
                "arms": row_arms,
                "cross_arm_similarity": cross_sim,
                "vs_heragent_session": vs_session,
            }
        )

    arm_summary = _summarize_arms(task_rows, arm_order)
    report = {
        "suite": suite.name,
        "model": model,
        "max_repairs": max_repairs,
        "arm_summary": arm_summary,
        "tasks": task_rows,
    }
    report_path = out_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md = _render_tables(task_rows, arm_summary, arm_order)
    (out_dir / "report.md").write_text(md + "\n", encoding="utf-8")
    print("\n" + md)
    print(f"\nSaved report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
