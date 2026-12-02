"""Lightweight, self-contained HTML trajectory viewer for HerAgent runs."""

from __future__ import annotations

import json
import shlex
from collections import Counter
from pathlib import Path

from .metrics import timing_breakdown

_DOC_READ_COMMANDS = {
    "cat",
    "find",
    "grep",
    "head",
    "ls",
    "nl",
    "pwd",
    "rg",
    "sed",
    "stat",
    "tail",
    "tree",
    "wc",
}
_OUTPUT_CHAR_LIMIT = 4_000
_TEMPLATE_MARKER = "__PHERAGENT_RUNS_JSON__"


def _read_text(path: Path, *, limit: int = 24_000) -> str:
    if not path.is_file():
        return ""
    with path.open(encoding="utf-8", errors="replace") as handle:
        text = handle.read(limit + 1)
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n\n[truncated at {limit:,} characters; full file: {path}]"


def _read_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        return {}


def _is_doc_read(command: list[str], state_changing: bool) -> bool:
    if state_changing or not command:
        return False
    return Path(command[0]).name in _DOC_READ_COMMANDS


def _clip_output(text: str) -> str:
    if len(text) <= _OUTPUT_CHAR_LIMIT:
        return text
    half = _OUTPUT_CHAR_LIMIT // 2
    omitted = len(text) - _OUTPUT_CHAR_LIMIT
    return f"{text[:half]}\n\n... [{omitted:,} chars omitted in viewer] ...\n\n{text[-half:]}"


def _est_tokens(value: object) -> int:
    # ponytail: ~4 chars/token heuristic; swap for tiktoken only if exact billing counts are needed
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return (len(text) + 3) // 4 if text else 0


def _context_budget(instructions: str, payload: dict) -> dict[str, int]:
    budget: dict[str, int] = {}
    if instructions:
        budget["instructions"] = _est_tokens(instructions)
    for key, value in payload.items():
        budget[str(key)] = _est_tokens(value)
    budget["total"] = sum(budget.values())
    return budget


def _parse_run_identity(run_dir: Path, root: Path) -> dict[str, str]:
    name = run_dir.name
    parts = name.split("__")
    variant = parts[0] if len(parts) >= 3 else ""
    task = parts[1] if len(parts) >= 3 else name
    trial = parts[2] if len(parts) >= 3 else ""
    rel = run_dir.relative_to(root) if run_dir.is_relative_to(root) else Path(name)
    suite = run_dir.parent.name if run_dir != root else ""
    split = rel.parts[0] if len(rel.parts) >= 3 else ""
    return {
        "id": str(rel) if str(rel) != "." else name,
        "name": name,
        "suite": suite,
        "split": split,
        "variant": variant,
        "task": task,
        "trial": trial,
    }


def load_trajectory(run_dir: Path, *, root: Path | None = None) -> dict:
    """Extract a compact, viewer-ready summary and step timeline from one run directory."""
    run_dir = run_dir.resolve()
    base = root.resolve() if root is not None else run_dir.parent
    events_path = run_dir / "events.jsonl"
    events: list[dict] = []
    if events_path.is_file():
        for line in events_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.strip():
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    continue

    metrics = _read_json(run_dir / "eval-metrics.json")
    report = _read_json(run_dir / "final-report.json")
    task_json = _read_json(run_dir / "task.json")
    identity = _parse_run_identity(run_dir, base)

    requests_by_iter: dict[int, dict] = {}
    decisions: dict[int, dict] = {}
    results_by_iter: dict[int, dict] = {}
    instructions = ""
    model = report.get("model") or metrics.get("model") or ""
    started_at = ""
    for event in events:
        kind = event.get("event")
        if kind == "run_started":
            model = model or str(event.get("model") or "")
            started_at = str(event.get("timestamp") or "")
        elif kind == "model_request" and "iteration" in event:
            requests_by_iter[int(event["iteration"])] = event
            if not instructions and event.get("instructions"):
                instructions = str(event["instructions"])
        elif kind == "decision" and "iteration" in event:
            decisions[int(event["iteration"])] = event
        elif kind in {
            "shell_result",
            "record_result",
            "finish_result",
            "input_result",
            "model_error",
        }:
            if "iteration" in event:
                results_by_iter[int(event["iteration"])] = event

    steps: list[dict] = []
    seen_commands: Counter[tuple[str, ...]] = Counter()
    doc_read_turns = 0
    doc_read_tokens = 0
    truncated_turns = 0
    duplicate_turns = 0
    total_tokens = 0

    for iteration in sorted(set(requests_by_iter) | set(decisions) | set(results_by_iter)):
        req_event = requests_by_iter.get(iteration, {})
        req_payload = req_event.get("payload")
        dec_event = decisions.get(iteration, {})
        dec = dec_event.get("value") or {}
        usage = dec_event.get("usage") or {}
        tokens = int(usage.get("total_tokens") or 0)
        total_tokens += tokens
        res_event = results_by_iter.get(iteration, {})
        res_kind = res_event.get("event")
        action = str(dec.get("action") or ("error" if res_kind == "model_error" else "unknown"))
        step: dict = {
            "iteration": iteration,
            "action": action,
            "reason": str(dec.get("reason") or res_event.get("reason") or ""),
            "tokens": tokens,
            "ok": True,
            "doc_read": False,
            "state_changing": False,
            "truncated": False,
            "duplicate": False,
            "sequence": res_event.get("sequence"),
        }
        if isinstance(req_payload, dict):
            step["payload"] = req_payload
            step["context_budget"] = _context_budget(instructions, req_payload)
        if res_kind == "model_error":
            step["ok"] = False
            step["stderr"] = _clip_output(str(res_event.get("reason") or ""))
        elif action == "shell" and res_kind == "shell_result":
            command = list(res_event.get("command") or dec.get("command") or [])
            result = res_event.get("result") or {}
            execution = result.get("execution") or {}
            state_changing = bool(res_event.get("state_changing", False))
            doc_read = _is_doc_read(command, state_changing)
            cmd_key = tuple(command)
            is_dup = bool(command) and seen_commands[cmd_key] > 0
            if command:
                seen_commands[cmd_key] += 1
            out_chars = int(
                execution.get("output_characters") or len(execution.get("stdout") or "")
            )
            truncated = bool(execution.get("output_truncated")) or out_chars > 1_200
            if doc_read:
                doc_read_turns += 1
                doc_read_tokens += tokens
            if truncated:
                truncated_turns += 1
            if is_dup:
                duplicate_turns += 1
            step.update(
                {
                    "command": shlex.join(command) if command else "",
                    "working_directory": str(res_event.get("working_directory") or "."),
                    "status": str(result.get("status") or ""),
                    "ok": result.get("status") == "succeeded",
                    "exit_code": execution.get("exit_code"),
                    "duration_seconds": execution.get("duration_seconds"),
                    "stdout": _clip_output(str(execution.get("stdout") or "")),
                    "stderr": _clip_output(
                        str(execution.get("stderr") or result.get("reason") or "")
                    ),
                    "output_characters": out_chars,
                    "output_log": str(execution.get("output_log") or ""),
                    "doc_read": doc_read,
                    "state_changing": state_changing,
                    "truncated": truncated,
                    "duplicate": is_dup,
                }
            )
        elif action == "record":
            rec = res_event.get("result") or {}
            rejected = rec.get("status") == "record_rejected"
            step.update(
                {
                    "component": str(dec.get("component") or ""),
                    "deployed": bool(dec.get("deployed")),
                    "ok": not rejected and bool(dec.get("deployed")),
                    "evidence_events": dec.get("evidence_events") or [],
                    "verification_events": dec.get("verification_events") or [],
                    "stderr": str(rec.get("reason") or "") if rejected else "",
                }
            )
        elif action == "finish":
            fin = res_event.get("result") or {}
            rejected = fin.get("status") == "finish_rejected"
            final_status = str(report.get("status") or metrics.get("status") or "")
            deployed = dec.get("deployed")
            ok = (
                False
                if rejected
                else (bool(deployed) if deployed is not None else final_status == "SUCCESS")
            )
            step.update(
                {
                    "deployed": bool(deployed) if deployed is not None else ok,
                    "ok": ok,
                    "verification_events": dec.get("verification_events") or [],
                    "stderr": str(fin.get("reason") or "") if rejected else "",
                }
            )
        steps.append(step)

    status = str(metrics.get("status") or report.get("status") or "INCOMPLETE")
    report_tokens = int((report.get("usage") or {}).get("total_tokens") or 0)
    final_tokens = int(metrics.get("total_tokens") or report_tokens or total_tokens)
    llm_seconds, shell_seconds = timing_breakdown(events)
    return {
        **identity,
        "path": str(run_dir),
        "started_at": started_at,
        "model": model,
        "objective": str((task_json.get("task") or {}).get("objective") or ""),
        "status": status,
        "reason": str(report.get("reason") or ""),
        "check_pass": metrics.get("check_pass"),
        "replay_pass": metrics.get("runbook_replay_pass"),
        "cycles": int(metrics.get("cycles") or report.get("cycles") or len(steps)),
        "duration_seconds": float(
            metrics.get("duration_seconds") or report.get("duration_seconds") or 0.0
        ),
        "llm_duration_seconds": float(metrics.get("llm_duration_seconds") or llm_seconds),
        "shell_duration_seconds": float(metrics.get("shell_duration_seconds") or shell_seconds),
        "total_tokens": final_tokens,
        "doc_read_turns": doc_read_turns,
        "doc_read_tokens": doc_read_tokens,
        "truncated_turns": truncated_turns,
        "duplicate_turns": duplicate_turns,
        "steps": steps,
        "instructions": instructions,
        "plan": _read_text(run_dir / "plan.md"),
        "runbook": _read_text(run_dir / "runbook.sh"),
        "diff": _read_text(run_dir / "workspace.diff"),
        "reflection": _read_text(run_dir / "reflection.txt"),
    }


def discover_run_dirs(root: Path) -> list[Path]:
    """Return all run directories under root (or [root] if root itself is a run dir)."""
    root = root.resolve()
    if (root / "events.jsonl").is_file():
        return [root]
    if not root.is_dir():
        return []
    found = [path.parent for path in root.rglob("events.jsonl")]
    found.sort(key=lambda path: path.stat().st_mtime, reverse=True)
    return found


def build_viewer(root: Path, output: Path | None = None) -> tuple[Path, int]:
    """Generate a single offline HTML viewer embedding all trajectories under root."""
    root = root.resolve()
    run_dirs = discover_run_dirs(root)
    runs = [load_trajectory(run_dir, root=root) for run_dir in run_dirs]
    target = (output or (root / "viewer.html")).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    template = Path(__file__).with_name("_viewer.html").read_text(encoding="utf-8")
    payload = json.dumps(runs, ensure_ascii=False).replace("</", "<\\/")
    html = template.replace(_TEMPLATE_MARKER, payload, 1)
    target.write_text(html, encoding="utf-8")
    return target, len(runs)
