"""Paper-ready human-readable reporting for HerAgent evaluation metrics."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from .metrics import AggregateMetrics, RunComparison, RunMetrics


def render_summary(runs: Sequence[RunMetrics]) -> str:
    """Render a concise, paper-ready Markdown table for one or more runs."""
    headers = (
        "Run",
        "Status",
        "Check",
        "Replay",
        "Gaps",
        "Cycles",
        "Fail %",
        "Loop %",
        "Recov %",
        "Tokens",
        "Duration",
        "Leaks",
    )
    align = (
        ":---",
        ":---",
        ":---:",
        ":---:",
        "---:",
        "---:",
        "---:",
        "---:",
        "---:",
        "---:",
        "---:",
        "---:",
    )
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(align) + " |",
    ]
    for m in runs:
        row = (
            m.run_name,
            m.status,
            _fmt_bool(m.check_pass),
            _fmt_bool(m.runbook_replay_pass),
            str(m.runbook_gap_count),
            str(m.cycles),
            _fmt_pct(m.cmd_failure_rate),
            _fmt_pct(m.loop_ratio),
            _fmt_pct(m.error_recovery_rate),
            _fmt_tokens(m.total_tokens),
            _fmt_duration(m.duration_seconds),
            str(m.secret_leaks),
        )
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def write_evaluation(run_dir: Path, metrics: RunMetrics) -> tuple[Path, Path]:
    """Persist both raw JSON metrics and derived human-readable Markdown summary."""
    metrics_path = run_dir / "eval-metrics.json"
    summary_path = run_dir / "eval-summary.md"
    metrics_path.write_text(metrics.model_dump_json(indent=2) + "\n", encoding="utf-8")
    summary_path.write_text(render_summary([metrics]), encoding="utf-8")
    return metrics_path, summary_path


def render_comparison(comparison: RunComparison) -> str:
    """Render a paper-ready baseline-vs-candidate delta table with gate verdict."""
    base, cand = comparison.baseline, comparison.candidate
    rows = [
        ("Status", base.status, cand.status, _fmt_transition(base.status, cand.status)),
        (
            "Check",
            _fmt_bool(base.check_pass),
            _fmt_bool(cand.check_pass),
            _fmt_transition(_fmt_bool(base.check_pass), _fmt_bool(cand.check_pass)),
        ),
        (
            "Replay",
            _fmt_bool(base.runbook_replay_pass),
            _fmt_bool(cand.runbook_replay_pass),
            _fmt_transition(
                _fmt_bool(base.runbook_replay_pass), _fmt_bool(cand.runbook_replay_pass)
            ),
        ),
        (
            "Runbook Gaps",
            str(base.runbook_gap_count),
            str(cand.runbook_gap_count),
            _fmt_int_delta(base.runbook_gap_count, cand.runbook_gap_count),
        ),
        ("Cycles", str(base.cycles), str(cand.cycles), _fmt_int_delta(base.cycles, cand.cycles)),
        (
            "Fail %",
            _fmt_pct(base.cmd_failure_rate),
            _fmt_pct(cand.cmd_failure_rate),
            _fmt_pp_delta(base.cmd_failure_rate, cand.cmd_failure_rate),
        ),
        (
            "Loop %",
            _fmt_pct(base.loop_ratio),
            _fmt_pct(cand.loop_ratio),
            _fmt_pp_delta(base.loop_ratio, cand.loop_ratio),
        ),
        (
            "Avg In / Cycle",
            _fmt_tokens(round(base.avg_input_tokens_per_cycle)),
            _fmt_tokens(round(cand.avg_input_tokens_per_cycle)),
            _fmt_token_delta(
                round(base.avg_input_tokens_per_cycle), round(cand.avg_input_tokens_per_cycle)
            ),
        ),
        (
            "Total Tokens",
            _fmt_tokens(base.total_tokens),
            _fmt_tokens(cand.total_tokens),
            _fmt_token_delta(base.total_tokens, cand.total_tokens),
        ),
        (
            "Duration",
            _fmt_duration(base.duration_seconds),
            _fmt_duration(cand.duration_seconds),
            _fmt_duration_delta(base.duration_seconds, cand.duration_seconds),
        ),
        (
            "Secret Leaks",
            str(base.secret_leaks),
            str(cand.secret_leaks),
            _fmt_int_delta(base.secret_leaks, cand.secret_leaks),
        ),
    ]
    lines = [
        f"| Metric | Baseline ({base.run_name}) | Candidate ({cand.run_name}) | Delta |",
        "| :--- | ---: | ---: | ---: |",
        *(f"| {name} | {b} | {c} | {d} |" for name, b, c, d in rows),
        "",
        "Gate: PASS"
        if comparison.passed_gates
        else "Gate: FAIL — " + "; ".join(comparison.regressions),
    ]
    return "\n".join(lines) + "\n"


def render_aggregate(groups: Sequence[AggregateMetrics]) -> str:
    """Render a paper-ready multi-run / ablation summary table."""
    headers = (
        "Variant",
        "k",
        "Pass",
        "pass@k",
        "pass^k",
        "Replay %",
        "Med Cycles",
        "Med Gaps",
        "Tok / Success",
        "Med Dur",
        "FP",
        "Leaks",
    )
    align = (
        ":---",
        "---:",
        "---:",
        "---:",
        "---:",
        "---:",
        "---:",
        "---:",
        "---:",
        "---:",
        "---:",
        "---:",
    )
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(align) + " |",
    ]
    for g in groups:
        row = (
            g.label,
            str(g.trials),
            f"{g.successes}/{g.trials} ({g.pass_rate * 100:.0f}%)",
            f"{g.pass_at_k:.2f}",
            f"{g.pass_pow_k:.2f}",
            _fmt_pct(g.replay_pass_rate),
            f"{g.median_cycles:g}",
            f"{g.median_gaps:g}",
            _fmt_tokens(round(g.tokens_per_success)) if g.tokens_per_success is not None else "—",
            _fmt_duration(g.median_duration_seconds),
            str(g.false_positives),
            str(g.secret_leaks),
        )
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def _fmt_transition(before: str, after: str) -> str:
    return "—" if before == after else f"{before} → {after}"


def _fmt_int_delta(before: int, after: int) -> str:
    diff = after - before
    if diff == 0:
        return "0"
    sign = "+" if diff > 0 else ""
    pct = f" ({diff / before * 100:+.1f}%)" if before else ""
    return f"{sign}{diff}{pct}"


def _fmt_pp_delta(before: float, after: float) -> str:
    diff_pp = (after - before) * 100
    if abs(diff_pp) < 0.05:
        return "0.0pp"
    return f"{diff_pp:+.1f}pp"


def _fmt_token_delta(before: int, after: int) -> str:
    diff = after - before
    if diff == 0:
        return "0"
    sign = "+" if diff > 0 else "-"
    pct = f" ({diff / before * 100:+.1f}%)" if before else ""
    return f"{sign}{_fmt_tokens(abs(diff))}{pct}"


def _fmt_duration_delta(before: float, after: float) -> str:
    diff = after - before
    if abs(diff) < 0.5:
        return "0s"
    sign = "+" if diff > 0 else "-"
    pct = f" ({diff / before * 100:+.1f}%)" if before else ""
    return f"{sign}{_fmt_duration(abs(diff))}{pct}"


def _fmt_bool(value: bool | None) -> str:
    if value is None:
        return "—"
    return "PASS" if value else "FAIL"


def _fmt_pct(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value * 100:.1f}%"


def _fmt_tokens(tokens: int) -> str:
    if tokens >= 1_000_000:
        return f"{tokens / 1_000_000:.2f}M"
    if tokens >= 1_000:
        return f"{tokens / 1_000:.1f}k"
    return str(tokens)


def _fmt_duration(seconds: float) -> str:
    whole = round(seconds)
    if whole < 60:
        return f"{whole}s"
    minutes, rem = divmod(whole, 60)
    return f"{minutes}m {rem:02d}s"
