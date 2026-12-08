"""Internal CLI entrypoint: uv run python -m pheragent.evaluation ..."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .analyze import analyze_trajectories, render_analysis
from .episodes import sync_episodes
from .insights import extract_insights
from .metrics import aggregate_runs, compare_runs, evaluate_run
from .report import render_aggregate, render_comparison, render_summary, write_evaluation
from .runner import run_suite
from .viewer import build_viewer


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw and raw[0] == "run":
        return _run_suite_cli(raw[1:])
    if raw and raw[0] == "episodes":
        return _episodes_cli(raw[1:])
    if raw and raw[0] == "insights":
        return _insights_cli(raw[1:])
    if raw and raw[0] == "view":
        return _view_cli(raw[1:])
    if raw and raw[0] == "analyze":
        return _analyze_cli(raw[1:])

    parser = argparse.ArgumentParser(
        prog="python -m pheragent.evaluation",
        description="Compute deterministic post-run evaluation metrics for HerAgent.",
    )
    parser.add_argument("run_dirs", nargs="+", type=Path, help="One or more run directories.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--compare",
        action="store_true",
        help="Compare two runs (baseline then candidate) and enforce regression gates.",
    )
    mode.add_argument(
        "--aggregate",
        action="store_true",
        help="Aggregate k runs into pass@k, pass^k, and tokens-per-success metrics.",
    )
    parser.add_argument("--label", default="suite", help="Variant label for --aggregate.")
    parser.add_argument("--verify", action="store_true", help="Run task.check externally.")
    parser.add_argument(
        "--replay",
        action="store_true",
        help="Replay runbook.sh into a fresh workspace and run task.check.",
    )
    parser.add_argument(
        "--teardown",
        default=None,
        help="Shell command to clean the target before replaying runbook.sh.",
    )
    parser.add_argument(
        "--timeout", type=int, default=600, help="Timeout in seconds for verify/replay commands."
    )
    parser.add_argument("--json", action="store_true", help="Print raw JSON metrics to stdout.")
    parser.add_argument(
        "--no-write",
        action="store_true",
        help="Do not write eval-metrics.json / eval-summary.md into run directories.",
    )
    args = parser.parse_args(raw)

    if args.compare and len(args.run_dirs) != 2:
        print("evaluation error: --compare requires exactly 2 run directories", file=sys.stderr)
        return 2

    results = []
    for run_dir in args.run_dirs:
        if not run_dir.is_dir():
            print(f"evaluation error: not a directory: {run_dir}", file=sys.stderr)
            return 2
        metrics = evaluate_run(
            run_dir,
            verify=args.verify,
            replay=args.replay,
            teardown=args.teardown,
            timeout=args.timeout,
        )
        if not args.no_write:
            write_evaluation(run_dir, metrics)
        results.append(metrics)

    if args.compare:
        comparison = compare_runs(results[0], results[1])
        if args.json:
            print(json.dumps(comparison.model_dump(), indent=2))
        else:
            print(render_comparison(comparison), end="")
        return 0 if comparison.passed_gates else 1

    if args.aggregate:
        agg = aggregate_runs(results, label=args.label)
        if args.json:
            print(json.dumps(agg.model_dump(), indent=2))
        else:
            print(render_aggregate([agg]), end="")
        return 0

    if args.json:
        payload = (
            results[0].model_dump()
            if len(results) == 1
            else [item.model_dump() for item in results]
        )
        print(json.dumps(payload, indent=2))
    else:
        print(render_summary(results), end="")
    return 0


def _run_suite_cli(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m pheragent.evaluation run",
        description="Run a declarative evaluation or component ablation suite.",
    )
    parser.add_argument("suite", type=Path, help="Path to suite YAML.")
    parser.add_argument("--output", type=Path, default=None, help="Output directory for the suite.")
    parser.add_argument("--model", default=None, help="Override suite model.")
    parser.add_argument("--trials", type=int, default=None, help="Override trials (k) per task.")
    parser.add_argument("--no-replay", action="store_true", help="Skip runbook.sh replay.")
    parser.add_argument(
        "--no-sandbox",
        action="store_true",
        help="Disable bwrap isolation for agent shell commands (opt-out).",
    )
    parser.add_argument("--json", action="store_true", help="Print raw suite JSON to stdout.")
    args = parser.parse_args(argv)

    result = run_suite(
        args.suite,
        args.output,
        model=args.model,
        trials=args.trials,
        replay=False if args.no_replay else None,
        sandbox=False if args.no_sandbox else None,
    )
    if args.json:
        print(json.dumps(result.model_dump(), indent=2))
    else:
        print(render_aggregate(result.aggregates), end="")
    return 0


def _episodes_cli(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m pheragent.evaluation episodes",
        description="Sync completed training trajectories into an append-only episodes.jsonl pool.",
    )
    parser.add_argument(
        "trajectories_dir",
        nargs="?",
        type=Path,
        default=Path(".pheragent/trajectories/train"),
        help="Training trajectories directory (must be train split).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(".pheragent/experience/episodes.jsonl"),
        help="Destination append-only episodes.jsonl path.",
    )
    args = parser.parse_args(argv)
    added = sync_episodes(args.trajectories_dir, args.output)
    total = 0
    if args.output.is_file():
        with args.output.open(encoding="utf-8") as handle:
            total = sum(1 for line in handle if line.strip())
    print(f"appended {added} new episode(s); total {total} in {args.output}")
    return 0


def _insights_cli(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m pheragent.evaluation insights",
        description="Extract and update DevOps insights.md sequentially from train episodes.jsonl.",
    )
    parser.add_argument(
        "episodes",
        nargs="?",
        type=Path,
        default=Path(".pheragent/experience/episodes.jsonl"),
        help="Input train episodes.jsonl file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(".pheragent/experience/insights.md"),
        help="Output Markdown insights file.",
    )
    parser.add_argument("--model", default="gpt-5.6-terra", help="LLM model for extraction.")
    parser.add_argument("--batch-size", type=int, default=4, help="Cross-task success batch size.")
    parser.add_argument("--max-insights", type=int, default=25, help="Soft insight count target.")
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Ignore prior insights and state cursor and rebuild from scratch.",
    )
    args = parser.parse_args(argv)
    insights, calls = extract_insights(
        args.episodes,
        args.output,
        model=args.model,
        batch_size=args.batch_size,
        max_insights=args.max_insights,
        rebuild=args.rebuild,
    )
    print(
        f"completed {calls} extractor call(s); {len(insights)} active insight(s) in {args.output}"
    )
    return 0


def _view_cli(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m pheragent.evaluation view",
        description="Build a lightweight, offline HTML trajectory viewer for VS Code or a browser.",
    )
    parser.add_argument(
        "path",
        nargs="?",
        type=Path,
        default=Path(".pheragent/trajectories"),
        help="Trajectory root, suite directory, or single run directory.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Destination HTML file (default: <path>/viewer.html).",
    )
    args = parser.parse_args(argv)
    target, count = build_viewer(args.path, args.output)
    print(f"wrote viewer for {count} run(s): {target}")
    return 0


def _analyze_cli(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m pheragent.evaluation analyze",
        description="Analyze command intents, repeats, and failures across train/val runs.",
    )
    parser.add_argument("paths", nargs="+", type=Path, help="Suite or run directories (non-test).")
    parser.add_argument("--json", action="store_true", help="Print raw JSON analysis to stdout.")
    args = parser.parse_args(argv)
    report = analyze_trajectories(args.paths)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(render_analysis(report), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
