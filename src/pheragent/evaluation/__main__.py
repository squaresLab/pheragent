"""Internal CLI entrypoint: uv run python -m pheragent.evaluation ..."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .metrics import aggregate_runs, compare_runs, evaluate_run
from .report import render_aggregate, render_comparison, render_summary, write_evaluation
from .runner import run_suite


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw and raw[0] == "run":
        return _run_suite_cli(raw[1:])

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
    parser.add_argument("--json", action="store_true", help="Print raw suite JSON to stdout.")
    args = parser.parse_args(argv)

    result = run_suite(
        args.suite,
        args.output,
        model=args.model,
        trials=args.trials,
        replay=False if args.no_replay else None,
    )
    if args.json:
        print(json.dumps(result.model_dump(), indent=2))
    else:
        print(render_aggregate(result.aggregates), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
