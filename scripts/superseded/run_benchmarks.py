"""CLI runner for B2B-TaintRollbackBench."""

from __future__ import annotations

import argparse
import json

from agent_trace_research.benchmark import run_all_benchmarks


def main() -> None:
    parser = argparse.ArgumentParser(description="Run B2B-TaintRollbackBench suites.")
    parser.add_argument(
        "--skip-live-llm",
        action="store_true",
        help="Run deterministic and PostgreSQL RLS suites only without external API calls.",
    )
    parser.add_argument(
        "--output-dir",
        default="results",
        help="Directory where JSON and Markdown reports are written.",
    )
    args = parser.parse_args()

    results = run_all_benchmarks(
        include_live_llm=not args.skip_live_llm,
        output_dir=args.output_dir,
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
