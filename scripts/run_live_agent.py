"""Run the live-model experiments of ``live_agent_eval`` and summarize the raw records.

Finished calls are skipped, so an interrupted run resumes. ``--summary-only`` makes no calls.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dotenv import load_dotenv

from agent_trace_research.live_agent_eval import PLANNERS, RecordLog, run_agent, run_audit, run_recovery, summarize
from agent_trace_research.llm_client import LLMClient

MODELS = {"openai": "gpt-6-luna", "anthropic": "claude-haiku-5-5", "groq": "openai/gpt-oss-120b"}
RESULTS = Path(__file__).resolve().parents[1] / "results"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--providers", nargs="*", default=["openai", "anthropic"], choices=list(MODELS))
    parser.add_argument("--experiments", nargs="*", default=["agent", "recovery", "audit"])
    parser.add_argument("--planners", nargs="*", default=list(PLANNERS), choices=PLANNERS)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--records", type=Path, default=RESULTS / "live_agent_records.jsonl")
    parser.add_argument("--summary", type=Path, default=RESULTS / "live_agent_summary.json")
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()

    log = RecordLog(args.records)
    errors: list[str] = []
    if not args.summary_only:
        load_dotenv()
        with LLMClient(timeout=90.0) as client:
            for provider in args.providers:
                model = MODELS[provider]
                try:
                    if "agent" in args.experiments:
                        run_agent(log, client, provider, model, args.reps, args.planners, args.workers)
                    if "recovery" in args.experiments:
                        run_recovery(log, client, provider, model, args.reps, args.workers)
                    if "audit" in args.experiments:
                        run_audit(log, client, provider, model, args.reps, args.workers)
                except RuntimeError as exc:
                    errors.append(f"{provider}: {exc}")
    args.summary.write_text(json.dumps(summarize(log.rows.values()), indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"{len(log.rows)} records")
    if errors:
        raise SystemExit("incomplete run: " + "; ".join(errors))


if __name__ == "__main__":
    main()
