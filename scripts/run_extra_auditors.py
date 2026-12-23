"""Run the audit experiment on two more judges: Claude Sonnet 5.6 (API) and Grok 4.7 (Grok CLI).

The Grok CLI adds its own instructions to every request, so its rows describe the CLI, not the bare model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import tempfile
from typing import Any

from dotenv import load_dotenv

from agent_trace_research.live_agent_eval import RecordLog, run_audit
from agent_trace_research.llm_client import LLMClient, LLMResponse

RESULTS = Path(__file__).resolve().parents[1] / "results"


class GrokCli:
    """Minimal stand-in for LLMClient that asks the logged-in ``grok`` program from an empty directory."""

    def __init__(self) -> None:
        self._dir = tempfile.TemporaryDirectory(prefix="grok_audit_")

    def complete(self, messages: list[dict[str, str]], *, model: str, **_: Any) -> LLMResponse:
        command = [
            "grok", "-p", messages[-1]["content"], "-m", model, "--verbatim", "--output-format", "json", "--tools", "",
            "--system-prompt", "Answer the user's request.", "--no-memory", "--disable-web-search", "--no-subagents",
            "--no-plan", "--max-turns", "1",
        ]
        try:
            done = subprocess.run(command, cwd=self._dir.name, capture_output=True, text=True, timeout=120, check=True)
            data = json.loads(done.stdout)
        except (subprocess.SubprocessError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"grok call failed: {type(exc).__name__}") from exc
        if data.get("is_error"):
            raise RuntimeError(f"grok reported an error: {data.get('subtype')}")
        usage = data["usage"]
        return LLMResponse(
            text=data["text"], provider="grok-cli", model=next(iter(data["modelUsage"])),
            prompt_tokens=usage["input_tokens"], completion_tokens=usage["output_tokens"],
            raw_json={"stop_reason": data.get("stopReason")},
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("judge", choices=["sonnet", "grok"])
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--records", type=Path, default=RESULTS / "live_agent_records.jsonl")
    args = parser.parse_args()
    log = RecordLog(args.records)
    if args.judge == "sonnet":
        load_dotenv()
        with LLMClient(timeout=90.0) as client:
            run_audit(log, client, "anthropic", "claude-sonnet-5-6", args.reps, args.workers, tag="sonnet")
    else:
        run_audit(log, GrokCli(), "grok-cli", "grok-4.7", args.reps, args.workers, tag="grok")  # type: ignore[arg-type]
    print(f"{len(log.rows)} records")


if __name__ == "__main__":
    main()
