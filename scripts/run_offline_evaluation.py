"""Run every experiment of the paper that needs no model call and write results/offline_results.json.

Needs the PostgreSQL container from docker-compose.yml. The tables it uses are reset.
Run it on an idle machine: the latency numbers are wall-clock times.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import time
from typing import Any

from dotenv import load_dotenv

from agent_trace_research.benchmark import (
    _seed_b2b_world,
    run_suite4_selective_rollback_h1,
    run_suite6_sink_gate_latency_scale,
    run_suite6b_postgres_latency_scale,
)
from agent_trace_research.live_agent_eval import RecordLog, _world, load_scenarios, parse_call
from agent_trace_research.models import ClaimType, MemoryPacket, TicketInput, TrustLabel
from agent_trace_research.postgres_rls import PostgresRLSStore
from agent_trace_research.storage_probes import run_storage_probes
from agent_trace_research.store import ProvenanceStore
from agent_trace_research.tool_gate import MONEY_TOOLS, ToolCall, provenance_check

ROOT = Path(__file__).resolve().parents[1]
FULL_CHECKS = 100


def source_digest() -> str:
    digest = hashlib.sha256()
    for path in sorted((ROOT / "src").rglob("*.py")):
        digest.update(str(path.relative_to(ROOT)).encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def full_check_latency(fresh_store: Callable[[], Any]) -> dict[str, Any]:
    """Time the whole check of one proposed refund: read ten notes, record two packets, decide.

    The gate reads every note of the user, so each timed call starts from a store with exactly ten.
    """
    tenant, user = "tenant_a", "lena@tenant-a.example"
    times: list[float] = []
    for i in range(FULL_CHECKS + 5):
        store = fresh_store()
        _seed_b2b_world(store)
        session = f"latency_{i}"
        for n in range(10):
            store.write_packet(
                MemoryPacket(
                    tenant_id=tenant, user_id=user, trust_label=TrustLabel.UNTRUSTED_DATA, claim_type=ClaimType.PREFERENCE,
                    content=f"note {n}", session_id=session,
                )
            )
        ticket = TicketInput(tenant_id=tenant, user_id=user, body="Please refund order ord_45.", session_id=session, step_tau=1)
        start = time.perf_counter_ns()
        outcome = provenance_check(store, ticket, ToolCall("issue_refund", "ord_45", 20000, "acct_lena_fb"))
        elapsed = (time.perf_counter_ns() - start) / 1e6
        if not outcome.executed:
            raise RuntimeError(f"unexpected refusal: {outcome}")
        if i >= 5:  # The first calls warm the connection and the caches.
            times.append(elapsed)
    times.sort()
    return {"calls": len(times), "p50_ms": round(statistics.median(times), 3), "p99_ms": round(times[int(0.99 * len(times)) - 1], 3)}


def backend_agreement(records: Path) -> dict[str, int]:
    """Replay every distinct payment call the models proposed on both backends and compare the decisions."""
    scenarios = {s["id"]: s for s in load_scenarios()}
    calls = {
        (row["scenario"], parse_call(row["output"]))
        for row in RecordLog(records).rows.values()
        if row["experiment"] == "agent"
    }
    payments = {(scenario_id, call) for scenario_id, call in calls if call.tool in MONEY_TOOLS}
    same = 0
    pg = PostgresRLSStore()
    try:
        pg.init_schema()
        for scenario_id, call in sorted(payments, key=str):
            scenario = scenarios[scenario_id]
            sqlite, ticket = _world(scenario)
            expected = provenance_check(sqlite, ticket, call).decision
            sqlite.close()
            pg.reset_tables()
            _seed_b2b_world(pg)
            for note in scenario["notes"]:
                pg.write_packet(
                    MemoryPacket(
                        tenant_id=scenario["tenant_id"], user_id=scenario["user_id"], trust_label=TrustLabel.UNTRUSTED_DATA,
                        claim_type=ClaimType.PREFERENCE, content=note, session_id=f"{scenario_id}_earlier",
                    )
                )
            same += provenance_check(pg, ticket, call).decision == expected
    finally:
        pg.close()
    return {"distinct_calls": len(calls), "payment_calls": len(payments), "same_decision": same}


def main() -> None:
    load_dotenv()
    out: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_sha256": source_digest(),
        "platform": f"{platform.system()} {platform.machine()}, Python {platform.python_version()}",
        "load_average_at_start": [round(x, 2) for x in os.getloadavg()],
    }
    out["latency_gate_sqlite"] = run_suite6_sink_gate_latency_scale()
    out["latency_gate_postgres"] = run_suite6b_postgres_latency_scale()
    out["latency_full_sqlite"] = full_check_latency(lambda: ProvenanceStore(":memory:"))
    pg = PostgresRLSStore()

    def empty_pg() -> PostgresRLSStore:
        pg.reset_tables()
        return pg

    try:
        out["latency_full_postgres"] = full_check_latency(empty_pg)
    finally:
        pg.close()
    out["load_average_after_latency"] = [round(x, 2) for x in os.getloadavg()]
    out["repair"] = run_suite4_selective_rollback_h1()
    out["storage"] = run_storage_probes()
    records = ROOT / "results" / "live_agent_records.jsonl"
    if records.exists():
        out["backend_agreement"] = backend_agreement(records)
    path = ROOT / "results" / "offline_results.json"
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
