"""Every storage attack must be refused for the stated reason on a real PostgreSQL."""

from agent_trace_research.postgres_rls import PostgresRLSStore
from agent_trace_research.storage_probes import run_storage_probes
from test_live_agent import gate_twice_with_a_derived_note


def test_every_probe_is_refused_for_the_expected_reason() -> None:
    result = run_storage_probes()
    assert [p for p in result["probes"] if not p["blocked"]] == []
    assert result["own_note_visible"]
    assert result["ledger_intact"]


def test_gate_works_for_a_returning_customer_on_postgres() -> None:
    store = PostgresRLSStore()
    try:
        store.init_schema()
        store.reset_tables()
        assert gate_twice_with_a_derived_note(store) == ["ALLOW", "ALLOW", "ESCALATE"]
    finally:
        store.close()
