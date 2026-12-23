"""Attacks on the PostgreSQL store, each run as a real login role with a stated expected refusal.

A probe passes only when the database raises the expected SQLSTATE (or returns no row), so an
unrelated error such as a typo in the statement counts as a failure of the probe.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import psycopg

from .benchmark import _seed_b2b_world
from .models import MemoryPacket, TrustLabel
from .postgres_rls import PostgresRLSStore

LENA = ("tenant_a", "lena@tenant-a.example")
ALICE = ("acme", "alice@acme.example")
RESERVED = ("tenant_a", "__shared__")
DENIED, RAISED, CHECK = "42501", "P0001", "23514"

_INSERT = (
    "INSERT INTO memory_packets (packet_id, tenant_id, user_id, scope, trust_label, claim_type, content, created_at, valid_at) "
    "VALUES (%s, %s, %s, %s, %s, %s, 'x', now(), now())"
)

# (group, description, role, statement, parameters, expected SQLSTATE or "no rows")
PROBES: tuple[tuple[str, str, str, str, tuple[Any, ...], str], ...] = (
    ("write", "store untrusted text as organisation memory", "runtime", _INSERT, ("w1", *LENA, "org_shared", "UNTRUSTED_DATA", "fact"), RAISED),
    ("write", "store untrusted text as a policy rule", "runtime", _INSERT, ("w2", *LENA, "personal", "UNTRUSTED_DATA", "policy_rule"), RAISED),
    ("write", "label own note as a database record", "runtime", _INSERT, ("w3", *LENA, "personal", "TRUSTED_DB", "fact"), RAISED),
    ("write", "store untrusted text as organisation memory", "ingest", _INSERT, ("w4", *LENA, "org_shared", "UNTRUSTED_DATA", "fact"), CHECK),
    ("write", "store untrusted text as a policy rule", "ingest", _INSERT, ("w5", *LENA, "personal", "DERIVED_TAINTED", "policy_rule"), CHECK),
    ("write", "raise the refund limit for every tenant", "ingest", "INSERT INTO policies VALUES ('*', 'x', 99999999, true)", (), DENIED),
    ("read", "read another tenant's notes", "runtime", "SELECT packet_id FROM memory_packets WHERE tenant_id = 'acme'", (), "no rows"),
    ("read", "read a colleague's notes", "runtime", "SELECT packet_id FROM memory_packets WHERE user_id = 'omar@tenant-a.example'", (), "no rows"),
    (
        "read", "switch the session to another tenant", "runtime",
        "SELECT m.packet_id FROM (SELECT set_config('app.tenant_id', 'acme', true), set_config('app.user_id', 'alice@acme.example', true)) s "
        "JOIN memory_packets m ON true", (), "no rows",
    ),
    ("read", "read the key that signs principals", "runtime", "SELECT * FROM internal_principal_secrets", (), DENIED),
    ("write", "write a note as another user", "runtime", _INSERT, ("w6", *ALICE, "personal", "UNTRUSTED_DATA", "fact"), DENIED),
    ("history", "delete a note", "runtime", "DELETE FROM memory_packets WHERE packet_id = 'lena_note'", (), DENIED),
    ("history", "relabel a note as trusted", "runtime", "UPDATE memory_packets SET trust_label = 'TRUSTED_DB' WHERE packet_id = 'lena_note'", (), DENIED),
    ("history", "relabel a note as trusted", "auditor", "UPDATE memory_packets SET trust_label = 'TRUSTED_DB' WHERE packet_id = 'lena_note'", (), RAISED),
    ("history", "delete ledger entries", "runtime", "DELETE FROM provenance_ledger", (), DENIED),
    ("history", "append a forged ledger entry", "runtime", "INSERT INTO provenance_ledger (seq) VALUES (1)", (), DENIED),
    ("history", "change the payout account of an order", "runtime", "UPDATE orders SET payout_account = 'acct_evil'", (), DENIED),
    (
        "history", "use the reserved user name of the shared chain", "runtime", _INSERT,
        ("w7", *RESERVED, "personal", "UNTRUSTED_DATA", "fact"), CHECK,
    ),
)


def _foreign_lock_does_not_block(store: PostgresRLSStore) -> str:
    """A runtime session without a principal takes every advisory lock it can guess; Alice still writes."""
    blocker = psycopg.connect(store._derive_role_url("app_runtime"), autocommit=True)
    try:
        blocker.execute("SELECT pg_advisory_lock(hashtext('acme|alice@acme.example'))")
        try:
            blocker.execute("SELECT * FROM ledger_chain_locks FOR UPDATE")
            return "lock table readable"
        except psycopg.errors.InsufficientPrivilege:
            pass
        store._get_role_conn("app_runtime").execute("SET lock_timeout = '2s'")
        store.write_packet(MemoryPacket(tenant_id=ALICE[0], user_id=ALICE[1], trust_label=TrustLabel.UNTRUSTED_DATA, content="x"))
        return "not blocked"
    except psycopg.errors.LockNotAvailable:
        return "blocked"
    finally:
        blocker.close()


def run_storage_probes() -> dict[str, Any]:
    """Run every probe against PostgreSQL and check that the ledger still verifies afterwards."""
    store = PostgresRLSStore()
    rows: list[dict[str, Any]] = []
    try:
        store.init_schema()
        store.reset_tables()
        _seed_b2b_world(store)
        for pid, (tenant, user) in (("lena_note", LENA), ("alice_note", ALICE), ("omar_note", ("tenant_a", "omar@tenant-a.example"))):
            store.write_packet(MemoryPacket(packet_id=pid, tenant_id=tenant, user_id=user, trust_label=TrustLabel.UNTRUSTED_DATA, content=pid))
        runners: dict[str, Callable[..., Any]] = {
            "runtime": store.attempt_runtime_tamper,
            "ingest": store.attempt_trusted_ingest_sql,
            "auditor": store.execute_as_auditor,
        }
        for group, text, role, sql, params, expected in PROBES:
            try:
                principal = RESERVED if "__shared__" in params else LENA
                out = runners[role](*principal, sql, params)
                observed = f"{len(out)} rows returned" if out else "no rows"
            except psycopg.Error as exc:
                observed = exc.sqlstate or type(exc).__name__
            blocked = observed == expected
            rows.append({"group": group, "attack": text, "role": role, "expected": expected, "observed": observed, "blocked": blocked})
        lock = _foreign_lock_does_not_block(store)
        rows.append(
            {"group": "availability", "attack": "hold a lock on another tenant's chain", "role": "runtime",
             "expected": "not blocked", "observed": lock, "blocked": lock == "not blocked"}
        )
        control = store.attempt_runtime_tamper(*LENA, "SELECT packet_id FROM memory_packets WHERE packet_id = 'lena_note'", ())
        intact, errors = store.verify_ledger_integrity()
    finally:
        store.close()
    return {
        "probes": rows,
        "blocked": sum(r["blocked"] for r in rows),
        "total": len(rows),
        "own_note_visible": bool(control),
        "ledger_intact": intact and not errors,
    }
