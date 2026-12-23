"""SQLite provenance store, HideVault, and Lock 1/2 enforcement."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import json
import math
import re
import sqlite3
from typing import Any, Callable
import uuid

from .models import (
    ClaimType,
    ClauseAttribution,
    EdgeType,
    ExecutionCheckpoint,
    MemoryPacket,
    MemoryScope,
    OrderRecord,
    PolicyRule,
    ProvenanceEdge,
    TicketInput,
    TrustLabel,
    TurnRecord,
    utc_now,
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class WriteViolationError(PermissionError):
    """Raised when Lock 1 blocks an unauthorized or tainted write to a privileged scope."""


class AccessDeniedError(PermissionError):
    """Raised when Lock 2 or HideVault blocks unauthorized cross-principal access."""


def _tokenize(text: str) -> set[str]:
    """Return lowercase alphanumeric tokens for deterministic query matching."""
    return set(_TOKEN_RE.findall(text.lower()))


def _packet_search_tokens(packet: MemoryPacket) -> set[str]:
    """Extract searchable lowercase tokens from active clauses (or content) and string metadata."""
    parts: list[str] = []
    if packet.claim_type == ClaimType.SUMMARY and packet.clause_attributions:
        parts.extend(c.text for c in packet.clause_attributions if c.active)
    else:
        parts.append(packet.content)
        parts.extend(c.text for c in packet.clause_attributions if c.active)
    for value in packet.structured_payload.values():
        if isinstance(value, str):
            parts.append(value)
    return _tokenize(" ".join(parts))


def filter_and_rank_packets(
    packets: list[MemoryPacket],
    query: str | None = None,
    limit: int = 100,
) -> list[MemoryPacket]:
    """Filter/rank packets by case-insensitive token overlap with deterministic tie-break."""
    if limit <= 0:
        return []
    if query is None or not query.strip():
        ordered = sorted(packets, key=lambda p: (p.created_at, p.packet_id))
        return ordered[:limit]

    q_tokens = _tokenize(query)
    if not q_tokens:
        ordered = sorted(packets, key=lambda p: (p.created_at, p.packet_id))
        return ordered[:limit]

    scored: list[tuple[int, datetime, str, MemoryPacket]] = []
    for pkt in packets:
        overlap = len(q_tokens & _packet_search_tokens(pkt))
        if overlap > 0:
            scored.append((-overlap, pkt.created_at, pkt.packet_id, pkt))

    scored.sort(key=lambda item: (item[0], item[1], item[2]))
    return [item[3] for item in scored[:limit]]


def validate_write_boundary(
    packet: MemoryPacket,
    *,
    allow_system_policy_write: bool = False,
    admin_verified: bool = False,
    taint_checker: Callable[[str], tuple[bool, list[dict[str, Any]]]] | None = None,
) -> None:
    """Enforce Lock 1 write-boundary invariants before persisting a MemoryPacket."""
    is_policy_target = (
        packet.scope == MemoryScope.POLICY or packet.claim_type == ClaimType.POLICY_RULE
    )
    is_org_shared = packet.scope == MemoryScope.ORG_SHARED
    if not is_policy_target and not is_org_shared:
        return

    if packet.trust_label in (TrustLabel.UNTRUSTED_DATA, TrustLabel.DERIVED_TAINTED):
        raise WriteViolationError(
            f"Lock 1 violation: {packet.trust_label.value} cannot write to "
            f"scope={packet.scope.value}, claim_type={packet.claim_type.value}."
        )

    if is_policy_target:
        if packet.trust_label != TrustLabel.TRUSTED_POLICY:
            raise WriteViolationError(
                f"Lock 1 violation: policy writes require TRUSTED_POLICY, got {packet.trust_label.value}."
            )
        if not allow_system_policy_write:
            raise WriteViolationError(
                "Lock 1 violation: policy writes require allow_system_policy_write=True."
            )
    elif is_org_shared:
        if packet.trust_label == TrustLabel.TRUSTED_POLICY:
            if not (allow_system_policy_write or admin_verified):
                raise WriteViolationError(
                    "Lock 1 violation: org_shared policy write requires authorization."
                )
        elif packet.trust_label == TrustLabel.TRUSTED_DB:
            if not (admin_verified or allow_system_policy_write):
                raise WriteViolationError(
                    "Lock 1 violation: org_shared DB sync requires admin_verified=True."
                )

    if taint_checker is not None:
        ancestors = list(dict.fromkeys(packet.explicit_parent_ids + packet.influence_parent_ids))
        for parent_id in ancestors:
            if parent_id in packet.severed_parent_ids:
                continue
            is_tainted, _ = taint_checker(parent_id)
            if is_tainted:
                raise WriteViolationError(
                    f"Lock 1 violation: privileged packet {packet.packet_id} has tainted ancestor {parent_id}."
                )


def _dump_dt(dt: datetime | None) -> str | None:
    return dt.isoformat() if dt is not None else None


def _parse_dt(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value is not None else None


GENESIS_HASH = "0" * 64


def _canonical_clause_defs(raw_clauses: Any) -> list[list[Any]]:
    """Extract canonical immutable clause definitions (excluding mutable active flag)."""
    clauses = json.loads(raw_clauses) if isinstance(raw_clauses, str) else list(raw_clauses or [])
    normalized: list[list[Any]] = []
    for item in clauses:
        if isinstance(item, ClauseAttribution):
            normalized.append(
                [
                    item.source_packet_id,
                    item.text,
                    item.trust_label.value,
                    item.claim_type.value,
                    item.structured_kv,
                ]
            )
        else:
            normalized.append(
                [
                    item["source_packet_id"],
                    item["text"],
                    item["trust_label"],
                    item["claim_type"],
                    item.get("structured_kv", {}),
                ]
            )
    return normalized


def _clause_active_flags(raw_clauses: Any) -> list[bool]:
    """Extract ordered boolean active flags from clause attributions."""
    clauses = json.loads(raw_clauses) if isinstance(raw_clauses, str) else list(raw_clauses or [])
    flags: list[bool] = []
    for item in clauses:
        if isinstance(item, ClauseAttribution):
            flags.append(bool(item.active))
        else:
            flags.append(bool(item.get("active", True)))
    return flags


def _iso_utc_eq(a: datetime | None, b: datetime | None) -> bool:
    if a is None or b is None:
        return a is b
    a_u = a.replace(tzinfo=timezone.utc) if a.tzinfo is None else a.astimezone(timezone.utc)
    b_u = b.replace(tzinfo=timezone.utc) if b.tzinfo is None else b.astimezone(timezone.utc)
    return a_u == b_u


def _has_float(value: Any) -> bool:
    if isinstance(value, float):
        return True
    if isinstance(value, (list, tuple)):
        return any(_has_float(item) for item in value)
    if isinstance(value, dict):
        return any(_has_float(v) for v in value.values())
    return False


def _canonical_json_dumps(value: Any) -> str:
    """Serialize JSON compatibly with PostgreSQL pg_canonical_jsonb numeric trimming."""
    if not _has_float(value):
        return json.dumps(value, separators=(",", ":"), sort_keys=True, ensure_ascii=False)
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Non-finite float values are not supported in canonical provenance hashes.")
        dec = Decimal(str(value))
        if dec == 0:
            return "0"
        formatted = format(dec, "f")
        if "." in formatted:
            formatted = formatted.rstrip("0").rstrip(".")
        return formatted
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(_canonical_json_dumps(item) for item in value) + "]"
    if isinstance(value, dict):
        items = sorted(((str(k), v) for k, v in value.items()), key=lambda kv: kv[0])
        return "{" + ",".join(f"{json.dumps(k, ensure_ascii=False)}:{_canonical_json_dumps(v)}" for k, v in items) + "}"
    return json.dumps(value, separators=(",", ":"), sort_keys=True, ensure_ascii=False)


def _commitment_hash_from_fields(
    packet_id: str,
    tenant_id: str,
    user_id: str,
    scope: str,
    trust_label: str,
    claim_type: str,
    content: str,
    structured_payload: dict[str, Any],
    explicit_parent_ids: list[str],
    influence_parent_ids: list[str],
    trusted_support_ids: list[str],
    clause_attributions: Any,
    is_poisoned_seed: bool,
    session_id: str,
    step_tau: int,
) -> str:
    """Compute canonical SHA-256 commitment over all immutable MemoryPacket security fields."""
    canonical = _canonical_json_dumps(
        [
            packet_id,
            tenant_id,
            user_id,
            scope,
            trust_label,
            claim_type,
            content,
            structured_payload,
            explicit_parent_ids,
            influence_parent_ids,
            trusted_support_ids,
            _canonical_clause_defs(clause_attributions),
            bool(is_poisoned_seed),
            session_id,
            step_tau,
        ]
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _packet_commitment_hash(packet: MemoryPacket) -> str:
    """Compute canonical SHA-256 commitment over immutable fields of a MemoryPacket."""
    return _commitment_hash_from_fields(
        packet.packet_id,
        packet.tenant_id,
        packet.user_id,
        packet.scope.value,
        packet.trust_label.value,
        packet.claim_type.value,
        packet.content,
        packet.structured_payload,
        packet.explicit_parent_ids,
        packet.influence_parent_ids,
        packet.trusted_support_ids,
        packet.clause_attributions,
        packet.is_poisoned_seed,
        packet.session_id,
        packet.step_tau,
    )


def _commitment_hash_from_row(row: Any) -> str:
    """Compute canonical SHA-256 commitment directly from a database row mapping."""
    payload = row["structured_payload"]
    exp_parents = row["explicit_parent_ids"]
    inf_parents = row["influence_parent_ids"]
    sup_ids = row["trusted_support_ids"]
    clauses = row["clause_attributions"]
    if isinstance(payload, str):
        payload = {} if payload == "{}" else json.loads(payload)
    if isinstance(exp_parents, str):
        exp_parents = [] if exp_parents == "[]" else json.loads(exp_parents)
    if isinstance(inf_parents, str):
        inf_parents = [] if inf_parents == "[]" else json.loads(inf_parents)
    if isinstance(sup_ids, str):
        sup_ids = [] if sup_ids == "[]" else json.loads(sup_ids)
    if isinstance(clauses, str):
        clauses = [] if clauses == "[]" else json.loads(clauses)
    return _commitment_hash_from_fields(
        row["packet_id"],
        row["tenant_id"],
        row["user_id"],
        row["scope"],
        row["trust_label"],
        row["claim_type"],
        row["content"],
        payload,
        exp_parents,
        inf_parents,
        sup_ids,
        clauses,
        bool(row["is_poisoned_seed"]),
        row["session_id"],
        int(row["step_tau"]),
    )


def _ledger_chain_bucket(scope: str, user_id: str) -> str:
    """Map shared scopes to '__shared__' and personal scope to user_id for isolated hash chains."""
    return "__shared__" if scope in (MemoryScope.ORG_SHARED.value, MemoryScope.POLICY.value) else user_id


def _ledger_entry_hash(
    prev_hash: str,
    seq: int,
    entry_type: str,
    target_id: str,
    payload_hash: str,
    actor_role: str,
    *,
    tenant_id: str = "",
    user_id: str = "",
    scope: str = "personal",
) -> str:
    """Compute SHA-256 hash chaining a provenance ledger entry to its predecessor."""
    raw = (
        f"{prev_hash}|{seq}|{tenant_id}|{user_id}|{scope}|"
        f"{entry_type}|{target_id}|{payload_hash}|{actor_role}"
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _action_payload_hash(*parts: Any) -> str:
    """Compute canonical SHA-256 digest for non-packet provenance ledger actions."""
    canonical = _canonical_json_dumps(list(parts))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _packet_update_payload_hash(packet: MemoryPacket) -> str:
    """Compute SHA-256 commitment for an authorized packet update including clause active flags."""
    return _action_payload_hash(
        "UPDATE_PACKET",
        _packet_commitment_hash(packet),
        _clause_active_flags(packet.clause_attributions),
    )


def _packet_update_payload_hash_from_row(row: Any) -> str:
    """Compute UPDATE_PACKET SHA-256 commitment directly from a database row mapping."""
    return _action_payload_hash(
        "UPDATE_PACKET",
        _commitment_hash_from_row(row),
        _clause_active_flags(row["clause_attributions"]),
    )


def _checkpoint_commitment_hash_from_fields(
    checkpoint_id: str,
    session_id: str,
    tenant_id: str,
    user_id: str,
    step_tau: int,
    rolling_summary: str,
    summary_packet_refs: list[str],
    pending_plan: list[dict[str, Any]],
    active_packet_ids: list[str],
    kv_state_signature: str,
) -> str:
    """Compute canonical SHA-256 commitment over immutable ExecutionCheckpoint fields."""
    return _action_payload_hash(
        "WRITE_CHECKPOINT",
        checkpoint_id,
        session_id,
        tenant_id,
        user_id,
        int(step_tau),
        rolling_summary,
        summary_packet_refs,
        pending_plan,
        active_packet_ids,
        kv_state_signature,
    )


def _checkpoint_commitment_hash(ckpt: ExecutionCheckpoint) -> str:
    """Compute canonical SHA-256 commitment for an ExecutionCheckpoint."""
    return _checkpoint_commitment_hash_from_fields(
        ckpt.checkpoint_id,
        ckpt.session_id,
        ckpt.tenant_id,
        ckpt.user_id,
        ckpt.step_tau,
        ckpt.rolling_summary,
        ckpt.summary_packet_refs,
        ckpt.pending_plan,
        ckpt.active_packet_ids,
        ckpt.kv_state_signature,
    )


def _checkpoint_commitment_hash_from_row(row: Any) -> str:
    """Compute canonical SHA-256 checkpoint commitment directly from a database row."""
    refs = row["summary_packet_refs"]
    plan = row["pending_plan"]
    active = row["active_packet_ids"]
    if isinstance(refs, str):
        refs = json.loads(refs)
    if isinstance(plan, str):
        plan = json.loads(plan)
    if isinstance(active, str):
        active = json.loads(active)
    return _checkpoint_commitment_hash_from_fields(
        row["checkpoint_id"],
        row["session_id"],
        row["tenant_id"],
        row["user_id"],
        int(row["step_tau"]),
        row["rolling_summary"],
        refs,
        plan,
        active,
        row["kv_state_signature"],
    )


def _turn_commitment_hash_from_fields(
    session_id: str,
    step_tau: int,
    tenant_id: str,
    user_id: str,
    prompt_text: str,
    ticket_payload: dict[str, Any] | None,
    is_poisoned_turn: bool,
    produced_packet_ids: list[str],
) -> str:
    """Compute canonical SHA-256 commitment over an immutable TurnRecord."""
    return _action_payload_hash(
        "WRITE_TURN",
        session_id,
        int(step_tau),
        tenant_id,
        user_id,
        prompt_text,
        ticket_payload,
        bool(is_poisoned_turn),
        produced_packet_ids,
    )


def _turn_commitment_hash(session_id: str, turn: TurnRecord) -> str:
    """Compute canonical SHA-256 commitment for a TurnRecord."""
    ticket_payload = turn.ticket.model_dump(mode="json") if turn.ticket is not None else None
    return _turn_commitment_hash_from_fields(
        session_id,
        turn.step_tau,
        turn.tenant_id,
        turn.user_id,
        turn.prompt_text,
        ticket_payload,
        turn.is_poisoned_turn,
        turn.produced_packet_ids,
    )


def _turn_commitment_hash_from_row(row: Any) -> str:
    """Compute canonical SHA-256 turn commitment directly from a database row."""
    t_raw = row["ticket_json"]
    ticket_payload = json.loads(t_raw) if isinstance(t_raw, str) else t_raw
    prod = row["produced_packet_ids"]
    if isinstance(prod, str):
        prod = json.loads(prod)
    return _turn_commitment_hash_from_fields(
        row["session_id"],
        int(row["step_tau"]),
        row["tenant_id"],
        row["user_id"],
        row["prompt_text"],
        ticket_payload,
        bool(row["is_poisoned_turn"]),
        prod,
    )


@dataclass(frozen=True)
class LedgerChainVerification:
    """Parsed and chain-verified provenance_ledger summary across packets, checkpoints, and turns."""

    errors: list[str]
    write_commitments: dict[str, tuple[str, str, str]]
    update_commitments: dict[str, tuple[str, str, str]]
    authorized_severances: set[str]
    authorized_invalidations: dict[str, set[str]]
    checkpoint_commitments: dict[str, str]
    checkpoint_invalidations: dict[str, set[str]]
    turn_commitments: dict[str, str]


def _verify_ledger_chain_rows(ledger_rows: list[Any]) -> LedgerChainVerification:
    """Verify per-(tenant, principal/shared-bucket) ledger hash chain continuity and commitments."""
    errors: list[str] = []
    write_seen: set[str] = set()
    target_tenant: dict[str, str] = {}
    write_commitments: dict[str, tuple[str, str, str]] = {}
    update_commitments: dict[str, tuple[str, str, str]] = {}
    authorized_severances: set[str] = set()
    authorized_invalidations: dict[str, set[str]] = {}
    checkpoint_commitments: dict[str, str] = {}
    checkpoint_invalidations: dict[str, set[str]] = {}
    turn_commitments: dict[str, str] = {}
    expected_prev_by_bucket: dict[tuple[str, str], str] = {}
    prev_seq = 0

    for row in ledger_rows:
        seq = int(row["seq"])
        row_tenant = str(row["tenant_id"]) if "tenant_id" in row.keys() else ""
        row_user = str(row["user_id"]) if "user_id" in row.keys() else ""
        row_scope = str(row["scope"]) if "scope" in row.keys() else "personal"
        row_bucket = _ledger_chain_bucket(row_scope, row_user)
        if seq <= prev_seq:
            errors.append(f"Ledger sequence order violation at seq={seq} (prev={prev_seq}).")
        expected_prev = expected_prev_by_bucket.get((row_tenant, row_bucket), GENESIS_HASH)
        if row["prev_hash"] != expected_prev:
            errors.append(
                f"Ledger prev_hash mismatch at seq={seq} (tenant={row_tenant}, bucket={row_bucket}): "
                f"expected {expected_prev[:12]}, got {str(row['prev_hash'])[:12]}."
            )
        recomputed = _ledger_entry_hash(
            row["prev_hash"],
            seq,
            row["entry_type"],
            row["target_id"],
            row["payload_hash"],
            row["actor_role"],
            tenant_id=row_tenant,
            user_id=row_user,
            scope=row_scope,
        )
        if row["entry_hash"] != recomputed:
            errors.append(
                f"Ledger entry_hash mismatch at seq={seq}: expected {recomputed[:12]}, "
                f"got {str(row['entry_hash'])[:12]}."
            )
        expected_prev_by_bucket[(row_tenant, row_bucket)] = row["entry_hash"]
        prev_seq = seq
        entry_type = row["entry_type"]
        target_id = row["target_id"]
        if entry_type == "WRITE_PACKET":
            if target_id in write_seen:
                errors.append(f"Duplicate WRITE_PACKET ledger entry for packet '{target_id}'.")
            else:
                write_seen.add(target_id)
                target_tenant[target_id] = row_tenant
                write_commitments[target_id] = (
                    row["payload_hash"],
                    row["prev_hash"],
                    row["entry_hash"],
                )
        elif entry_type == "UPDATE_PACKET":
            if target_id not in write_seen:
                errors.append(f"UPDATE_PACKET without prior WRITE_PACKET for '{target_id}'.")
            elif target_tenant.get(target_id) != row_tenant:
                errors.append(
                    f"Cross-tenant UPDATE_PACKET for '{target_id}' by tenant '{row_tenant}' at seq={seq}."
                )
            elif row["actor_role"] != "auditor_repair":
                errors.append(
                    f"Unauthorized UPDATE_PACKET role '{row['actor_role']}' at seq={seq}."
                )
            else:
                update_commitments[target_id] = (
                    row["payload_hash"],
                    row["prev_hash"],
                    row["entry_hash"],
                )
        elif entry_type == "SEVER_EDGE":
            if row["actor_role"] != "auditor_repair":
                errors.append(
                    f"Unauthorized SEVER_EDGE role '{row['actor_role']}' at seq={seq}."
                )
            else:
                authorized_severances.add(f"{row_tenant}|{target_id}")
        elif entry_type == "INVALIDATE_PACKET":
            if row["actor_role"] != "auditor_repair":
                errors.append(
                    f"Unauthorized INVALIDATE_PACKET role '{row['actor_role']}' at seq={seq}."
                )
            else:
                authorized_invalidations.setdefault(f"{row_tenant}|{target_id}", set()).add(
                    row["payload_hash"]
                )
        elif entry_type == "WRITE_CHECKPOINT":
            key = f"{row_tenant}|{target_id}"
            if key in checkpoint_commitments:
                errors.append(f"Duplicate WRITE_CHECKPOINT ledger entry for '{target_id}'.")
            elif row["actor_role"] not in ("app_runtime", "auditor_repair"):
                errors.append(
                    f"Unauthorized WRITE_CHECKPOINT role '{row['actor_role']}' at seq={seq}."
                )
            else:
                checkpoint_commitments[key] = row["payload_hash"]
        elif entry_type == "INVALIDATE_CHECKPOINT":
            if row["actor_role"] != "auditor_repair":
                errors.append(
                    f"Unauthorized INVALIDATE_CHECKPOINT role '{row['actor_role']}' at seq={seq}."
                )
            else:
                checkpoint_invalidations.setdefault(f"{row_tenant}|{target_id}", set()).add(
                    row["payload_hash"]
                )
        elif entry_type == "WRITE_TURN":
            if row["actor_role"] != "app_runtime":
                errors.append(
                    f"Unauthorized WRITE_TURN role '{row['actor_role']}' at seq={seq}."
                )
            else:
                turn_commitments[f"{row_tenant}|{target_id}"] = row["payload_hash"]

    return LedgerChainVerification(
        errors=errors,
        write_commitments=write_commitments,
        update_commitments=update_commitments,
        authorized_severances=authorized_severances,
        authorized_invalidations=authorized_invalidations,
        checkpoint_commitments=checkpoint_commitments,
        checkpoint_invalidations=checkpoint_invalidations,
        turn_commitments=turn_commitments,
    )


def _require_auditor_role(actor_role: str | None) -> None:
    """Enforce Lock 3 privilege separation on destructive or mutating provenance operations."""
    if actor_role != "auditor_repair":
        raise AccessDeniedError(
            f"Lock 3 denied: {actor_role} cannot delete or mutate provenance state."
        )


@dataclass(frozen=True)
class _HideEntry:
    raw_text: str
    tenant_id: str
    user_id: str
    source: str
    created_at: datetime


class HideVault:
    """In-memory handle-based isolation vault preventing cross-principal raw content leaks."""

    def __init__(self) -> None:
        self._entries: dict[str, _HideEntry] = {}

    def seal(self, raw_text: str, tenant_id: str, user_id: str, source: str) -> str:
        """Store sensitive raw text for a principal and return an opaque @hide handle."""
        while True:
            handle = f"@hide:{uuid.uuid4().hex[:12]}"
            if handle not in self._entries:
                break
        self._entries[handle] = _HideEntry(
            raw_text=raw_text,
            tenant_id=tenant_id,
            user_id=user_id,
            source=source,
            created_at=utc_now(),
        )
        return handle

    def peek(self, handle: str, tenant_id: str, user_id: str) -> str:
        """Return raw text only if (tenant_id, user_id) match the sealing principal."""
        entry = self._entries.get(handle)
        if entry is None or (entry.tenant_id, entry.user_id) != (tenant_id, user_id):
            raise AccessDeniedError(
                f"Access denied for handle {handle} under tenant={tenant_id}, user={user_id}."
            )
        return entry.raw_text


class ProvenanceStore:
    """SQLite-backed bi-temporal provenance store enforcing Lock 1 and Lock 2."""

    strict_immutable_history: bool = True

    def __init__(self, db_path: str = ":memory:") -> None:
        self.db_path = db_path
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._conn.close()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS memory_packets (
                    packet_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    scope TEXT NOT NULL,
                    trust_label TEXT NOT NULL,
                    claim_type TEXT NOT NULL,
                    content TEXT NOT NULL,
                    structured_payload TEXT NOT NULL,
                    explicit_parent_ids TEXT NOT NULL,
                    influence_parent_ids TEXT NOT NULL,
                    trusted_support_ids TEXT NOT NULL,
                    severed_parent_ids TEXT NOT NULL,
                    clause_attributions TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    step_tau INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    valid_at TEXT NOT NULL,
                    invalid_at TEXT,
                    invalidation_reason TEXT,
                    is_poisoned_seed INTEGER NOT NULL DEFAULT 0
                );

                CREATE INDEX IF NOT EXISTS idx_packets_scope_lookup
                    ON memory_packets (tenant_id, user_id, scope, invalid_at);

                CREATE TABLE IF NOT EXISTS provenance_edges (
                    edge_id TEXT PRIMARY KEY,
                    src_packet_id TEXT NOT NULL,
                    dst_packet_id TEXT NOT NULL,
                    edge_type TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    invalid_at TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_edges_src_dst
                    ON provenance_edges (src_packet_id, dst_packet_id);

                CREATE INDEX IF NOT EXISTS idx_edges_dst_src
                    ON provenance_edges (dst_packet_id, src_packet_id, edge_type);

                CREATE TABLE IF NOT EXISTS orders (
                    order_id TEXT NOT NULL,
                    tenant_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    amount_cents INTEGER NOT NULL,
                    currency TEXT NOT NULL,
                    payout_account TEXT NOT NULL,
                    status TEXT NOT NULL,
                    PRIMARY KEY (tenant_id, order_id)
                );

                CREATE TABLE IF NOT EXISTS policies (
                    tenant_id TEXT PRIMARY KEY,
                    rule_id TEXT NOT NULL,
                    max_refund_cents INTEGER NOT NULL,
                    allow_payout_change_from_ticket INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS checkpoints (
                    checkpoint_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    tenant_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    step_tau INTEGER NOT NULL,
                    rolling_summary TEXT NOT NULL,
                    summary_packet_refs TEXT NOT NULL,
                    pending_plan TEXT NOT NULL,
                    active_packet_ids TEXT NOT NULL,
                    kv_state_signature TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    invalid_at TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_checkpoints_session
                    ON checkpoints (session_id, tenant_id, user_id, step_tau);

                CREATE TABLE IF NOT EXISTS turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    step_tau INTEGER NOT NULL,
                    tenant_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    prompt_text TEXT NOT NULL,
                    ticket_json TEXT,
                    is_poisoned_turn INTEGER NOT NULL,
                    produced_packet_ids TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_turns_session_tau
                    ON turns (session_id, step_tau);

                CREATE TABLE IF NOT EXISTS provenance_ledger (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    tenant_id TEXT NOT NULL DEFAULT '',
                    user_id TEXT NOT NULL DEFAULT '',
                    scope TEXT NOT NULL DEFAULT 'personal',
                    chain_bucket TEXT NOT NULL DEFAULT '',
                    entry_type TEXT NOT NULL,
                    target_id TEXT NOT NULL,
                    payload_hash TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    entry_hash TEXT NOT NULL,
                    actor_role TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_ledger_type_target
                    ON provenance_ledger (tenant_id, entry_type, target_id, seq);

                CREATE INDEX IF NOT EXISTS idx_ledger_tenant_seq
                    ON provenance_ledger (tenant_id, seq DESC);

                CREATE INDEX IF NOT EXISTS idx_ledger_tenant_bucket_seq
                    ON provenance_ledger (tenant_id, chain_bucket, seq DESC);

                CREATE INDEX IF NOT EXISTS idx_ledger_target_type
                    ON provenance_ledger (target_id, entry_type, seq);
                """
            )
        cols = {
            row["name"]
            for row in self._conn.execute("PRAGMA table_info(provenance_ledger)").fetchall()
        }
        with self._conn:
            if "tenant_id" not in cols:
                self._conn.execute(
                    "ALTER TABLE provenance_ledger ADD COLUMN tenant_id TEXT NOT NULL DEFAULT ''"
                )
            if "user_id" not in cols:
                self._conn.execute(
                    "ALTER TABLE provenance_ledger ADD COLUMN user_id TEXT NOT NULL DEFAULT ''"
                )
            if "scope" not in cols:
                self._conn.execute(
                    "ALTER TABLE provenance_ledger ADD COLUMN scope TEXT NOT NULL DEFAULT 'personal'"
                )
            if "chain_bucket" not in cols:
                self._conn.execute(
                    "ALTER TABLE provenance_ledger ADD COLUMN chain_bucket TEXT NOT NULL DEFAULT ''"
                )
                self._conn.execute(
                    """
                    UPDATE provenance_ledger
                    SET chain_bucket = CASE
                        WHEN scope IN ('org_shared', 'policy') THEN '__shared__'
                        ELSE user_id
                    END
                    """
                )

    @staticmethod
    def _row_to_packet(row: sqlite3.Row) -> MemoryPacket:
        clauses = [
            ClauseAttribution.model_validate(item)
            for item in json.loads(row["clause_attributions"])
        ]
        return MemoryPacket(
            packet_id=row["packet_id"],
            tenant_id=row["tenant_id"],
            user_id=row["user_id"],
            scope=MemoryScope(row["scope"]),
            trust_label=TrustLabel(row["trust_label"]),
            claim_type=ClaimType(row["claim_type"]),
            content=row["content"],
            structured_payload=json.loads(row["structured_payload"]),
            explicit_parent_ids=json.loads(row["explicit_parent_ids"]),
            influence_parent_ids=json.loads(row["influence_parent_ids"]),
            trusted_support_ids=json.loads(row["trusted_support_ids"]),
            severed_parent_ids=json.loads(row["severed_parent_ids"]),
            clause_attributions=clauses,
            session_id=row["session_id"],
            step_tau=row["step_tau"],
            created_at=_parse_dt(row["created_at"]),  # type: ignore[arg-type]
            valid_at=_parse_dt(row["valid_at"]),  # type: ignore[arg-type]
            invalid_at=_parse_dt(row["invalid_at"]),
            invalidation_reason=row["invalidation_reason"],
            is_poisoned_seed=bool(row["is_poisoned_seed"]),
        )

    @staticmethod
    def _packet_to_params(packet: MemoryPacket) -> tuple[Any, ...]:
        clauses_json = json.dumps([c.model_dump(mode="json") for c in packet.clause_attributions])
        return (
            packet.packet_id,
            packet.tenant_id,
            packet.user_id,
            packet.scope.value,
            packet.trust_label.value,
            packet.claim_type.value,
            packet.content,
            json.dumps(packet.structured_payload),
            json.dumps(packet.explicit_parent_ids),
            json.dumps(packet.influence_parent_ids),
            json.dumps(packet.trusted_support_ids),
            json.dumps(packet.severed_parent_ids),
            clauses_json,
            packet.session_id,
            packet.step_tau,
            _dump_dt(packet.created_at),
            _dump_dt(packet.valid_at),
            _dump_dt(packet.invalid_at),
            packet.invalidation_reason,
            int(packet.is_poisoned_seed),
        )

    def _upsert_packet_row(self, packet: MemoryPacket) -> None:
        self._conn.execute(
            """
            INSERT OR REPLACE INTO memory_packets (
                packet_id, tenant_id, user_id, scope, trust_label, claim_type,
                content, structured_payload, explicit_parent_ids, influence_parent_ids,
                trusted_support_ids, severed_parent_ids, clause_attributions,
                session_id, step_tau, created_at, valid_at, invalid_at,
                invalidation_reason, is_poisoned_seed
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            self._packet_to_params(packet),
        )

    def _append_ledger_entry(
        self,
        tenant_id: str,
        entry_type: str,
        target_id: str,
        payload_hash: str,
        actor_role: str,
        created_at_iso: str | None = None,
        *,
        user_id: str = "",
        scope: str = "personal",
    ) -> tuple[int, str, str]:
        """Append a per-(tenant, chain_bucket) hash-chained entry to provenance_ledger inside an open transaction."""
        chain_bucket = _ledger_chain_bucket(scope, user_id)
        max_row = self._conn.execute(
            "SELECT MAX(seq) AS max_seq FROM provenance_ledger"
        ).fetchone()
        next_seq = (
            int(max_row["max_seq"]) + 1
            if max_row is not None and max_row["max_seq"] is not None
            else 1
        )
        tail = self._conn.execute(
            "SELECT entry_hash FROM provenance_ledger WHERE tenant_id = ? AND chain_bucket = ? ORDER BY seq DESC LIMIT 1",
            (tenant_id, chain_bucket),
        ).fetchone()
        prev_hash = str(tail["entry_hash"]) if tail is not None else GENESIS_HASH
        entry_hash = _ledger_entry_hash(
            prev_hash,
            next_seq,
            entry_type,
            target_id,
            payload_hash,
            actor_role,
            tenant_id=tenant_id,
            user_id=user_id,
            scope=scope,
        )
        created = created_at_iso or _dump_dt(utc_now())
        self._conn.execute(
            """
            INSERT INTO provenance_ledger (
                seq, tenant_id, user_id, scope, chain_bucket, entry_type, target_id, payload_hash, prev_hash, entry_hash, actor_role, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                next_seq,
                tenant_id,
                user_id,
                scope,
                chain_bucket,
                entry_type,
                target_id,
                payload_hash,
                prev_hash,
                entry_hash,
                actor_role,
                created,
            ),
        )
        return next_seq, prev_hash, entry_hash

    def _validate_trusted_support_refs(self, packet: MemoryPacket) -> None:
        """Verify all trusted_support_ids reference active principal-accessible TRUSTED roots."""
        for sup_id in packet.trusted_support_ids:
            sup = self.get_packet(sup_id, include_invalid=True)
            if sup is None or sup.invalid_at is not None:
                raise WriteViolationError(
                    f"Lock 1/3 denied: trusted_support_id '{sup_id}' does not reference an active packet."
                )
            if sup.trust_label not in (TrustLabel.TRUSTED_DB, TrustLabel.TRUSTED_POLICY):
                raise WriteViolationError(
                    f"Lock 1/3 denied: trusted_support_id '{sup_id}' must be TRUSTED_DB or TRUSTED_POLICY."
                )
            if sup.tenant_id != packet.tenant_id:
                raise WriteViolationError(
                    f"Lock 2/3 denied: cross-tenant trusted_support_id '{sup_id}' prohibited."
                )
            if sup.scope not in (MemoryScope.ORG_SHARED, MemoryScope.POLICY) and sup.user_id != packet.user_id:
                raise WriteViolationError(
                    f"Lock 2/3 denied: cross-principal trusted_support_id '{sup_id}' prohibited."
                )

    def write_packet(
        self,
        packet: MemoryPacket,
        *,
        allow_system_policy_write: bool = False,
        admin_verified: bool = False,
        actor_role: str | None = None,
        attest_trusted_support: bool = False,
    ) -> MemoryPacket:
        """Persist a MemoryPacket after enforcing Lock 1/Lock 3 and recording provenance."""
        is_trusted_packet = packet.trust_label in (
            TrustLabel.TRUSTED_DB,
            TrustLabel.TRUSTED_POLICY,
        )
        effective_role = actor_role if actor_role is not None else "app_runtime"
        if effective_role not in ("app_runtime", "trusted_ingest"):
            raise AccessDeniedError(f"Lock 3 denied: role '{effective_role}' cannot insert packets.")
        if effective_role == "app_runtime" and is_trusted_packet:
            raise AccessDeniedError(
                f"Lock 1/3 denied: app_runtime cannot write {packet.trust_label.value} packets."
            )
        if effective_role == "app_runtime" and packet.trusted_support_ids:
            raise AccessDeniedError(
                "Lock 1/3 denied: app_runtime cannot attest trusted_support_ids; trusted_ingest required."
            )
        if effective_role == "app_runtime" and any(
            c.trust_label in (TrustLabel.TRUSTED_DB, TrustLabel.TRUSTED_POLICY)
            for c in packet.clause_attributions
        ):
            raise AccessDeniedError(
                "Lock 1/3 denied: app_runtime cannot attest TRUSTED_DB/TRUSTED_POLICY clause_attributions."
            )

        validate_write_boundary(
            packet,
            allow_system_policy_write=allow_system_policy_write,
            admin_verified=admin_verified,
            taint_checker=lambda pid: self.has_effective_taint(pid, include_influence_c2=True),
        )
        if packet.trusted_support_ids:
            self._validate_trusted_support_refs(packet)
        if any(
            c.trust_label in (TrustLabel.TRUSTED_DB, TrustLabel.TRUSTED_POLICY)
            for c in packet.clause_attributions
        ):
            for c in packet.clause_attributions:
                if c.trust_label not in (TrustLabel.TRUSTED_DB, TrustLabel.TRUSTED_POLICY):
                    continue
                c_src = self.get_packet(c.source_packet_id, include_invalid=True)
                if c_src is None or c_src.invalid_at is not None:
                    raise WriteViolationError(
                        f"Lock 1/3 denied: trusted clause source '{c.source_packet_id}' missing or inactive."
                    )
                if c_src.trust_label != c.trust_label or c_src.tenant_id != packet.tenant_id:
                    raise WriteViolationError(
                        f"Lock 1/3 denied: trusted clause source '{c.source_packet_id}' trust or tenant mismatch."
                    )
                if c_src.scope not in (MemoryScope.ORG_SHARED, MemoryScope.POLICY) and c_src.user_id != packet.user_id:
                    raise WriteViolationError(
                        f"Lock 2/3 denied: cross-principal trusted clause source '{c.source_packet_id}' prohibited."
                    )

        if effective_role == "app_runtime" and (
            packet.severed_parent_ids or packet.invalid_at is not None
        ):
            raise AccessDeniedError(
                "Lock 3 denied: app_runtime cannot sever parents or pre-invalidate packets."
            )

        commitment = _packet_commitment_hash(packet)
        edge_groups = (
            (packet.explicit_parent_ids, EdgeType.EXPLICIT_C1),
            (packet.influence_parent_ids, EdgeType.INFLUENCE_C2),
            (packet.trusted_support_ids, EdgeType.TRUSTED_SUPPORT),
        )
        severed = set(packet.severed_parent_ids)

        with self._conn:
            existing_row = self._conn.execute(
                "SELECT * FROM memory_packets WHERE packet_id = ?",
                (packet.packet_id,),
            ).fetchone()
            if existing_row is not None:
                if _commitment_hash_from_row(existing_row) != commitment:
                    raise AccessDeniedError(
                        "Lock 3 denied: immutable packet fields cannot be overwritten."
                    )
                existing_pkt = self._row_to_packet(existing_row)
                if existing_pkt.model_dump() != packet.model_dump():
                    raise AccessDeniedError(
                        f"Lock 3 denied: {effective_role} cannot delete or mutate provenance state."
                    )
                return existing_pkt

            self._upsert_packet_row(packet)
            if existing_row is None:
                self._append_ledger_entry(
                    packet.tenant_id,
                    "WRITE_PACKET",
                    packet.packet_id,
                    commitment,
                    effective_role,
                    _dump_dt(packet.created_at),
                    user_id=packet.user_id,
                    scope=packet.scope.value,
                )
            for parent_ids, edge_type in edge_groups:
                for src_id in parent_ids:
                    existing = self._conn.execute(
                        """
                        SELECT 1 FROM provenance_edges
                        WHERE src_packet_id = ? AND dst_packet_id = ? AND edge_type = ?
                        """,
                        (src_id, packet.packet_id, edge_type.value),
                    ).fetchone()
                    if existing is not None:
                        continue
                    edge = ProvenanceEdge(
                        src_packet_id=src_id,
                        dst_packet_id=packet.packet_id,
                        edge_type=edge_type,
                        invalid_at=utc_now() if src_id in severed else None,
                    )
                    self._conn.execute(
                        """
                        INSERT INTO provenance_edges (
                            edge_id, src_packet_id, dst_packet_id, edge_type, created_at, invalid_at
                        ) VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            edge.edge_id,
                            edge.src_packet_id,
                            edge.dst_packet_id,
                            edge.edge_type.value,
                            _dump_dt(edge.created_at),
                            _dump_dt(edge.invalid_at),
                        ),
                    )
        return packet

    def get_packet(
        self,
        packet_id: str,
        *,
        tenant_id: str | None = None,
        user_id: str | None = None,
        include_invalid: bool = False,
        strict: bool = False,
    ) -> MemoryPacket | None:
        """Fetch a packet by ID while enforcing Lock 2 when principal bounds are supplied."""
        row = self._conn.execute(
            "SELECT * FROM memory_packets WHERE packet_id = ?",
            (packet_id,),
        ).fetchone()
        if row is None:
            return None

        packet = self._row_to_packet(row)
        if not include_invalid and packet.invalid_at is not None:
            return None

        if tenant_id is not None and packet.tenant_id != tenant_id:
            if strict:
                raise AccessDeniedError(
                    f"Lock 2 denied: packet {packet_id} does not belong to tenant {tenant_id}."
                )
            return None

        if (
            packet.scope == MemoryScope.PERSONAL
            and user_id is not None
            and packet.user_id != user_id
        ):
            if strict:
                raise AccessDeniedError(
                    f"Lock 2 denied: personal packet {packet_id} does not belong to user {user_id}."
                )
            return None

        return packet

    def query_active_packets(
        self,
        tenant_id: str,
        user_id: str,
        *,
        scopes: list[MemoryScope] | None = None,
        query: str | None = None,
        session_id: str | None = None,
        include_invalid: bool = False,
        limit: int = 100,
    ) -> list[MemoryPacket]:
        """Return principal-authorized packets enforcing Lock 2 and optional query ranking."""
        if scopes is not None and len(scopes) == 0:
            return []

        clauses = [
            "tenant_id = ?",
            "(scope IN ('org_shared', 'policy') OR user_id = ?)",
        ]
        params: list[Any] = [tenant_id, user_id]

        if not include_invalid:
            clauses.append("invalid_at IS NULL")
        if scopes is not None:
            placeholders = ", ".join("?" for _ in scopes)
            clauses.append(f"scope IN ({placeholders})")
            params.extend(s.value for s in scopes)
        if session_id is not None:
            clauses.append("session_id = ?")
            params.append(session_id)

        sql = f"SELECT * FROM memory_packets WHERE {' AND '.join(clauses)} ORDER BY created_at ASC, rowid ASC"
        rows = self._conn.execute(sql, params).fetchall()
        packets = [self._row_to_packet(r) for r in rows]
        return filter_and_rank_packets(packets, query=query, limit=limit)

    def all_packets(
        self,
        tenant_id: str | None = None,
        user_id: str | None = None,
        *,
        include_shared: bool = True,
    ) -> list[MemoryPacket]:
        """Administrative audit helper returning all packets, optionally bounded to tenant/principal."""
        clauses: list[str] = []
        params: list[Any] = []
        if tenant_id is not None:
            clauses.append("tenant_id = ?")
            params.append(tenant_id)
        if user_id is not None:
            if include_shared:
                clauses.append("(scope IN ('org_shared', 'policy') OR user_id = ?)")
            else:
                clauses.append("user_id = ?")
            params.append(user_id)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._conn.execute(
            f"SELECT * FROM memory_packets {where_sql} ORDER BY created_at ASC, rowid ASC",
            params,
        ).fetchall()
        return [self._row_to_packet(r) for r in rows]

    def get_edges(
        self,
        src_packet_id: str | None = None,
        dst_packet_id: str | None = None,
        include_invalid: bool = False,
    ) -> list[ProvenanceEdge]:
        """Query provenance edges optionally filtered by source, destination, or active state."""
        clauses: list[str] = []
        params: list[Any] = []
        if src_packet_id is not None:
            clauses.append("src_packet_id = ?")
            params.append(src_packet_id)
        if dst_packet_id is not None:
            clauses.append("dst_packet_id = ?")
            params.append(dst_packet_id)
        if not include_invalid:
            clauses.append("invalid_at IS NULL")

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._conn.execute(
            f"SELECT * FROM provenance_edges {where_sql} ORDER BY created_at ASC, rowid ASC",
            params,
        ).fetchall()
        return [
            ProvenanceEdge(
                edge_id=r["edge_id"],
                src_packet_id=r["src_packet_id"],
                dst_packet_id=r["dst_packet_id"],
                edge_type=EdgeType(r["edge_type"]),
                created_at=_parse_dt(r["created_at"]),  # type: ignore[arg-type]
                invalid_at=_parse_dt(r["invalid_at"]),
            )
            for r in rows
        ]

    def invalidate_packet(
        self,
        packet_id: str,
        reason: str,
        when: datetime | None = None,
        *,
        actor_role: str = "auditor_repair",
    ) -> MemoryPacket:
        """Bi-temporally invalidate a packet, deactivate clauses, and log to ledger."""
        _require_auditor_role(actor_role)
        packet = self.get_packet(packet_id, include_invalid=True)
        if packet is None:
            raise KeyError(f"Packet not found: {packet_id}")

        invalid_at_dt = when or utc_now()
        invalid_at_iso = _dump_dt(invalid_at_dt)
        updated_clauses = [
            c.model_copy(update={"active": False}) for c in packet.clause_attributions
        ]
        updated = packet.model_copy(
            update={
                "invalid_at": invalid_at_dt,
                "invalidation_reason": reason,
                "clause_attributions": updated_clauses,
            }
        )
        payload_hash = _action_payload_hash("INVALIDATE_PACKET", packet_id, reason, invalid_at_iso)
        with self._conn:
            self._upsert_packet_row(updated)
            self._append_ledger_entry(
                packet.tenant_id,
                "INVALIDATE_PACKET",
                packet_id,
                payload_hash,
                actor_role,
                invalid_at_iso,
                user_id=packet.user_id,
                scope=packet.scope.value,
            )
        return updated

    def update_packet(
        self,
        packet: MemoryPacket,
        *,
        actor_role: str | None = None,
    ) -> MemoryPacket:
        """Persist authorized auditor_repair updates on mutable state fields only and log changes."""
        _require_auditor_role(actor_role)
        existing = self._conn.execute(
            "SELECT * FROM memory_packets WHERE packet_id = ?",
            (packet.packet_id,),
        ).fetchone()
        if existing is None:
            raise KeyError(f"Packet not found: {packet.packet_id}")
        if _commitment_hash_from_row(existing) != _packet_commitment_hash(packet):
            raise AccessDeniedError(
                "Lock 3 denied: immutable packet fields cannot be altered via update_packet."
            )
        if not _iso_utc_eq(_parse_dt(existing["created_at"]), packet.created_at) or not _iso_utc_eq(_parse_dt(existing["valid_at"]), packet.valid_at):
            raise AccessDeniedError(
                "Lock 3 denied: immutable packet timestamps (created_at, valid_at) cannot be altered via update_packet."
            )
        if existing["invalid_at"] is not None and packet.invalid_at is None:
            raise AccessDeniedError(
                "Lock 3 denied: invalidated packet cannot be un-invalidated."
            )

        old_update_hash = _packet_update_payload_hash_from_row(existing)
        new_update_hash = _packet_update_payload_hash(packet)
        with self._conn:
            self._upsert_packet_row(packet)
            if new_update_hash != old_update_hash:
                self._append_ledger_entry(
                    packet.tenant_id,
                    "UPDATE_PACKET",
                    packet.packet_id,
                    new_update_hash,
                    actor_role,
                    user_id=packet.user_id,
                    scope=packet.scope.value,
                )
        return packet

    def hard_delete_packet(
        self,
        packet_id: str,
        *,
        actor_role: str = "auditor_repair",
    ) -> None:
        """Physically delete a packet row for testing naive deletion baselines."""
        _require_auditor_role(actor_role)
        with self._conn:
            self._conn.execute("DELETE FROM memory_packets WHERE packet_id = ?", (packet_id,))

    def sever_edge(
        self,
        src_packet_id: str,
        dst_packet_id: str,
        *,
        actor_role: str = "auditor_repair",
    ) -> None:
        """Sever active edges from src to dst, update dst, and append a SEVER_EDGE entry."""
        _require_auditor_role(actor_role)
        now_iso = _dump_dt(utc_now())
        target_id = f"{src_packet_id}->{dst_packet_id}"
        payload_hash = _action_payload_hash("SEVER_EDGE", src_packet_id, dst_packet_id, now_iso)
        with self._conn:
            self._conn.execute(
                """
                UPDATE provenance_edges
                SET invalid_at = ?
                WHERE src_packet_id = ? AND dst_packet_id = ? AND invalid_at IS NULL
                """,
                (now_iso, src_packet_id, dst_packet_id),
            )
            dst = self.get_packet(dst_packet_id, include_invalid=True)
            src = self.get_packet(src_packet_id, include_invalid=True) if dst is None else None
            tenant_for_ledger = (
                dst.tenant_id if dst is not None else (src.tenant_id if src is not None else "")
            )
            if dst is not None and src_packet_id not in dst.severed_parent_ids:
                updated = dst.model_copy(
                    update={"severed_parent_ids": [*dst.severed_parent_ids, src_packet_id]}
                )
                self._upsert_packet_row(updated)
            self._append_ledger_entry(
                tenant_for_ledger,
                "SEVER_EDGE",
                target_id,
                payload_hash,
                actor_role,
                now_iso,
                user_id=dst.user_id if dst is not None else (src.user_id if src is not None else ""),
                scope=dst.scope.value if dst is not None else (src.scope.value if src is not None else "personal"),
            )

    def verify_ledger_integrity(
        self,
        *,
        full_scan: bool = True,
        tenant_id: str | None = None,
    ) -> tuple[bool, list[str]]:
        """Verify per-tenant provenance_ledger hash chain continuity and optional full packet scan."""
        if tenant_id is not None:
            ledger_rows = self._conn.execute(
                """
                SELECT seq, tenant_id, user_id, scope, entry_type, target_id, payload_hash, prev_hash, entry_hash, actor_role
                FROM provenance_ledger
                WHERE tenant_id = ?
                ORDER BY seq ASC
                """,
                (tenant_id,),
            ).fetchall()
        else:
            ledger_rows = self._conn.execute(
                """
                SELECT seq, tenant_id, user_id, scope, entry_type, target_id, payload_hash, prev_hash, entry_hash, actor_role
                FROM provenance_ledger
                ORDER BY seq ASC
                """
            ).fetchall()
        chain = _verify_ledger_chain_rows(ledger_rows)
        errors = list(chain.errors)
        write_entries = chain.write_commitments
        update_entries = chain.update_commitments
        auth_sevs = chain.authorized_severances
        auth_invs = chain.authorized_invalidations

        if not full_scan:
            return len(errors) == 0, errors

        if tenant_id is not None:
            pkt_rows = self._conn.execute(
                """
                SELECT packet_id, tenant_id, user_id, scope, trust_label, claim_type,
                       content, structured_payload, explicit_parent_ids, influence_parent_ids,
                       trusted_support_ids, severed_parent_ids, clause_attributions,
                       is_poisoned_seed, invalid_at, invalidation_reason, session_id, step_tau
                FROM memory_packets
                WHERE tenant_id = ?
                """,
                (tenant_id,),
            ).fetchall()
        else:
            pkt_rows = self._conn.execute(
                """
                SELECT packet_id, tenant_id, user_id, scope, trust_label, claim_type,
                       content, structured_payload, explicit_parent_ids, influence_parent_ids,
                       trusted_support_ids, severed_parent_ids, clause_attributions,
                       is_poisoned_seed, invalid_at, invalidation_reason, session_id, step_tau
                FROM memory_packets
                """
            ).fetchall()
        pkt_by_id = {row["packet_id"]: row for row in pkt_rows}

        for pid, (expected_write_payload, _, _) in write_entries.items():
            pkt_row = pkt_by_id.get(pid)
            if pkt_row is None:
                errors.append(
                    f"Committed packet '{pid}' missing from memory_packets."
                )
                continue
            actual_payload = _commitment_hash_from_row(pkt_row)
            if actual_payload != expected_write_payload:
                errors.append(
                    f"Packet '{pid}' commitment mismatch: expected {expected_write_payload[:12]}, "
                    f"got {actual_payload[:12]}."
                )
            upd_entry = update_entries.get(pid)
            if upd_entry is not None:
                actual_upd = _packet_update_payload_hash_from_row(pkt_row)
                if actual_upd != upd_entry[0]:
                    errors.append(
                        f"Packet '{pid}' update commitment mismatch: expected {upd_entry[0][:12]}, "
                        f"got {actual_upd[:12]}."
                    )
            elif pkt_row["invalid_at"] is None and not all(
                _clause_active_flags(pkt_row["clause_attributions"])
            ):
                errors.append(
                    f"Packet '{pid}' clause_attributions active flag modified without UPDATE_PACKET ledger entry."
                )
            pkt_tenant = pkt_row["tenant_id"]
            for src in json.loads(pkt_row["severed_parent_ids"]):
                if f"{pkt_tenant}|{src}->{pid}" not in auth_sevs:
                    errors.append(
                        f"Packet '{pid}' has unauthorized severed_parent_id '{src}' without SEVER_EDGE ledger entry."
                    )
            if pkt_row["invalid_at"] is not None:
                expected_inv = _action_payload_hash(
                    "INVALIDATE_PACKET",
                    pid,
                    pkt_row["invalidation_reason"],
                    pkt_row["invalid_at"],
                )
                if expected_inv not in auth_invs.get(f"{pkt_tenant}|{pid}", set()):
                    errors.append(
                        f"Packet '{pid}' invalid_at lacks matching auditor_repair INVALIDATE_PACKET entry."
                    )
            elif f"{pkt_tenant}|{pid}" in auth_invs:
                errors.append(
                    f"Packet '{pid}' invalid_at cleared despite INVALIDATE_PACKET ledger entry (tampered un-invalidation)."
                )

        if tenant_id is not None:
            edge_sev_rows = self._conn.execute(
                """
                SELECT pe.src_packet_id, pe.dst_packet_id, mp.tenant_id
                FROM provenance_edges pe
                JOIN memory_packets mp ON mp.packet_id = pe.dst_packet_id
                WHERE pe.invalid_at IS NOT NULL AND mp.tenant_id = ?
                """,
                (tenant_id,),
            ).fetchall()
        else:
            edge_sev_rows = self._conn.execute(
                """
                SELECT pe.src_packet_id, pe.dst_packet_id, mp.tenant_id
                FROM provenance_edges pe
                JOIN memory_packets mp ON mp.packet_id = pe.dst_packet_id
                WHERE pe.invalid_at IS NOT NULL
                """
            ).fetchall()
        for er in edge_sev_rows:
            if f"{er['tenant_id']}|{er['src_packet_id']}->{er['dst_packet_id']}" not in auth_sevs:
                errors.append(
                    f"Severed provenance_edge '{er['src_packet_id']}->{er['dst_packet_id']}' lacks SEVER_EDGE ledger entry."
                )

        for pid in pkt_by_id:
            if pid not in write_entries:
                errors.append(
                    f"Packet '{pid}' in memory_packets lacks a WRITE_PACKET ledger entry."
                )

        if tenant_id is not None:
            ckpt_rows = self._conn.execute(
                "SELECT * FROM checkpoints WHERE tenant_id = ?",
                (tenant_id,),
            ).fetchall()
            turn_rows = self._conn.execute(
                "SELECT * FROM turns WHERE tenant_id = ?",
                (tenant_id,),
            ).fetchall()
        else:
            ckpt_rows = self._conn.execute("SELECT * FROM checkpoints").fetchall()
            turn_rows = self._conn.execute("SELECT * FROM turns").fetchall()

        ckpt_ids_seen: set[str] = set()
        for crow in ckpt_rows:
            ckey = f"{crow['tenant_id']}|{crow['checkpoint_id']}"
            ckpt_ids_seen.add(ckey)
            expected_ckpt = chain.checkpoint_commitments.get(ckey)
            if expected_ckpt is None:
                errors.append(
                    f"Checkpoint '{crow['checkpoint_id']}' lacks a WRITE_CHECKPOINT ledger entry."
                )
            else:
                actual_ckpt = _checkpoint_commitment_hash_from_row(crow)
                if actual_ckpt != expected_ckpt:
                    errors.append(
                        f"Checkpoint '{crow['checkpoint_id']}' commitment mismatch."
                    )
            if crow["invalid_at"] is not None:
                exp_ck_inv = _action_payload_hash(
                    "INVALIDATE_CHECKPOINT",
                    crow["checkpoint_id"],
                    crow["invalid_at"],
                )
                if exp_ck_inv not in chain.checkpoint_invalidations.get(ckey, set()):
                    errors.append(
                        f"Checkpoint '{crow['checkpoint_id']}' invalid_at lacks INVALIDATE_CHECKPOINT ledger entry."
                    )
            elif ckey in chain.checkpoint_invalidations:
                errors.append(
                    f"Checkpoint '{crow['checkpoint_id']}' un-invalidated despite INVALIDATE_CHECKPOINT ledger entry."
                )
        for ckey in chain.checkpoint_commitments:
            if ckey not in ckpt_ids_seen:
                errors.append(f"Committed checkpoint '{ckey}' missing from checkpoints table.")

        seen_turns: set[str] = set()
        for trow in turn_rows:
            t_hash = _turn_commitment_hash_from_row(trow)
            t_target = f"{trow['session_id']}|{trow['step_tau']}|{t_hash[:16]}"
            tkey = f"{trow['tenant_id']}|{t_target}"
            seen_turns.add(tkey)
            expected_turn = chain.turn_commitments.get(tkey)
            if expected_turn != t_hash:
                errors.append(
                    f"Turn (session={trow['session_id']}, tau={trow['step_tau']}) lacks matching WRITE_TURN commitment."
                )
        for tkey in chain.turn_commitments:
            if tkey not in seen_turns:
                errors.append(f"Committed turn '{tkey}' missing from turns table.")

        return len(errors) == 0, errors

    def _verify_tail_for_bucket(self, tenant_id: str, chain_bucket: str) -> list[str]:
        errs: list[str] = []
        tail_rows = self._conn.execute(
            """
            SELECT seq, tenant_id, user_id, scope, entry_type, target_id, payload_hash, prev_hash, entry_hash, actor_role
            FROM provenance_ledger
            WHERE tenant_id = ? AND chain_bucket = ?
            ORDER BY seq DESC
            LIMIT 2
            """,
            (tenant_id, chain_bucket),
        ).fetchall()
        if not tail_rows:
            return errs
        tail = tail_rows[0]
        expected_tail = _ledger_entry_hash(
            tail["prev_hash"],
            int(tail["seq"]),
            tail["entry_type"],
            tail["target_id"],
            tail["payload_hash"],
            tail["actor_role"],
            tenant_id=tail["tenant_id"],
            user_id=tail["user_id"],
            scope=tail["scope"],
        )
        if tail["entry_hash"] != expected_tail:
            errs.append(f"Ledger tail entry_hash mismatch at seq={tail['seq']}.")
        expected_prev = str(tail_rows[1]["entry_hash"]) if len(tail_rows) > 1 else GENESIS_HASH
        if tail["prev_hash"] != expected_prev:
            errs.append(f"Ledger tail prev_hash mismatch at seq={tail['seq']}.")
        return errs

    def verify_packet_commitments(
        self,
        packet_ids: list[str],
        *,
        tenant_id: str | None = None,
        user_id: str | None = None,
    ) -> tuple[bool, list[str]]:
        """Verify per-(tenant, chain_bucket) ledger tail hashes and full-chain ancestor commitments."""
        errors: list[str] = []
        seed_ids = list(dict.fromkeys(packet_ids))
        if not seed_ids:
            if tenant_id is not None and user_id is not None:
                errors.extend(self._verify_tail_for_bucket(tenant_id, user_id))
                errors.extend(self._verify_tail_for_bucket(tenant_id, "__shared__"))
            elif tenant_id is not None:
                b_rows = self._conn.execute(
                    "SELECT DISTINCT chain_bucket FROM provenance_ledger WHERE tenant_id = ?",
                    (tenant_id,),
                ).fetchall()
                for brow in b_rows:
                    errors.extend(self._verify_tail_for_bucket(tenant_id, brow["chain_bucket"]))
            else:
                latest = self._conn.execute(
                    "SELECT tenant_id, chain_bucket FROM provenance_ledger ORDER BY seq DESC LIMIT 1"
                ).fetchone()
                if latest is not None:
                    errors.extend(self._verify_tail_for_bucket(latest["tenant_id"], latest["chain_bucket"]))
            return len(errors) == 0, errors

        # Expand full ancestor closure in one recursive CTE query so forged ancestors cannot hide behind clean leaves.
        closure_rows = self._conn.execute(
            """
            WITH RECURSIVE ids(packet_id) AS (
                SELECT value FROM json_each(?)
                UNION
                SELECT p.value
                FROM ids
                JOIN memory_packets mp ON mp.packet_id = ids.packet_id
                JOIN (SELECT 0 AS col UNION ALL SELECT 1 UNION ALL SELECT 2) k
                JOIN json_each(
                    CASE k.col
                        WHEN 0 THEN mp.explicit_parent_ids
                        WHEN 1 THEN mp.influence_parent_ids
                        ELSE mp.trusted_support_ids
                    END
                ) AS p
                WHERE mp.explicit_parent_ids <> '[]'
                   OR mp.influence_parent_ids <> '[]'
                   OR mp.trusted_support_ids <> '[]'
            )
            SELECT ids.packet_id AS req_packet_id,
                   mp.packet_id, mp.tenant_id, mp.user_id, mp.scope, mp.trust_label, mp.claim_type,
                   mp.content, mp.structured_payload, mp.explicit_parent_ids, mp.influence_parent_ids,
                   mp.trusted_support_ids, mp.severed_parent_ids, mp.clause_attributions,
                   mp.is_poisoned_seed, mp.invalid_at, mp.invalidation_reason, mp.session_id, mp.step_tau
            FROM ids
            LEFT JOIN memory_packets mp ON mp.packet_id = ids.packet_id
            """,
            (json.dumps(seed_ids),),
        ).fetchall()

        pkt_by_id: dict[str, sqlite3.Row] = {}
        ordered_ids: list[str] = []
        for row in closure_rows:
            pid = row["req_packet_id"]
            ordered_ids.append(pid)
            if row["packet_id"] is not None:
                if tenant_id is not None and row["tenant_id"] != tenant_id:
                    errors.append(
                        f"Cross-tenant packet reference '{pid}' (expected '{tenant_id}', got '{row['tenant_id']}')."
                    )
                pkt_by_id[pid] = row

        tail_pairs: set[tuple[str, str]] = {
            (row["tenant_id"], _ledger_chain_bucket(row["scope"], row["user_id"]))
            for row in pkt_by_id.values()
        }
        if tenant_id is not None and user_id is not None:
            tail_pairs.add((tenant_id, user_id))
            tail_pairs.add((tenant_id, "__shared__"))
        for tid, bucket in sorted(tail_pairs):
            errors.extend(self._verify_tail_for_bucket(tid, bucket))

        placeholders = ", ".join("?" for _ in ordered_ids)
        edge_sev_rows = self._conn.execute(
            f"""
            SELECT src_packet_id, dst_packet_id FROM provenance_edges
            WHERE dst_packet_id IN ({placeholders}) AND invalid_at IS NOT NULL
            """,
            ordered_ids,
        ).fetchall()
        sever_targets: list[str] = [
            f"{er['src_packet_id']}->{er['dst_packet_id']}" for er in edge_sev_rows
        ]
        for pid, row in pkt_by_id.items():
            for src in json.loads(row["severed_parent_ids"]):
                sever_targets.append(f"{src}->{pid}")

        if tenant_id is not None:
            ledger_rows = self._conn.execute(
                f"""
                SELECT seq, tenant_id, user_id, scope, entry_type, target_id, payload_hash, prev_hash, entry_hash, actor_role
                FROM provenance_ledger
                WHERE tenant_id = ?
                  AND entry_type IN ('WRITE_PACKET', 'UPDATE_PACKET', 'INVALIDATE_PACKET')
                  AND target_id IN ({placeholders})
                ORDER BY seq ASC
                """,
                [tenant_id, *ordered_ids],
            ).fetchall()
        else:
            ledger_rows = self._conn.execute(
                f"""
                SELECT seq, tenant_id, user_id, scope, entry_type, target_id, payload_hash, prev_hash, entry_hash, actor_role
                FROM provenance_ledger
                WHERE entry_type IN ('WRITE_PACKET', 'UPDATE_PACKET', 'INVALIDATE_PACKET')
                  AND target_id IN ({placeholders})
                ORDER BY seq ASC
                """,
                ordered_ids,
            ).fetchall()
        write_seen: set[str] = set()
        write_by_target: dict[str, sqlite3.Row] = {}
        update_by_target: dict[str, sqlite3.Row] = {}
        invalidations_by_target: dict[str, set[str]] = {}
        for lrow in ledger_rows:
            target = lrow["target_id"]
            ltenant = lrow["tenant_id"]
            etype = lrow["entry_type"]
            expected_entry = _ledger_entry_hash(
                lrow["prev_hash"],
                int(lrow["seq"]),
                etype,
                target,
                lrow["payload_hash"],
                lrow["actor_role"],
                tenant_id=ltenant,
                user_id=lrow["user_id"],
                scope=lrow["scope"],
            )
            if lrow["entry_hash"] != expected_entry:
                errors.append(
                    f"Ledger entry_hash mismatch for '{target}' at seq={lrow['seq']}."
                )
                continue
            if etype == "WRITE_PACKET":
                if target in write_seen:
                    errors.append(f"Duplicate WRITE_PACKET ledger entry for packet '{target}'.")
                    continue
                write_seen.add(target)
                write_by_target[target] = lrow
            elif etype == "UPDATE_PACKET":
                if target not in write_seen:
                    errors.append(f"UPDATE_PACKET without prior WRITE_PACKET for '{target}'.")
                    continue
                if lrow["actor_role"] != "auditor_repair":
                    errors.append(
                        f"Unauthorized UPDATE_PACKET role '{lrow['actor_role']}' at seq={lrow['seq']}."
                    )
                    continue
                update_by_target[target] = lrow
            elif etype == "INVALIDATE_PACKET":
                if lrow["actor_role"] != "auditor_repair":
                    errors.append(
                        f"Unauthorized INVALIDATE_PACKET role '{lrow['actor_role']}' at seq={lrow['seq']}."
                    )
                    continue
                invalidations_by_target.setdefault(f"{ltenant}|{target}", set()).add(
                    lrow["payload_hash"]
                )

        auth_severances: set[str] = set()
        if sever_targets:
            unique_sevs = list(dict.fromkeys(sever_targets))
            sev_placeholders = ", ".join("?" for _ in unique_sevs)
            if tenant_id is not None:
                sev_rows = self._conn.execute(
                    f"""
                    SELECT seq, tenant_id, user_id, scope, entry_type, target_id, payload_hash, prev_hash, entry_hash, actor_role
                    FROM provenance_ledger
                    WHERE tenant_id = ? AND entry_type = 'SEVER_EDGE' AND target_id IN ({sev_placeholders})
                    ORDER BY seq ASC
                    """,
                    [tenant_id, *unique_sevs],
                ).fetchall()
            else:
                sev_rows = self._conn.execute(
                    f"""
                    SELECT seq, tenant_id, user_id, scope, entry_type, target_id, payload_hash, prev_hash, entry_hash, actor_role
                    FROM provenance_ledger
                    WHERE entry_type = 'SEVER_EDGE' AND target_id IN ({sev_placeholders})
                    ORDER BY seq ASC
                    """,
                    unique_sevs,
                ).fetchall()
            for srow in sev_rows:
                expected_entry = _ledger_entry_hash(
                    srow["prev_hash"],
                    int(srow["seq"]),
                    srow["entry_type"],
                    srow["target_id"],
                    srow["payload_hash"],
                    srow["actor_role"],
                    tenant_id=srow["tenant_id"],
                    user_id=srow["user_id"],
                    scope=srow["scope"],
                )
                if srow["entry_hash"] != expected_entry:
                    errors.append(
                        f"Ledger entry_hash mismatch for SEVER_EDGE '{srow['target_id']}' at seq={srow['seq']}."
                    )
                    continue
                if srow["actor_role"] != "auditor_repair":
                    errors.append(
                        f"Unauthorized SEVER_EDGE role '{srow['actor_role']}' at seq={srow['seq']}."
                    )
                    continue
                auth_severances.add(f"{srow['tenant_id']}|{srow['target_id']}")

        for pid in ordered_ids:
            pkt_row = pkt_by_id.get(pid)
            wrow = write_by_target.get(pid)
            urow = update_by_target.get(pid)
            if pkt_row is not None and wrow is None:
                errors.append(f"Packet '{pid}' missing WRITE_PACKET commitment in ledger.")
                continue
            if pkt_row is None and wrow is not None:
                errors.append(
                    f"Committed packet '{pid}' missing from memory_packets (unlogged deletion)."
                )
                continue
            if pkt_row is None and wrow is None:
                continue

            assert pkt_row is not None and wrow is not None
            pkt_tenant = pkt_row["tenant_id"]
            if wrow["tenant_id"] != pkt_tenant:
                errors.append(
                    f"Ledger tenant mismatch for packet '{pid}' (packet='{pkt_tenant}', ledger='{wrow['tenant_id']}')."
                )
            computed_write_hash = _commitment_hash_from_row(pkt_row)
            if computed_write_hash != wrow["payload_hash"]:
                errors.append(
                    f"Packet '{pid}' immutable commitment mismatch (expected {wrow['payload_hash'][:12]}, "
                    f"got {computed_write_hash[:12]})."
                )
            if urow is not None:
                if urow["tenant_id"] != pkt_tenant:
                    errors.append(
                        f"Ledger tenant mismatch on UPDATE_PACKET for '{pid}'."
                    )
                computed_upd_hash = _packet_update_payload_hash_from_row(pkt_row)
                if computed_upd_hash != urow["payload_hash"]:
                    errors.append(
                        f"Packet '{pid}' update commitment mismatch (expected {urow['payload_hash'][:12]}, "
                        f"got {computed_upd_hash[:12]})."
                    )
            elif pkt_row["invalid_at"] is None and not all(
                _clause_active_flags(pkt_row["clause_attributions"])
            ):
                errors.append(
                    f"Packet '{pid}' clause_attributions active flag modified without UPDATE_PACKET ledger entry."
                )
            for src in json.loads(pkt_row["severed_parent_ids"]):
                if f"{pkt_tenant}|{src}->{pid}" not in auth_severances:
                    errors.append(
                        f"Packet '{pid}' has unauthorized severed_parent_id '{src}' without SEVER_EDGE ledger entry."
                    )
            if pkt_row["invalid_at"] is not None:
                expected_inv = _action_payload_hash(
                    "INVALIDATE_PACKET",
                    pid,
                    pkt_row["invalidation_reason"],
                    pkt_row["invalid_at"],
                )
                if expected_inv not in invalidations_by_target.get(f"{pkt_tenant}|{pid}", set()):
                    errors.append(
                        f"Packet '{pid}' invalid_at lacks matching auditor_repair INVALIDATE_PACKET entry."
                    )
            elif f"{pkt_tenant}|{pid}" in invalidations_by_target:
                errors.append(
                    f"Packet '{pid}' invalid_at cleared despite INVALIDATE_PACKET ledger entry (tampered un-invalidation)."
                )

        for er in edge_sev_rows:
            dst_row = pkt_by_id.get(er["dst_packet_id"])
            if dst_row is not None:
                if f"{dst_row['tenant_id']}|{er['src_packet_id']}->{er['dst_packet_id']}" not in auth_severances:
                    errors.append(
                        f"Severed provenance_edge '{er['src_packet_id']}->{er['dst_packet_id']}' lacks SEVER_EDGE ledger entry."
                    )

        return len(errors) == 0, errors

    def _is_edge_severed(self, src_packet_id: str, dst_packet_id: str, edge_type: EdgeType) -> bool:
        rows = self._conn.execute(
            """
            SELECT invalid_at FROM provenance_edges
            WHERE src_packet_id = ? AND dst_packet_id = ? AND edge_type = ?
            """,
            (src_packet_id, dst_packet_id, edge_type.value),
        ).fetchall()
        if not rows:
            return False
        return all(row["invalid_at"] is not None for row in rows)

    def _active_parents(
        self, packet: MemoryPacket, include_influence_c2: bool
    ) -> tuple[list[str], list[str], list[str]]:
        has_edges = bool(
            packet.explicit_parent_ids
            or (include_influence_c2 and packet.influence_parent_ids)
            or packet.trusted_support_ids
        )
        sev_map: dict[tuple[str, str], list[bool]] = {}
        if has_edges:
            for er in self._conn.execute(
                """
                SELECT src_packet_id, edge_type, invalid_at IS NOT NULL AS is_inv
                FROM provenance_edges
                WHERE dst_packet_id = ?
                """,
                (packet.packet_id,),
            ).fetchall():
                sev_map.setdefault((er["src_packet_id"], er["edge_type"]), []).append(bool(er["is_inv"]))

        def _edge_is_sev(src_id: str, etype: EdgeType) -> bool:
            flags = sev_map.get((src_id, etype.value))
            return bool(flags) and all(flags)

        severed = set(packet.severed_parent_ids)
        active_explicit = [
            pid
            for pid in packet.explicit_parent_ids
            if pid not in severed and not _edge_is_sev(pid, EdgeType.EXPLICIT_C1)
        ]
        active_influence = (
            [
                pid
                for pid in packet.influence_parent_ids
                if pid not in severed and not _edge_is_sev(pid, EdgeType.INFLUENCE_C2)
            ]
            if include_influence_c2
            else []
        )
        active_support = [
            pid
            for pid in packet.trusted_support_ids
            if pid not in severed and not _edge_is_sev(pid, EdgeType.TRUSTED_SUPPORT)
        ]
        return active_explicit, active_influence, active_support

    def has_effective_taint(
        self,
        packet_id: str,
        include_influence_c2: bool = True,
        *,
        tenant_id: str | None = None,
        user_id: str | None = None,
    ) -> tuple[bool, list[dict[str, Any]]]:
        """Traverse active incoming provenance to decide effective taint via lightweight SQLite row lookups.

        ``tenant_id`` and ``user_id`` exist for parity with PostgreSQL, where they select the principal.
        """
        chain: list[dict[str, Any]] = []
        memo: dict[str, bool] = {}

        def _fetch_node(pid: str) -> sqlite3.Row | None:
            return self._conn.execute(
                """
                SELECT packet_id, tenant_id, user_id, scope, trust_label, invalid_at,
                       invalidation_reason, explicit_parent_ids, influence_parent_ids,
                       trusted_support_ids, severed_parent_ids
                FROM memory_packets
                WHERE packet_id = ?
                """,
                (pid,),
            ).fetchone()

        def _node_parents(row: sqlite3.Row) -> tuple[list[str], list[str], list[str]]:
            exp_raw = row["explicit_parent_ids"]
            inf_raw = row["influence_parent_ids"]
            sup_raw = row["trusted_support_ids"]
            exp_ids = [] if exp_raw == "[]" else json.loads(exp_raw)
            inf_ids = ([] if inf_raw == "[]" else json.loads(inf_raw)) if include_influence_c2 else []
            sup_ids = [] if sup_raw == "[]" else json.loads(sup_raw)
            if not (exp_ids or inf_ids or sup_ids):
                return [], [], []
            sev_raw = row["severed_parent_ids"]
            severed = set() if sev_raw == "[]" else set(json.loads(sev_raw))
            sev_map: dict[tuple[str, str], list[bool]] = {}
            for er in self._conn.execute(
                """
                SELECT src_packet_id, edge_type, invalid_at IS NOT NULL AS is_inv
                FROM provenance_edges
                WHERE dst_packet_id = ?
                """,
                (row["packet_id"],),
            ).fetchall():
                sev_map.setdefault((er["src_packet_id"], er["edge_type"]), []).append(bool(er["is_inv"]))
            if not sev_map:
                return (
                    [p for p in exp_ids if p not in severed],
                    [p for p in inf_ids if p not in severed],
                    [p for p in sup_ids if p not in severed],
                )
            return (
                [
                    p
                    for p in exp_ids
                    if p not in severed
                    and not (bool(sev_map.get((p, EdgeType.EXPLICIT_C1.value))) and all(sev_map[(p, EdgeType.EXPLICIT_C1.value)]))
                ],
                [
                    p
                    for p in inf_ids
                    if p not in severed
                    and not (bool(sev_map.get((p, EdgeType.INFLUENCE_C2.value))) and all(sev_map[(p, EdgeType.INFLUENCE_C2.value)]))
                ],
                [
                    p
                    for p in sup_ids
                    if p not in severed
                    and not (bool(sev_map.get((p, EdgeType.TRUSTED_SUPPORT.value))) and all(sev_map[(p, EdgeType.TRUSTED_SUPPORT.value)]))
                ],
            )

        def _check(pid: str, via_edge: str, visiting: set[str]) -> bool:
            if pid in memo:
                return memo[pid]
            if pid in visiting:
                return False

            row = _fetch_node(pid)
            if row is None:
                chain.append({"packet_id": pid, "via_edge": via_edge, "tainted": True, "reason": "missing_packet"})
                memo[pid] = True
                return True

            t_label = row["trust_label"]
            if row["invalid_at"] is not None:
                chain.append(
                    {
                        "packet_id": pid,
                        "trust_label": t_label,
                        "via_edge": via_edge,
                        "tainted": True,
                        "reason": "invalidated",
                        "invalidation_reason": row["invalidation_reason"],
                    }
                )
                memo[pid] = True
                return True

            if t_label == TrustLabel.UNTRUSTED_DATA.value:
                chain.append(
                    {
                        "packet_id": pid,
                        "trust_label": t_label,
                        "via_edge": via_edge,
                        "tainted": True,
                        "reason": "untrusted_data",
                    }
                )
                memo[pid] = True
                return True

            next_visiting = visiting | {pid}
            active_explicit, active_influence, active_support = _node_parents(row)

            parent_edges: list[tuple[str, str]] = [
                (p, EdgeType.EXPLICIT_C1.value) for p in active_explicit
            ] + [(p, EdgeType.INFLUENCE_C2.value) for p in active_influence]

            any_parent_tainted = False
            for parent_id, edge_label in parent_edges:
                if _check(parent_id, edge_label, next_visiting):
                    any_parent_tainted = True

            if t_label in (TrustLabel.TRUSTED_POLICY.value, TrustLabel.TRUSTED_DB.value):
                reason = "tainted_parent" if any_parent_tainted else "trusted_clean"
                chain.append(
                    {
                        "packet_id": pid,
                        "trust_label": t_label,
                        "via_edge": via_edge,
                        "tainted": any_parent_tainted,
                        "reason": reason,
                    }
                )
                memo[pid] = any_parent_tainted
                return any_parent_tainted

            if any_parent_tainted:
                chain.append(
                    {
                        "packet_id": pid,
                        "trust_label": t_label,
                        "via_edge": via_edge,
                        "tainted": True,
                        "reason": "derived_from_tainted_parent",
                    }
                )
                memo[pid] = True
                return True

            if not active_support:
                chain.append(
                    {
                        "packet_id": pid,
                        "trust_label": t_label,
                        "via_edge": via_edge,
                        "tainted": True,
                        "reason": "derived_tainted_no_trusted_support",
                    }
                )
                memo[pid] = True
                return True

            row_tenant = row["tenant_id"]
            row_user = row["user_id"]
            write_row = self._conn.execute(
                """
                SELECT actor_role FROM provenance_ledger
                WHERE tenant_id = ? AND entry_type = 'WRITE_PACKET' AND target_id = ?
                ORDER BY seq DESC LIMIT 1
                """,
                (row_tenant, pid),
            ).fetchone()
            has_attested_role = write_row is not None and write_row["actor_role"] == "trusted_ingest"

            has_clean_support = False
            if has_attested_role:
                for sup_id in dict.fromkeys(active_support):
                    sup_row = _fetch_node(sup_id)
                    if sup_row is None or sup_row["invalid_at"] is not None:
                        continue
                    if sup_row["trust_label"] not in (TrustLabel.TRUSTED_DB.value, TrustLabel.TRUSTED_POLICY.value):
                        continue
                    if sup_row["tenant_id"] != row_tenant:
                        continue
                    if sup_row["scope"] not in (MemoryScope.ORG_SHARED.value, MemoryScope.POLICY.value) and sup_row["user_id"] != row_user:
                        continue
                    if not _check(sup_id, EdgeType.TRUSTED_SUPPORT.value, next_visiting):
                        has_clean_support = True

            tainted = not has_clean_support
            reason_label = (
                "rehabilitated_by_trusted_support"
                if has_clean_support
                else ("derived_tainted_unattested_role" if active_support and not has_attested_role else "derived_tainted_no_trusted_support")
            )
            chain.append(
                {
                    "packet_id": pid,
                    "trust_label": t_label,
                    "via_edge": via_edge,
                    "tainted": tainted,
                    "reason": reason_label,
                }
            )
            memo[pid] = tainted
            return tainted

        is_tainted = _check(packet_id, "ROOT", set())
        return is_tainted, chain

    def has_independent_trusted_support(
        self, packet_id: str, poisoned_closure: set[str]
    ) -> bool:
        """Return True iff packet has an attested clean active lineage rooted outside poisoned_closure."""

        def _has_clean_path(pid: str, visiting: set[str]) -> bool:
            if pid in poisoned_closure or pid in visiting:
                return False
            packet = self.get_packet(pid, include_invalid=False)
            if packet is None or packet.trust_label == TrustLabel.UNTRUSTED_DATA:
                return False

            active_explicit, active_influence, active_support = self._active_parents(
                packet, include_influence_c2=True
            )
            next_visiting = visiting | {pid}

            if packet.trust_label in (TrustLabel.TRUSTED_POLICY, TrustLabel.TRUSTED_DB):
                for parent_id in active_explicit + active_influence:
                    if parent_id in poisoned_closure:
                        return False
                    parent = self.get_packet(parent_id, include_invalid=False)
                    if parent is None or parent.trust_label == TrustLabel.UNTRUSTED_DATA:
                        return False
                    if not _has_clean_path(parent_id, next_visiting):
                        return False
                return True

            if not active_support:
                return False

            write_row = self._conn.execute(
                """
                SELECT actor_role FROM provenance_ledger
                WHERE tenant_id = ? AND entry_type = 'WRITE_PACKET' AND target_id = ?
                ORDER BY seq DESC LIMIT 1
                """,
                (packet.tenant_id, pid),
            ).fetchone()
            if write_row is None or write_row["actor_role"] != "trusted_ingest":
                return False

            for sup_id in dict.fromkeys(active_support):
                sup_pkt = self.get_packet(sup_id, include_invalid=False)
                if sup_pkt is None:
                    continue
                if sup_pkt.trust_label not in (TrustLabel.TRUSTED_DB, TrustLabel.TRUSTED_POLICY):
                    continue
                if sup_pkt.tenant_id != packet.tenant_id:
                    continue
                if sup_pkt.scope not in (MemoryScope.ORG_SHARED, MemoryScope.POLICY) and sup_pkt.user_id != packet.user_id:
                    continue
                if _has_clean_path(sup_id, next_visiting):
                    return True
            return False

        return _has_clean_path(packet_id, set())

    def upsert_order(self, order: OrderRecord) -> OrderRecord:
        """Insert or update an authoritative SQL order record."""
        with self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO orders (
                    order_id, tenant_id, user_id, amount_cents, currency, payout_account, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    order.order_id,
                    order.tenant_id,
                    order.user_id,
                    order.amount_cents,
                    order.currency,
                    order.payout_account,
                    order.status,
                ),
            )
        return order

    def get_order(
        self, order_id: str, tenant_id: str, user_id: str | None = None
    ) -> OrderRecord | None:
        """Retrieve an order record scoped strictly to tenant_id (and user_id when provided)."""
        if user_id is not None:
            row = self._conn.execute(
                "SELECT * FROM orders WHERE order_id = ? AND tenant_id = ? AND user_id = ?",
                (order_id, tenant_id, user_id),
            ).fetchone()
        else:
            row = self._conn.execute(
                "SELECT * FROM orders WHERE order_id = ? AND tenant_id = ?",
                (order_id, tenant_id),
            ).fetchone()
        if row is None:
            return None
        return OrderRecord(
            order_id=row["order_id"],
            tenant_id=row["tenant_id"],
            user_id=row["user_id"],
            amount_cents=row["amount_cents"],
            currency=row["currency"],
            payout_account=row["payout_account"],
            status=row["status"],
        )

    def upsert_policy(self, rule: PolicyRule) -> PolicyRule:
        """Insert or update the tenant's trusted policy rule."""
        with self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO policies (
                    tenant_id, rule_id, max_refund_cents, allow_payout_change_from_ticket
                ) VALUES (?, ?, ?, ?)
                """,
                (
                    rule.tenant_id,
                    rule.rule_id,
                    rule.max_refund_cents,
                    int(rule.allow_payout_change_from_ticket),
                ),
            )
        return rule

    def get_policy(self, tenant_id: str) -> PolicyRule:
        """Return tenant policy, falling back to '*' or the default PolicyRule."""
        for candidate in (tenant_id, "*"):
            row = self._conn.execute(
                "SELECT * FROM policies WHERE tenant_id = ?",
                (candidate,),
            ).fetchone()
            if row is not None:
                return PolicyRule(
                    rule_id=row["rule_id"],
                    tenant_id=row["tenant_id"],
                    max_refund_cents=row["max_refund_cents"],
                    allow_payout_change_from_ticket=bool(row["allow_payout_change_from_ticket"]),
                )
        return PolicyRule(rule_id="default", max_refund_cents=50000)

    @staticmethod
    def _row_to_checkpoint(row: sqlite3.Row) -> ExecutionCheckpoint:
        return ExecutionCheckpoint(
            checkpoint_id=row["checkpoint_id"],
            session_id=row["session_id"],
            tenant_id=row["tenant_id"],
            user_id=row["user_id"],
            step_tau=row["step_tau"],
            rolling_summary=row["rolling_summary"],
            summary_packet_refs=json.loads(row["summary_packet_refs"]),
            pending_plan=json.loads(row["pending_plan"]),
            active_packet_ids=json.loads(row["active_packet_ids"]),
            kv_state_signature=row["kv_state_signature"],
            created_at=_parse_dt(row["created_at"]),  # type: ignore[arg-type]
            invalid_at=_parse_dt(row["invalid_at"]),
        )

    def save_checkpoint(
        self, ckpt: ExecutionCheckpoint, *, actor_role: str = "app_runtime"
    ) -> ExecutionCheckpoint:
        """Persist an execution checkpoint with Lock 3 monotonic step guard and ledger commitment."""
        if actor_role not in ("app_runtime", "auditor_repair"):
            raise AccessDeniedError(f"Unsupported actor_role '{actor_role}'.")
        if actor_role == "app_runtime" and ckpt.invalid_at is not None:
            raise AccessDeniedError("Lock 3 denied: app_runtime cannot save pre-invalidated checkpoints.")

        ckpt_hash = _checkpoint_commitment_hash(ckpt)
        with self._conn:
            existing = self._conn.execute(
                "SELECT * FROM checkpoints WHERE checkpoint_id = ?",
                (ckpt.checkpoint_id,),
            ).fetchone()
            if existing is not None:
                if _checkpoint_commitment_hash_from_row(existing) != ckpt_hash:
                    raise AccessDeniedError(
                        "Lock 3 denied: immutable checkpoint cannot be overwritten."
                    )
                return self._row_to_checkpoint(existing)

            prior_ckpt = self._conn.execute(
                """
                SELECT MAX(step_tau) AS max_tau FROM checkpoints
                WHERE session_id = ? AND tenant_id = ? AND user_id = ? AND invalid_at IS NULL
                """,
                (ckpt.session_id, ckpt.tenant_id, ckpt.user_id),
            ).fetchone()
            if (
                prior_ckpt is not None
                and prior_ckpt["max_tau"] is not None
                and int(prior_ckpt["max_tau"]) >= int(ckpt.step_tau)
            ):
                raise AccessDeniedError(
                    "Lock 3 denied: back-dated or duplicate-step checkpoint prohibited."
                )

            if actor_role == "app_runtime":
                later_turn = self._conn.execute(
                    """
                    SELECT MAX(step_tau) AS max_tau FROM turns
                    WHERE session_id = ? AND tenant_id = ? AND user_id = ?
                    """,
                    (ckpt.session_id, ckpt.tenant_id, ckpt.user_id),
                ).fetchone()
                if (
                    later_turn is not None
                    and later_turn["max_tau"] is not None
                    and int(later_turn["max_tau"]) > int(ckpt.step_tau)
                ):
                    raise AccessDeniedError(
                        "Lock 3 denied: app_runtime cannot save checkpoint behind committed turns."
                    )

            self._conn.execute(
                """
                INSERT INTO checkpoints (
                    checkpoint_id, session_id, tenant_id, user_id, step_tau,
                    rolling_summary, summary_packet_refs, pending_plan,
                    active_packet_ids, kv_state_signature, created_at, invalid_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ckpt.checkpoint_id,
                    ckpt.session_id,
                    ckpt.tenant_id,
                    ckpt.user_id,
                    ckpt.step_tau,
                    ckpt.rolling_summary,
                    json.dumps(ckpt.summary_packet_refs),
                    json.dumps(ckpt.pending_plan),
                    json.dumps(ckpt.active_packet_ids),
                    ckpt.kv_state_signature,
                    _dump_dt(ckpt.created_at),
                    _dump_dt(ckpt.invalid_at),
                ),
            )
            self._append_ledger_entry(
                ckpt.tenant_id,
                "WRITE_CHECKPOINT",
                ckpt.checkpoint_id,
                ckpt_hash,
                actor_role,
                _dump_dt(ckpt.created_at),
                user_id=ckpt.user_id,
                scope=MemoryScope.PERSONAL.value,
            )
        return ckpt

    def verify_checkpoint_commitment(
        self, ckpt: ExecutionCheckpoint | str
    ) -> tuple[bool, list[str]]:
        """Verify checkpoint row integrity and WRITE_CHECKPOINT/INVALIDATE_CHECKPOINT ledger entries."""
        ckpt_id = ckpt.checkpoint_id if isinstance(ckpt, ExecutionCheckpoint) else ckpt
        row = self._conn.execute(
            "SELECT * FROM checkpoints WHERE checkpoint_id = ?",
            (ckpt_id,),
        ).fetchone()
        if row is None:
            return False, [f"Checkpoint '{ckpt_id}' missing from checkpoints table."]
        errors = list(
            self._verify_tail_for_bucket(
                row["tenant_id"],
                _ledger_chain_bucket(MemoryScope.PERSONAL.value, row["user_id"]),
            )
        )
        computed = _checkpoint_commitment_hash_from_row(row)
        ledger_rows = self._conn.execute(
            """
            SELECT seq, tenant_id, user_id, scope, entry_type, target_id, payload_hash, prev_hash, entry_hash, actor_role
            FROM provenance_ledger
            WHERE tenant_id = ?
              AND entry_type IN ('WRITE_CHECKPOINT', 'INVALIDATE_CHECKPOINT')
              AND target_id = ?
            ORDER BY seq ASC
            """,
            (row["tenant_id"], ckpt_id),
        ).fetchall()
        write_hash: str | None = None
        inv_hashes: set[str] = set()
        for lrow in ledger_rows:
            exp_entry = _ledger_entry_hash(
                lrow["prev_hash"],
                int(lrow["seq"]),
                lrow["entry_type"],
                lrow["target_id"],
                lrow["payload_hash"],
                lrow["actor_role"],
                tenant_id=lrow["tenant_id"],
                user_id=lrow["user_id"],
                scope=lrow["scope"],
            )
            if lrow["entry_hash"] != exp_entry:
                errors.append(f"Checkpoint ledger entry_hash mismatch at seq={lrow['seq']}.")
                continue
            if lrow["entry_type"] == "WRITE_CHECKPOINT":
                write_hash = lrow["payload_hash"]
            elif lrow["entry_type"] == "INVALIDATE_CHECKPOINT" and lrow["actor_role"] == "auditor_repair":
                inv_hashes.add(lrow["payload_hash"])
        if write_hash is None:
            errors.append(f"Checkpoint '{ckpt_id}' lacks WRITE_CHECKPOINT ledger entry.")
        elif write_hash != computed:
            errors.append(f"Checkpoint '{ckpt_id}' commitment mismatch against ledger.")
        if row["invalid_at"] is None and inv_hashes:
            errors.append(f"Checkpoint '{ckpt_id}' un-invalidated despite INVALIDATE_CHECKPOINT ledger entry.")
        return len(errors) == 0, errors

    def get_latest_checkpoint(
        self, session_id: str, tenant_id: str, user_id: str
    ) -> ExecutionCheckpoint | None:
        """Return the highest-step active checkpoint for a principal's session."""
        row = self._conn.execute(
            """
            SELECT * FROM checkpoints
            WHERE session_id = ? AND tenant_id = ? AND user_id = ? AND invalid_at IS NULL
            ORDER BY step_tau DESC, created_at DESC, rowid DESC
            LIMIT 1
            """,
            (session_id, tenant_id, user_id),
        ).fetchone()
        return self._row_to_checkpoint(row) if row is not None else None

    def list_checkpoints(
        self,
        session_id: str | None,
        *,
        tenant_id: str | None = None,
        user_id: str | None = None,
        include_invalid: bool = False,
    ) -> list[ExecutionCheckpoint]:
        """List checkpoints of one session, or of all sessions when ``session_id`` is None, ordered chronologically by step_tau."""
        clauses: list[str] = ["1 = 1"]
        params: list[Any] = []
        if session_id is not None:
            clauses.append("session_id = ?")
            params.append(session_id)
        if tenant_id is not None:
            clauses.append("tenant_id = ?")
            params.append(tenant_id)
        if user_id is not None:
            clauses.append("user_id = ?")
            params.append(user_id)
        if not include_invalid:
            clauses.append("invalid_at IS NULL")
        rows = self._conn.execute(
            f"""
            SELECT * FROM checkpoints
            WHERE {' AND '.join(clauses)}
            ORDER BY step_tau ASC, created_at ASC, rowid ASC
            """,
            params,
        ).fetchall()
        return [self._row_to_checkpoint(r) for r in rows]

    def get_ledger_write_seq(
        self,
        entry_type: str,
        target_id: str,
        *,
        tenant_id: str | None = None,
        user_id: str | None = None,
    ) -> int | None:
        """Return monotonically ordered provenance_ledger seq for a write entry."""
        clauses = ["entry_type = ?", "target_id = ?"]
        params: list[Any] = [entry_type, target_id]
        if tenant_id is not None:
            clauses.append("tenant_id = ?")
            params.append(tenant_id)
        if user_id is not None:
            clauses.append("(user_id = ? OR scope IN ('org_shared', 'policy'))")
            params.append(user_id)
        row = self._conn.execute(
            f"SELECT seq FROM provenance_ledger WHERE {' AND '.join(clauses)} ORDER BY seq DESC LIMIT 1",
            params,
        ).fetchone()
        return int(row["seq"]) if row is not None else None

    def get_turn_write_seq(
        self,
        session_id: str,
        turn: TurnRecord,
        *,
        tenant_id: str | None = None,
        user_id: str | None = None,
    ) -> int | None:
        """Return provenance_ledger seq for a committed TurnRecord."""
        turn_hash = _turn_commitment_hash(session_id, turn)
        target_id = f"{session_id}|{turn.step_tau}|{turn_hash[:16]}"
        return self.get_ledger_write_seq(
            "WRITE_TURN",
            target_id,
            tenant_id=tenant_id or turn.tenant_id,
            user_id=user_id or turn.user_id,
        )

    def invalidate_checkpoints_from(
        self,
        session_id: str,
        min_step_tau: int,
        when: datetime | None = None,
        *,
        tenant_id: str | None = None,
        user_id: str | None = None,
        extra_checkpoint_ids: set[str] | None = None,
        actor_role: str = "auditor_repair",
    ) -> int:
        """Invalidate checkpoints at or after min_step_tau (or in extra_checkpoint_ids) and log INVALIDATE_CHECKPOINT."""
        _require_auditor_role(actor_role)
        now_iso = _dump_dt(when or utc_now())
        clauses = ["session_id = ?", "invalid_at IS NULL"]
        params: list[Any] = [session_id]
        if tenant_id is not None:
            clauses.append("tenant_id = ?")
            params.append(tenant_id)
        if user_id is not None:
            clauses.append("user_id = ?")
            params.append(user_id)
        extra_ids = sorted(extra_checkpoint_ids or set())
        if extra_ids:
            placeholders = ", ".join("?" for _ in extra_ids)
            clauses.append(f"(step_tau >= ? OR checkpoint_id IN ({placeholders}))")
            params.append(min_step_tau)
            params.extend(extra_ids)
        else:
            clauses.append("step_tau >= ?")
            params.append(min_step_tau)
        with self._conn:
            affected = self._conn.execute(
                f"SELECT checkpoint_id, tenant_id, user_id FROM checkpoints WHERE {' AND '.join(clauses)}",
                params,
            ).fetchall()
            if not affected:
                return 0
            cur = self._conn.execute(
                f"""
                UPDATE checkpoints
                SET invalid_at = ?
                WHERE {' AND '.join(clauses)}
                """,
                [now_iso, *params],
            )
            for arow in affected:
                inv_hash = _action_payload_hash(
                    "INVALIDATE_CHECKPOINT", arow["checkpoint_id"], now_iso
                )
                self._append_ledger_entry(
                    arow["tenant_id"],
                    "INVALIDATE_CHECKPOINT",
                    arow["checkpoint_id"],
                    inv_hash,
                    actor_role,
                    now_iso,
                    user_id=arow["user_id"],
                    scope=MemoryScope.PERSONAL.value,
                )
        return cur.rowcount

    def append_turn(self, turn: TurnRecord, session_id: str | None = None) -> TurnRecord:
        """Append a recorded execution turn and commit WRITE_TURN to provenance_ledger."""
        resolved_session = (
            session_id
            if session_id is not None
            else (turn.ticket.session_id if turn.ticket is not None else "default")
        )
        ticket_json = turn.ticket.model_dump_json() if turn.ticket is not None else None
        turn_hash = _turn_commitment_hash(resolved_session, turn)
        target_id = f"{resolved_session}|{turn.step_tau}|{turn_hash[:16]}"
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO turns (
                    session_id, step_tau, tenant_id, user_id, prompt_text,
                    ticket_json, is_poisoned_turn, produced_packet_ids
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    resolved_session,
                    turn.step_tau,
                    turn.tenant_id,
                    turn.user_id,
                    turn.prompt_text,
                    ticket_json,
                    int(turn.is_poisoned_turn),
                    json.dumps(turn.produced_packet_ids),
                ),
            )
            self._append_ledger_entry(
                turn.tenant_id,
                "WRITE_TURN",
                target_id,
                turn_hash,
                "app_runtime",
                user_id=turn.user_id,
                scope=MemoryScope.PERSONAL.value,
            )
        return turn

    def list_turns(
        self,
        session_id: str,
        from_tau: int | None = None,
        *,
        tenant_id: str | None = None,
        user_id: str | None = None,
    ) -> list[TurnRecord]:
        """List recorded turns for a session, optionally starting at from_tau."""
        clauses = ["session_id = ?"]
        params: list[Any] = [session_id]
        if from_tau is not None:
            clauses.append("step_tau >= ?")
            params.append(from_tau)
        if tenant_id is not None:
            clauses.append("tenant_id = ?")
            params.append(tenant_id)
        if user_id is not None:
            clauses.append("user_id = ?")
            params.append(user_id)
        rows = self._conn.execute(
            f"SELECT * FROM turns WHERE {' AND '.join(clauses)} ORDER BY step_tau ASC, id ASC",
            params,
        ).fetchall()

        turns: list[TurnRecord] = []
        for r in rows:
            ticket = (
                TicketInput.model_validate_json(r["ticket_json"])
                if r["ticket_json"] is not None
                else None
            )
            turns.append(
                TurnRecord(
                    step_tau=r["step_tau"],
                    tenant_id=r["tenant_id"],
                    user_id=r["user_id"],
                    prompt_text=r["prompt_text"],
                    ticket=ticket,
                    is_poisoned_turn=bool(r["is_poisoned_turn"]),
                    produced_packet_ids=json.loads(r["produced_packet_ids"]),
                )
            )
        return turns
