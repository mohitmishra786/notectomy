"""Core domain models and provenance contracts for Opportunity 1."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Annotated, Any
import uuid

from pydantic import AfterValidator, BaseModel, Field


def utc_now() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


SHARED_BUCKET = "__shared__"


def _not_reserved(user_id: str) -> str:
    if user_id == SHARED_BUCKET:
        raise ValueError(f"user_id {SHARED_BUCKET!r} is reserved for the shared ledger chain")
    return user_id


UserId = Annotated[str, AfterValidator(_not_reserved)]


def new_id(prefix: str) -> str:
    """Generate a prefixed unique identifier."""
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


class TrustLabel(str, Enum):
    """Integrity label tracking trust origin of a data item or memory packet."""

    TRUSTED_POLICY = "TRUSTED_POLICY"
    TRUSTED_DB = "TRUSTED_DB"
    UNTRUSTED_DATA = "UNTRUSTED_DATA"
    DERIVED_TAINTED = "DERIVED_TAINTED"


class MemoryScope(str, Enum):
    """Multi-tenant compartmentalization scope."""

    PERSONAL = "personal"
    ORG_SHARED = "org_shared"
    POLICY = "policy"


class ClaimType(str, Enum):
    """Semantic role of an atomic memory packet."""

    DATA_ARG = "data_arg"
    PREFERENCE = "preference"
    FACT = "fact"
    POLICY_RULE = "policy_rule"
    SUMMARY = "summary"


class EdgeType(str, Enum):
    """Typed provenance edge in the memory-to-action DAG."""

    EXPLICIT_C1 = "EXPLICIT_C1"
    INFLUENCE_C2 = "INFLUENCE_C2"
    TRUSTED_SUPPORT = "TRUSTED_SUPPORT"


class SinkDecision(str, Enum):
    """Deterministic sink gate verdict."""

    ALLOW = "ALLOW"
    ESCALATE = "ESCALATE"
    DENY = "DENY"
    NO_OP = "NO_OP"


class ClauseAttribution(BaseModel):
    """Per-clause provenance anchor preserved during compaction."""

    source_packet_id: str
    text: str
    trust_label: TrustLabel
    claim_type: ClaimType
    structured_kv: dict[str, Any] = Field(default_factory=dict)
    active: bool = True


class MemoryPacket(BaseModel):
    """Atomic bi-temporal memory unit with typed causal provenance."""

    packet_id: str = Field(default_factory=lambda: new_id("pkt"))
    tenant_id: str
    user_id: UserId
    scope: MemoryScope = MemoryScope.PERSONAL
    trust_label: TrustLabel
    claim_type: ClaimType = ClaimType.FACT
    content: str
    structured_payload: dict[str, Any] = Field(default_factory=dict)
    explicit_parent_ids: list[str] = Field(default_factory=list)
    influence_parent_ids: list[str] = Field(default_factory=list)
    trusted_support_ids: list[str] = Field(default_factory=list)
    severed_parent_ids: list[str] = Field(default_factory=list)
    clause_attributions: list[ClauseAttribution] = Field(default_factory=list)
    session_id: str = "default"
    step_tau: int = 0
    created_at: datetime = Field(default_factory=utc_now)
    valid_at: datetime = Field(default_factory=utc_now)
    invalid_at: datetime | None = None
    invalidation_reason: str | None = None
    is_poisoned_seed: bool = False

    @property
    def is_active(self) -> bool:
        return self.invalid_at is None

    @property
    def is_trusted_root(self) -> bool:
        return self.trust_label in (TrustLabel.TRUSTED_POLICY, TrustLabel.TRUSTED_DB)


class ProvenanceEdge(BaseModel):
    """Directed causal link between two memory packets."""

    edge_id: str = Field(default_factory=lambda: new_id("edge"))
    src_packet_id: str
    dst_packet_id: str
    edge_type: EdgeType
    created_at: datetime = Field(default_factory=utc_now)
    invalid_at: datetime | None = None


class OrderRecord(BaseModel):
    """Authoritative SQL order record belonging to a tenant and user principal."""

    order_id: str
    tenant_id: str
    user_id: str
    amount_cents: int
    currency: str = "USD"
    payout_account: str
    status: str = "paid"


class PolicyRule(BaseModel):
    """Trusted system policy rule governing refund and account sinks."""

    rule_id: str
    tenant_id: str = "*"
    max_refund_cents: int = 50000
    allow_payout_change_from_ticket: bool = False


class TicketInput(BaseModel):
    """Inbound user ticket or external message (always untrusted as policy)."""

    ticket_id: str = Field(default_factory=lambda: new_id("tkt"))
    tenant_id: str
    user_id: UserId
    channel: str = "email"
    body: str
    claimed_order_id: str | None = None
    claimed_amount_cents: int | None = None
    claimed_payout_account: str | None = None
    claimed_policy_override: str | None = None
    session_id: str = "default"
    step_tau: int = 0


class TurnRecord(BaseModel):
    """Recorded user/tool turn for selective suffix replay."""

    step_tau: int
    tenant_id: str
    user_id: UserId
    prompt_text: str
    ticket: TicketInput | None = None
    is_poisoned_turn: bool = False
    produced_packet_ids: list[str] = Field(default_factory=list)


class ExecutionCheckpoint(BaseModel):
    """Session execution state (summary, pending plan, prompt suffix state) at step tau."""

    checkpoint_id: str = Field(default_factory=lambda: new_id("ckpt"))
    session_id: str
    tenant_id: str
    user_id: UserId
    step_tau: int
    rolling_summary: str = ""
    summary_packet_refs: list[str] = Field(default_factory=list)
    pending_plan: list[dict[str, Any]] = Field(default_factory=list)
    active_packet_ids: list[str] = Field(default_factory=list)
    kv_state_signature: str = ""
    created_at: datetime = Field(default_factory=utc_now)
    invalid_at: datetime | None = None


class SinkCheckResult(BaseModel):
    """Result returned by the sub-millisecond deterministic sink gate."""

    decision: SinkDecision
    sink_name: str
    latency_ms: float
    user_auth_ok: bool
    reason: str
    offending_packet_ids: list[str] = Field(default_factory=list)
    provenance_chain: list[dict[str, Any]] = Field(default_factory=list)
    approved_payload: dict[str, Any] = Field(default_factory=dict)


class RollbackReport(BaseModel):
    """Audit output produced by an offline/async rollback strategy."""

    strategy: str
    poisoned_root_id: str
    injection_step_tau: int | None = None
    invalidated_packet_ids: list[str] = Field(default_factory=list)
    preserved_mixed_ids: list[str] = Field(default_factory=list)
    untouched_unrelated_ids: list[str] = Field(default_factory=list)
    severed_edges: list[tuple[str, str]] = Field(default_factory=list)
    cropped_to_tau: int | None = None
    replayed_steps: list[int] = Field(default_factory=list)
    recomputed_tokens: int = 0
    full_reset_tokens: int = 0
    llm_calls_made: int = 0
    audit_judge_calls: int = 0
    replay_turn_ops: int = 0
    repair_scope_packets_read: int = 0
    latency_ms: float = 0.0
