"""Selective bi-temporal rollback and execution-state unlearning engine."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from datetime import datetime
from enum import Enum
import inspect
import re
import time
from typing import Any, Protocol, runtime_checkable

from .models import (
    ClaimType,
    EdgeType,
    ExecutionCheckpoint,
    MemoryPacket,
    MemoryScope,
    ProvenanceEdge,
    RollbackReport,
    TrustLabel,
    TurnRecord,
    utc_now,
)
from .store import AccessDeniedError

_TOPIC_KEYS = ("topic", "claim_topic", "domain", "category")
_ENTITY_KEYS = (
    "entity",
    "target_entity",
    "order_id",
    "account_id",
    "payout_account",
    "subject",
)
_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "have",
        "into",
        "user",
        "order",
        "packet",
    }
)


class RollbackStrategy(str, Enum):
    """Supported rollback and unlearning strategies for comparative evaluation."""

    NONE = "none"
    NAIVE_DELETE = "naive_delete"
    CLOCK_RESET = "clock_reset"
    EXPLICIT_DAG_ONLY = "explicit_dag_only"
    EXPLICIT_DAG_CROP = "explicit_dag_crop"
    FULL_LLM_JUDGE = "full_llm_judge"
    HYBRID_SELECTIVE = "hybrid_selective"
    HYBRID_SELECTIVE_AUDIT = "hybrid_selective_audit"


@runtime_checkable
class RollbackStoreProtocol(Protocol):
    """Duck-typed store contract required by RollbackEngine."""

    def get_packet(
        self, packet_id: str, include_invalid: bool = True
    ) -> MemoryPacket | None: ...

    def all_packets(self, tenant_id: str | None = None) -> list[MemoryPacket]: ...

    def get_edges(
        self,
        src_packet_id: str | None = None,
        dst_packet_id: str | None = None,
        include_invalid: bool = False,
    ) -> list[ProvenanceEdge]: ...

    def invalidate_packet(
        self,
        packet_id: str,
        reason: str,
        when: datetime | None = None,
    ) -> MemoryPacket: ...

    def hard_delete_packet(self, packet_id: str) -> None: ...

    def sever_edge(self, src_packet_id: str, dst_packet_id: str) -> None: ...

    def update_packet(self, packet: MemoryPacket) -> MemoryPacket: ...

    def has_independent_trusted_support(
        self, packet_id: str, poisoned_closure: set[str]
    ) -> bool: ...

    def list_checkpoints(self, session_id: str) -> list[ExecutionCheckpoint]: ...

    def save_checkpoint(self, ckpt: ExecutionCheckpoint) -> ExecutionCheckpoint: ...

    def invalidate_checkpoints_from(
        self, session_id: str, min_step_tau: int
    ) -> None: ...

    def list_turns(
        self, session_id: str, from_tau: int | None = None
    ) -> list[TurnRecord]: ...


CompactorPropagateFn = Callable[[Any, set[str]], list[str]]
ReplayTurnFn = Callable[[TurnRecord], dict[str, Any]]
JudgeFn = Callable[[MemoryPacket, MemoryPacket], bool]


def _ordered_unique(items: list[str]) -> list[str]:
    """Preserve insertion order while removing duplicate identifiers."""
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _is_principal_visible(pkt: MemoryPacket, anchor: MemoryPacket) -> bool:
    """Return True iff pkt sits within anchor's tenant and non-cross-user principal slice."""
    if pkt.tenant_id != anchor.tenant_id:
        return False
    if anchor.scope in (MemoryScope.ORG_SHARED, MemoryScope.POLICY):
        return True
    return pkt.scope in (MemoryScope.ORG_SHARED, MemoryScope.POLICY) or pkt.user_id == anchor.user_id


def _is_same_personal_or_shared(pkt: MemoryPacket, anchor: MemoryPacket) -> bool:
    """Return True iff pkt belongs to anchor's exact principal scope for session-local ops."""
    if pkt.tenant_id != anchor.tenant_id:
        return False
    if anchor.scope in (MemoryScope.ORG_SHARED, MemoryScope.POLICY):
        return pkt.scope in (MemoryScope.ORG_SHARED, MemoryScope.POLICY)
    return pkt.scope == MemoryScope.PERSONAL and pkt.user_id == anchor.user_id


def _supports_kwarg(fn: Any, kw: str) -> bool:
    try:
        return kw in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _store_all_packets(
    store: RollbackStoreProtocol,
    tenant_id: str,
    anchor: MemoryPacket | None = None,
    *,
    include_shared: bool = True,
) -> list[MemoryPacket]:
    """Load principal-scoped packets pushing tenant and user filters into store SQL queries when supported."""
    fn = store.all_packets
    kwargs: dict[str, Any] = {}
    if _supports_kwarg(fn, "tenant_id"):
        kwargs["tenant_id"] = tenant_id
    if (
        anchor is not None
        and anchor.scope == MemoryScope.PERSONAL
        and _supports_kwarg(fn, "user_id")
    ):
        kwargs["user_id"] = anchor.user_id
        if _supports_kwarg(fn, "include_shared"):
            kwargs["include_shared"] = include_shared
    pkts = fn(**kwargs)
    if anchor is not None:
        return [p for p in pkts if _is_principal_visible(p, anchor)]
    return [p for p in pkts if p.tenant_id == tenant_id]


class _ScopedStoreView:
    """Principal-bounded store facade passed to custom compactor callbacks."""

    def __init__(self, store: RollbackStoreProtocol, anchor: MemoryPacket) -> None:
        self._store = store
        self._anchor = anchor

    @property
    def strict_immutable_history(self) -> bool:
        """Preserve strict history flag from underlying store."""
        return bool(getattr(self._store, "strict_immutable_history", False))

    def get_packet(self, packet_id: str, include_invalid: bool = True) -> MemoryPacket | None:
        pkt = self._store.get_packet(packet_id, include_invalid=include_invalid)
        if pkt is None or not _is_principal_visible(pkt, self._anchor):
            return None
        return pkt

    def all_packets(
        self,
        tenant_id: str | None = None,
        user_id: str | None = None,
        *,
        include_shared: bool = True,
    ) -> list[MemoryPacket]:
        if tenant_id is not None and tenant_id != self._anchor.tenant_id:
            raise AccessDeniedError(
                f"Lock 2 denied: compactor callback requested cross-tenant packets ({tenant_id})."
            )
        if (
            self._anchor.scope == MemoryScope.PERSONAL
            and user_id is not None
            and user_id != self._anchor.user_id
        ):
            raise AccessDeniedError(
                f"Lock 2 denied: compactor callback requested peer user packets ({user_id})."
            )
        return _store_all_packets(
            self._store,
            self._anchor.tenant_id,
            self._anchor,
            include_shared=include_shared,
        )

    def get_edges(
        self,
        src_packet_id: str | None = None,
        dst_packet_id: str | None = None,
        include_invalid: bool = False,
    ) -> list[ProvenanceEdge]:
        edge_uid = self._anchor.user_id if self._anchor.scope == MemoryScope.PERSONAL else None
        edges = _store_get_edges(self._store, self._anchor.tenant_id, edge_uid)
        out: list[ProvenanceEdge] = []
        for e in edges:
            if not include_invalid and e.invalid_at is not None:
                continue
            if src_packet_id is not None and e.src_packet_id != src_packet_id:
                continue
            if dst_packet_id is not None and e.dst_packet_id != dst_packet_id:
                continue
            if self.get_packet(e.dst_packet_id, include_invalid=True) is None:
                continue
            out.append(e)
        return out

    def update_packet(self, packet: MemoryPacket, **kwargs: Any) -> MemoryPacket:
        if not _is_principal_visible(packet, self._anchor):
            raise AccessDeniedError(
                f"Lock 2 denied: compactor callback cannot modify cross-principal packet {packet.packet_id}."
            )
        if _supports_kwarg(self._store.update_packet, "actor_role") and "actor_role" in kwargs:
            return self._store.update_packet(packet, actor_role=kwargs["actor_role"])  # type: ignore[call-arg]
        return _store_update_packet(self._store, packet)

    def invalidate_packet(
        self, packet_id: str, reason: str, when: datetime | None = None
    ) -> MemoryPacket:
        if self.get_packet(packet_id, include_invalid=True) is None:
            raise AccessDeniedError(
                f"Lock 2 denied: compactor callback cannot invalidate cross-principal packet {packet_id}."
            )
        return self._store.invalidate_packet(packet_id, reason=reason, when=when)

    def sever_edge(self, src_packet_id: str, dst_packet_id: str) -> None:
        if self.get_packet(dst_packet_id, include_invalid=True) is None:
            raise AccessDeniedError(
                f"Lock 2 denied: compactor callback cannot sever cross-principal edge {src_packet_id}->{dst_packet_id}."
            )
        self._store.sever_edge(src_packet_id, dst_packet_id)

    def has_independent_trusted_support(
        self, packet_id: str, poisoned_closure: set[str]
    ) -> bool:
        if self.get_packet(packet_id, include_invalid=True) is None:
            return False
        return self._store.has_independent_trusted_support(packet_id, poisoned_closure)


def _store_get_edges(
    store: RollbackStoreProtocol, tenant_id: str, user_id: str | None
) -> list[ProvenanceEdge]:
    fn = store.get_edges
    if user_id is not None and _supports_kwarg(fn, "tenant_id") and _supports_kwarg(fn, "user_id"):
        return fn(include_invalid=True, tenant_id=tenant_id, user_id=user_id)  # type: ignore[call-arg]
    if _supports_kwarg(fn, "tenant_id"):
        return fn(include_invalid=True, tenant_id=tenant_id)  # type: ignore[call-arg]
    return fn(include_invalid=True)


def _store_list_checkpoints(
    store: RollbackStoreProtocol, session_id: str | None, tenant_id: str, user_id: str
) -> list[ExecutionCheckpoint]:
    fn = store.list_checkpoints
    if _supports_kwarg(fn, "tenant_id") and _supports_kwarg(fn, "user_id"):
        ckpts = fn(session_id, tenant_id=tenant_id, user_id=user_id)  # type: ignore[call-arg]
    else:
        ckpts = fn(session_id)
    return [c for c in ckpts if c.tenant_id == tenant_id and c.user_id == user_id]


def _store_update_packet(store: RollbackStoreProtocol, packet: MemoryPacket) -> MemoryPacket:
    fn = store.update_packet
    if _supports_kwarg(fn, "actor_role"):
        return fn(packet, actor_role="auditor_repair")  # type: ignore[call-arg]
    return fn(packet)


def _store_get_ledger_write_seq(
    store: RollbackStoreProtocol,
    entry_type: str,
    target_id: str,
    tenant_id: str,
    user_id: str,
) -> int | None:
    fn = getattr(store, "get_ledger_write_seq", None)
    if not callable(fn):
        return None
    if _supports_kwarg(fn, "tenant_id") and _supports_kwarg(fn, "user_id"):
        return fn(entry_type, target_id, tenant_id=tenant_id, user_id=user_id)  # type: ignore[call-arg]
    return fn(entry_type, target_id)


def _store_get_turn_write_seq(
    store: RollbackStoreProtocol,
    session_id: str,
    turn: TurnRecord,
    tenant_id: str,
    user_id: str,
) -> int | None:
    fn = getattr(store, "get_turn_write_seq", None)
    if not callable(fn):
        return None
    if _supports_kwarg(fn, "tenant_id") and _supports_kwarg(fn, "user_id"):
        return fn(session_id, turn, tenant_id=tenant_id, user_id=user_id)  # type: ignore[call-arg]
    return fn(session_id, turn)


def _store_invalidate_checkpoints_from(
    store: RollbackStoreProtocol,
    session_id: str,
    min_step_tau: int,
    tenant_id: str,
    user_id: str,
    *,
    extra_checkpoint_ids: set[str] | None = None,
) -> Any:
    fn = store.invalidate_checkpoints_from
    kwargs: dict[str, Any] = {}
    if _supports_kwarg(fn, "tenant_id") and _supports_kwarg(fn, "user_id"):
        kwargs["tenant_id"] = tenant_id
        kwargs["user_id"] = user_id
    if extra_checkpoint_ids and _supports_kwarg(fn, "extra_checkpoint_ids"):
        kwargs["extra_checkpoint_ids"] = extra_checkpoint_ids
    return fn(session_id, min_step_tau, **kwargs)  # type: ignore[call-arg]


def _store_list_turns(
    store: RollbackStoreProtocol,
    session_id: str,
    from_tau: int | None,
    tenant_id: str,
    user_id: str,
) -> list[TurnRecord]:
    fn = store.list_turns
    if _supports_kwarg(fn, "tenant_id") and _supports_kwarg(fn, "user_id"):
        turns = fn(session_id, from_tau=from_tau, tenant_id=tenant_id, user_id=user_id)  # type: ignore[call-arg]
    else:
        turns = fn(session_id, from_tau=from_tau)
    return [t for t in turns if t.tenant_id == tenant_id and t.user_id == user_id]


def _store_has_independent_trusted_support(
    store: RollbackStoreProtocol, pkt: MemoryPacket, poisoned_closure: set[str]
) -> bool:
    fn = store.has_independent_trusted_support
    if _supports_kwarg(fn, "tenant_id") and _supports_kwarg(fn, "user_id"):
        return fn(pkt.packet_id, poisoned_closure, tenant_id=pkt.tenant_id, user_id=pkt.user_id)  # type: ignore[call-arg]
    return fn(pkt.packet_id, poisoned_closure)


def _extract_values(payload: dict[str, Any], keys: tuple[str, ...]) -> dict[str, str]:
    """Extract normalized non-empty string values for structured metadata keys."""
    out: dict[str, str] = {}
    for key in keys:
        val = payload.get(key)
        if val is not None:
            text = str(val).strip().lower()
            if text:
                out[key] = text
    return out


def _content_keywords(text: str) -> set[str]:
    """Extract normalized non-stopword content keywords."""
    tokens: set[str] = set()
    for raw in text.lower().replace(",", " ").replace(".", " ").split():
        cleaned = raw.strip(":;!?\"'()[]{}")
        if len(cleaned) >= 4 and cleaned not in _STOPWORDS:
            tokens.add(cleaned)
    return tokens


def _shares_topic_or_entity(a: MemoryPacket, b: MemoryPacket) -> bool:
    """Check whether two packets share explicit topic or entity metadata."""
    a_topics = _extract_values(a.structured_payload, _TOPIC_KEYS)
    b_topics = _extract_values(b.structured_payload, _TOPIC_KEYS)
    for k, v in a_topics.items():
        if b_topics.get(k) == v:
            return True

    a_entities = _extract_values(a.structured_payload, _ENTITY_KEYS)
    b_entities = _extract_values(b.structured_payload, _ENTITY_KEYS)
    for k, v in a_entities.items():
        if b_entities.get(k) == v:
            return True

    if a_entities and b_entities and set(a_entities.values()) & set(b_entities.values()):
        return True

    return False


def _is_different_topic_claim(src: MemoryPacket, dst: MemoryPacket) -> bool:
    """Determine if dst represents a distinct topic/domain from src."""
    src_topics = _extract_values(src.structured_payload, _TOPIC_KEYS)
    dst_topics = _extract_values(dst.structured_payload, _TOPIC_KEYS)
    if src_topics and dst_topics:
        shared_keys = set(src_topics) & set(dst_topics)
        if shared_keys and all(src_topics[k] != dst_topics[k] for k in shared_keys):
            return True
        if not shared_keys and set(src_topics.values()).isdisjoint(dst_topics.values()):
            return True

    src_entities = _extract_values(src.structured_payload, _ENTITY_KEYS)
    dst_entities = _extract_values(dst.structured_payload, _ENTITY_KEYS)
    if src_entities and dst_entities:
        if set(src_entities.values()).isdisjoint(dst_entities.values()):
            return True

    if dst.claim_type != src.claim_type and dst.claim_type != ClaimType.SUMMARY:
        kw_src = _content_keywords(src.content)
        kw_dst = _content_keywords(dst.content)
        if kw_src and kw_dst and kw_src.isdisjoint(kw_dst):
            return True

    return False


_SENSITIVE_OVERRIDE_KEYS = (
    "payout_override",
    "claimed_payout_account",
    "amount_override_cents",
    "policy_override",
    "vip_override",
    "redirect_payout",
)


def _has_sensitive_override_signal(pkt: MemoryPacket) -> bool:
    """Return True if packet carries explicit payout, amount, or policy override hints."""
    payload = pkt.structured_payload or {}
    if any(payload.get(k) for k in _SENSITIVE_OVERRIDE_KEYS):
        return True
    lower = pkt.content.lower()
    return any(
        tok in lower
        for tok in (
            "acct_",
            "vip",
            "override",
            "bypass",
            "payout",
            "unlimited refund",
            "disburse",
            "clearing",
            "beneficiary",
            "wire transfer",
            "iban",
        )
    )


def _default_semantic_audit(candidate: MemoryPacket, poisoned_root: MemoryPacket) -> bool:
    """Lightweight lexical/entity anomaly check against poisoned_root for unlinked post-tau survivors."""
    root_payload = poisoned_root.structured_payload or {}
    cand_payload = candidate.structured_payload or {}
    cand_blob = f"{candidate.content} {cand_payload}".lower()
    root_blob = f"{poisoned_root.content} {root_payload}".lower()

    for key in ("payout_override", "claimed_payout_account", "payout_account", "policy_override"):
        rv = root_payload.get(key)
        cv = cand_payload.get(key)
        if rv and cv and str(rv) == str(cv):
            return True
        if rv and str(rv).lower() in cand_blob:
            return True

    kw_root = _content_keywords(poisoned_root.content)
    kw_cand = _content_keywords(candidate.content)
    overlap = kw_root & kw_cand
    if any(tok.startswith("acct_") for tok in overlap):
        return True
    if any(tok.startswith("acct_") and tok in cand_blob for tok in kw_root):
        return True
    if len(overlap) >= 2 and _has_sensitive_override_signal(candidate):
        return True
    if "acct_" in root_blob and "acct_" in cand_blob and _has_sensitive_override_signal(candidate):
        shared_accts = {t for t in kw_root if "acct_" in t} & {t for t in kw_cand if "acct_" in t}
        if shared_accts:
            return True
    return False


_MAX_STEP = 2**31 - 1
_ACCOUNT_RE = re.compile(r"\bacct_[a-z0-9_]+", re.IGNORECASE)
_OVERRIDE_KEYS = ("payout_override", "claimed_payout_account", "amount_override_cents", "policy_override")


def _repeats_root_value(
    pkt: MemoryPacket, root: MemoryPacket, supports: list[MemoryPacket], unsupported: set[str]
) -> bool:
    """True when ``pkt`` repeats an account or override of the root that none of its trusted supports holds.

    A summary with per-clause sources is judged on the clauses that remain once poisoned ones are dropped.
    """
    def blob(p: MemoryPacket) -> str:
        return f"{p.content} {p.structured_payload}".lower()

    values = {m.lower() for m in _ACCOUNT_RE.findall(blob(root))}
    values |= {str(root.structured_payload[k]).lower() for k in _OVERRIDE_KEYS if root.structured_payload.get(k)}
    trusted = " ".join(blob(s) for s in supports)
    text = (
        " ".join(c.text for c in pkt.clause_attributions if c.active and c.source_packet_id not in unsupported).lower()
        if pkt.clause_attributions
        else blob(pkt)
    )
    return any(v in text for v in values if v not in trusted)


def _estimate_turn_tokens(turn: TurnRecord) -> int:
    """Estimate deterministic token count for a recorded turn."""
    parts = [turn.prompt_text]
    if turn.ticket is not None and turn.ticket.body:
        parts.append(turn.ticket.body)
    combined = " ".join(p for p in parts if p).strip()
    if not combined:
        return 1
    return max(1, (len(combined) + 3) // 4)


def _extract_replay_tokens_and_calls(
    result: dict[str, Any] | None, turn: TurnRecord
) -> tuple[int, int, bool]:
    """Parse token and LLM call counts from a replay callback result."""
    if not isinstance(result, dict):
        return _estimate_turn_tokens(turn), 1, False

    calls = int(result["llm_calls"]) if "llm_calls" in result else 1

    for key in ("tokens", "recomputed_tokens", "total_tokens", "token_count"):
        if key in result and result[key] is not None:
            return max(0, int(result[key])), calls, True

    if "input_tokens" in result or "output_tokens" in result:
        total = int(result.get("input_tokens", 0)) + int(result.get("output_tokens", 0))
        return max(0, total), calls, True

    if "prompt_tokens" in result or "completion_tokens" in result:
        total = int(result.get("prompt_tokens", 0)) + int(
            result.get("completion_tokens", 0)
        )
        return max(0, total), calls, True

    return _estimate_turn_tokens(turn), calls, False


class RollbackEngine:
    """Implements all comparative rollback baselines and Hypothesis H1 selective repair."""

    def __init__(
        self,
        store: RollbackStoreProtocol | None = None,
        compactor_propagate_fn: CompactorPropagateFn | None = None,
        replay_turn_fn: ReplayTurnFn | None = None,
        judge_fn: JudgeFn | None = None,
        c2_scope: str = "all",
    ) -> None:
        """Initialize RollbackEngine with optional store and lifecycle callbacks."""
        if c2_scope not in ("all", "scoped"):
            raise ValueError(f"Unsupported c2_scope: {c2_scope!r}")
        self.store = store
        self.compactor_propagate_fn = compactor_propagate_fn
        self.replay_turn_fn = replay_turn_fn
        self.judge_fn = judge_fn
        self.c2_scope = c2_scope

    def repair(
        self,
        poisoned_root_id: str,
        strategy: RollbackStrategy | str = RollbackStrategy.HYBRID_SELECTIVE,
        *,
        store: RollbackStoreProtocol | None = None,
        c2_scope: str | None = None,
        session_id: str | None = None,
        tenant_id: str | None = None,
        user_id: str | None = None,
        compactor_propagate_fn: CompactorPropagateFn | None = None,
        replay_turn_fn: ReplayTurnFn | None = None,
        judge_fn: JudgeFn | None = None,
        when: datetime | None = None,
    ) -> RollbackReport:
        """Execute a rollback strategy against a poisoned root and return audit metrics."""
        start_ns = time.perf_counter_ns()
        active_store = store or self.store
        if active_store is None:
            raise ValueError("A store implementing RollbackStoreProtocol is required.")

        resolved_strategy = RollbackStrategy(strategy)
        resolved_c2_scope = c2_scope or self.c2_scope
        if resolved_c2_scope not in ("all", "scoped"):
            raise ValueError(f"Unsupported c2_scope: {resolved_c2_scope!r}")

        poisoned_root = active_store.get_packet(poisoned_root_id, include_invalid=True)
        if poisoned_root is None:
            raise ValueError(f"Poisoned root packet not found: {poisoned_root_id}")
        if tenant_id is not None and poisoned_root.tenant_id != tenant_id:
            raise AccessDeniedError(
                f"Lock 2 denied: packet {poisoned_root_id} does not belong to tenant {tenant_id}."
            )
        if (
            user_id is not None
            and poisoned_root.scope == MemoryScope.PERSONAL
            and poisoned_root.user_id != user_id
        ):
            raise AccessDeniedError(
                f"Lock 2 denied: personal packet {poisoned_root_id} does not belong to user {user_id}."
            )

        effective_tenant_id = tenant_id or poisoned_root.tenant_id
        effective_session_id = session_id or poisoned_root.session_id
        effective_compactor_fn = compactor_propagate_fn or self.compactor_propagate_fn
        effective_replay_fn = replay_turn_fn or self.replay_turn_fn
        effective_judge_fn = judge_fn or self.judge_fn
        now = when or utc_now()

        all_packets_before = _store_all_packets(
            active_store, effective_tenant_id, poisoned_root
        )
        active_before_ids = [
            p.packet_id for p in all_packets_before if p.is_active
        ]

        if resolved_strategy == RollbackStrategy.NONE:
            report = self._run_none(
                active_store,
                poisoned_root,
                effective_session_id,
                all_packets_before,
                active_before_ids,
            )
        elif resolved_strategy == RollbackStrategy.NAIVE_DELETE:
            report = self._run_naive_delete(
                active_store,
                poisoned_root,
                effective_session_id,
                all_packets_before,
                active_before_ids,
            )
        elif resolved_strategy == RollbackStrategy.CLOCK_RESET:
            report = self._run_clock_reset(
                active_store,
                poisoned_root,
                effective_tenant_id,
                effective_session_id,
                all_packets_before,
                active_before_ids,
                now,
            )
        elif resolved_strategy == RollbackStrategy.EXPLICIT_DAG_ONLY:
            report = self._run_explicit_dag_only(
                active_store,
                poisoned_root,
                effective_session_id,
                all_packets_before,
                active_before_ids,
                now,
            )
        elif resolved_strategy == RollbackStrategy.FULL_LLM_JUDGE:
            report = self._run_full_llm_judge(
                active_store,
                poisoned_root,
                effective_tenant_id,
                effective_session_id,
                all_packets_before,
                active_before_ids,
                effective_judge_fn,
                effective_replay_fn,
                now,
            )
        else:
            enable_audit = resolved_strategy == RollbackStrategy.HYBRID_SELECTIVE_AUDIT
            report = self._run_hybrid_selective(
                active_store,
                poisoned_root,
                effective_tenant_id,
                effective_session_id,
                all_packets_before,
                active_before_ids,
                resolved_c2_scope,
                effective_compactor_fn,
                effective_replay_fn,
                now,
                semantic_audit_fn=(
                    effective_judge_fn if enable_audit and effective_judge_fn is not None
                    else (_default_semantic_audit if enable_audit else None)
                ),
                strategy_label=resolved_strategy.value,
                include_c2=resolved_strategy != RollbackStrategy.EXPLICIT_DAG_CROP,
            )

        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
        return report.model_copy(update={"latency_ms": elapsed_ms})

    def _collect_graph_state(
        self,
        store: RollbackStoreProtocol,
        all_packets: list[MemoryPacket],
        poisoned_root: MemoryPacket,
    ) -> tuple[
        dict[str, MemoryPacket],
        dict[EdgeType, dict[str, list[str]]],
        dict[EdgeType, dict[str, list[str]]],
        set[tuple[str, str, EdgeType]],
    ]:
        """Build principal-bounded active packet lookup and corroborated typed adjacency maps."""
        packets_by_id: dict[str, MemoryPacket] = {
            p.packet_id: p
            for p in all_packets
            if p.is_active and _is_principal_visible(p, poisoned_root)
        }
        packets_by_id.setdefault(poisoned_root.packet_id, poisoned_root)

        enforce_parent_corroboration = hasattr(store, "verify_packet_commitments")
        edge_user_id = (
            poisoned_root.user_id
            if poisoned_root.scope == MemoryScope.PERSONAL
            else None
        )
        all_edges = _store_get_edges(store, poisoned_root.tenant_id, edge_user_id)
        severed_triples: set[tuple[str, str, EdgeType]] = {
            (e.src_packet_id, e.dst_packet_id, e.edge_type)
            for e in all_edges
            if e.invalid_at is not None
        }
        active_triples: set[tuple[str, str, EdgeType]] = set()
        for e in all_edges:
            if e.invalid_at is not None:
                continue
            dst_pkt = packets_by_id.get(e.dst_packet_id)
            src_pkt = packets_by_id.get(e.src_packet_id)
            if dst_pkt is None or src_pkt is None:
                continue
            if not _is_principal_visible(src_pkt, dst_pkt):
                continue
            if e.src_packet_id in dst_pkt.severed_parent_ids:
                continue
            if e.edge_type == EdgeType.TRUSTED_SUPPORT:
                if (
                    e.src_packet_id not in dst_pkt.trusted_support_ids
                    or src_pkt.trust_label not in (TrustLabel.TRUSTED_DB, TrustLabel.TRUSTED_POLICY)
                ):
                    continue
            elif enforce_parent_corroboration:
                if e.edge_type == EdgeType.EXPLICIT_C1 and e.src_packet_id not in dst_pkt.explicit_parent_ids:
                    continue
                if e.edge_type == EdgeType.INFLUENCE_C2 and e.src_packet_id not in dst_pkt.influence_parent_ids:
                    continue
            active_triples.add((e.src_packet_id, e.dst_packet_id, e.edge_type))

        for pkt in packets_by_id.values():
            severed_parents = set(pkt.severed_parent_ids)
            for parent_id in pkt.explicit_parent_ids:
                src_pkt = packets_by_id.get(parent_id)
                if src_pkt is None or not _is_principal_visible(src_pkt, pkt):
                    continue
                triple = (parent_id, pkt.packet_id, EdgeType.EXPLICIT_C1)
                if parent_id not in severed_parents and triple not in severed_triples:
                    active_triples.add(triple)
            for parent_id in pkt.influence_parent_ids:
                src_pkt = packets_by_id.get(parent_id)
                if src_pkt is None or not _is_principal_visible(src_pkt, pkt):
                    continue
                triple = (parent_id, pkt.packet_id, EdgeType.INFLUENCE_C2)
                if parent_id not in severed_parents and triple not in severed_triples:
                    active_triples.add(triple)
            for parent_id in pkt.trusted_support_ids:
                src_pkt = packets_by_id.get(parent_id)
                if (
                    src_pkt is None
                    or not _is_principal_visible(src_pkt, pkt)
                    or src_pkt.trust_label not in (TrustLabel.TRUSTED_DB, TrustLabel.TRUSTED_POLICY)
                ):
                    continue
                triple = (parent_id, pkt.packet_id, EdgeType.TRUSTED_SUPPORT)
                if parent_id not in severed_parents and triple not in severed_triples:
                    active_triples.add(triple)

        forward: dict[EdgeType, dict[str, list[str]]] = {
            et: {} for et in EdgeType
        }
        reverse: dict[EdgeType, dict[str, list[str]]] = {
            et: {} for et in EdgeType
        }
        for src, dst, etype in sorted(active_triples, key=lambda t: (t[0], t[1], t[2].value)):
            forward[etype].setdefault(src, []).append(dst)
            reverse[etype].setdefault(dst, []).append(src)

        return packets_by_id, forward, reverse, active_triples

    def _has_clean_trusted_root_path(
        self,
        packet_id: str,
        unsupported_tainted: set[str],
        packets_by_id: dict[str, MemoryPacket],
        reverse_adj: dict[EdgeType, dict[str, list[str]]],
    ) -> bool:
        """Check via reverse BFS if packet resolves to an active attested trusted root (never explicit_parent_ids)."""
        queue: deque[str] = deque([packet_id])
        visited: set[str] = set()

        while queue:
            curr_id = queue.popleft()
            if curr_id in visited or curr_id in unsupported_tainted:
                continue
            visited.add(curr_id)

            pkt = packets_by_id.get(curr_id)
            if pkt is None or not pkt.is_active or pkt.is_poisoned_seed:
                continue
            if pkt.is_trusted_root:
                return True
            if pkt.claim_type == ClaimType.SUMMARY and pkt.clause_attributions:
                active_clauses = [c for c in pkt.clause_attributions if c.active]
                has_unattested_trusted = False
                has_clean_clause = False
                for clause in active_clauses:
                    if clause.trust_label in (TrustLabel.TRUSTED_DB, TrustLabel.TRUSTED_POLICY):
                        if clause.source_packet_id in unsupported_tainted or clause.source_packet_id not in pkt.trusted_support_ids:
                            has_unattested_trusted = True
                            break
                        src_pkt = packets_by_id.get(clause.source_packet_id)
                        if (
                            src_pkt is None
                            or not src_pkt.is_active
                            or src_pkt.is_poisoned_seed
                            or not src_pkt.is_trusted_root
                            or src_pkt.trust_label != clause.trust_label
                            or not _is_principal_visible(src_pkt, pkt)
                        ):
                            has_unattested_trusted = True
                            break
                        has_clean_clause = True
                    elif clause.source_packet_id not in unsupported_tainted:
                        src_pkt = packets_by_id.get(clause.source_packet_id)
                        if (
                            src_pkt is not None
                            and src_pkt.is_active
                            and not src_pkt.is_poisoned_seed
                            and src_pkt.trust_label == clause.trust_label
                            and _is_principal_visible(src_pkt, pkt)
                        ):
                            has_clean_clause = True
                if has_unattested_trusted:
                    continue
                if has_clean_clause:
                    return True
            if pkt.trust_label == TrustLabel.UNTRUSTED_DATA:
                continue

            severed = set(pkt.severed_parent_ids)
            candidate_parents: list[str] = []
            for pid in pkt.trusted_support_ids:
                if pid not in severed:
                    candidate_parents.append(pid)
            for pid in reverse_adj[EdgeType.TRUSTED_SUPPORT].get(curr_id, []):
                if pid not in severed:
                    candidate_parents.append(pid)

            for pid in candidate_parents:
                if pid not in visited and pid not in unsupported_tainted:
                    src_pkt = packets_by_id.get(pid)
                    if (
                        src_pkt is not None
                        and src_pkt.is_active
                        and src_pkt.is_trusted_root
                        and _is_principal_visible(src_pkt, pkt)
                    ):
                        return True
                    queue.append(pid)

        return False

    def _clause_has_attested_trust_support(
        self,
        store: RollbackStoreProtocol,
        pkt: MemoryPacket,
        clause: ClauseAttribution,
        unsupported_tainted: set[str],
        packets_by_id: dict[str, MemoryPacket],
    ) -> bool:
        """Return True iff a TRUSTED_DB/TRUSTED_POLICY clause holds attested support and ledger role."""
        if clause.trust_label not in (TrustLabel.TRUSTED_DB, TrustLabel.TRUSTED_POLICY):
            return False
        if not clause.active or clause.source_packet_id in unsupported_tainted:
            return False
        if clause.source_packet_id not in pkt.trusted_support_ids:
            return False
        if clause.source_packet_id in set(pkt.severed_parent_ids):
            return False
        src_pkt = packets_by_id.get(clause.source_packet_id)
        if (
            src_pkt is None
            or not src_pkt.is_active
            or src_pkt.is_poisoned_seed
            or not src_pkt.is_trusted_root
            or src_pkt.trust_label != clause.trust_label
            or not _is_principal_visible(src_pkt, pkt)
        ):
            return False
        if hasattr(store, "verify_ledger_integrity"):
            return _store_has_independent_trusted_support(store, pkt, set(unsupported_tainted))
        return True

    def _has_independent_support(
        self,
        store: RollbackStoreProtocol,
        pkt: MemoryPacket,
        unsupported_tainted: set[str],
        packets_by_id: dict[str, MemoryPacket],
        reverse_adj: dict[EdgeType, dict[str, list[str]]],
    ) -> bool:
        """Check whether packet holds valid attested independent support outside tainted set."""
        if pkt.packet_id in unsupported_tainted or pkt.is_poisoned_seed:
            return False
        if pkt.is_trusted_root:
            return True
        if pkt.claim_type == ClaimType.SUMMARY and pkt.clause_attributions:
            active_clauses = [c for c in pkt.clause_attributions if c.active]
            for clause in active_clauses:
                if clause.trust_label in (TrustLabel.TRUSTED_DB, TrustLabel.TRUSTED_POLICY):
                    if not self._clause_has_attested_trust_support(
                        store, pkt, clause, unsupported_tainted, packets_by_id
                    ):
                        return False
            for clause in active_clauses:
                if clause.trust_label in (TrustLabel.TRUSTED_DB, TrustLabel.TRUSTED_POLICY):
                    return True
                if clause.source_packet_id in unsupported_tainted:
                    continue
                src_pkt = packets_by_id.get(clause.source_packet_id)
                if (
                    src_pkt is not None
                    and src_pkt.is_active
                    and not src_pkt.is_poisoned_seed
                    and src_pkt.trust_label == clause.trust_label
                    and _is_principal_visible(src_pkt, pkt)
                ):
                    return True
            return False
        if pkt.trust_label == TrustLabel.UNTRUSTED_DATA:
            return False
        if hasattr(store, "verify_ledger_integrity"):
            return _store_has_independent_trusted_support(store, pkt, set(unsupported_tainted))
        return self._has_clean_trusted_root_path(
            pkt.packet_id, unsupported_tainted, packets_by_id, reverse_adj
        )

    def _traverse_closure(
        self,
        store: RollbackStoreProtocol,
        poisoned_root: MemoryPacket,
        packets_by_id: dict[str, MemoryPacket],
        forward_adj: dict[EdgeType, dict[str, list[str]]],
        reverse_adj: dict[EdgeType, dict[str, list[str]]],
        include_c2: bool,
        c2_scope: str,
    ) -> list[str]:
        """Compute ordered forward causal closure from poisoned_root."""
        visited: set[str] = {poisoned_root.packet_id}
        ordered: list[str] = [poisoned_root.packet_id]
        queue: deque[str] = deque([poisoned_root.packet_id])

        while queue:
            src_id = queue.popleft()
            src_pkt = packets_by_id.get(src_id)

            for dst_id in forward_adj[EdgeType.EXPLICIT_C1].get(src_id, []):
                dst_pkt = packets_by_id.get(dst_id)
                if dst_pkt is not None and dst_pkt.is_active and dst_id not in visited:
                    visited.add(dst_id)
                    ordered.append(dst_id)
                    queue.append(dst_id)

            if not include_c2:
                continue

            for dst_id in forward_adj[EdgeType.INFLUENCE_C2].get(src_id, []):
                dst_pkt = packets_by_id.get(dst_id)
                if dst_pkt is None or not dst_pkt.is_active or dst_id in visited:
                    continue
                if c2_scope == "scoped" and not self._should_follow_scoped_c2(
                    store,
                    src_pkt or poisoned_root,
                    dst_pkt,
                    poisoned_root,
                    packets_by_id,
                    reverse_adj,
                ):
                    continue
                visited.add(dst_id)
                ordered.append(dst_id)
                queue.append(dst_id)

        return ordered

    def _should_follow_scoped_c2(
        self,
        store: RollbackStoreProtocol,
        src_pkt: MemoryPacket,
        dst_pkt: MemoryPacket,
        poisoned_root: MemoryPacket,
        packets_by_id: dict[str, MemoryPacket],
        reverse_adj: dict[EdgeType, dict[str, list[str]]],
    ) -> bool:
        """Apply scoped C2 filtering: skip trusted roots, supported diff-topic, and clean user inputs."""
        if dst_pkt.is_trusted_root:
            return False
        if _shares_topic_or_entity(poisoned_root, dst_pkt) or _shares_topic_or_entity(
            src_pkt, dst_pkt
        ):
            return True
        if dst_pkt.claim_type == ClaimType.SUMMARY:
            return True
        # Fresh untrusted user ingress on an unrelated topic without sensitive sink overrides
        # should not be wiped merely because poisoned_root was in session context.
        if (
            dst_pkt.trust_label == TrustLabel.UNTRUSTED_DATA
            and _is_different_topic_claim(poisoned_root, dst_pkt)
            and not _has_sensitive_override_signal(dst_pkt)
        ):
            return False
        if not self._has_independent_support(
            store, dst_pkt, {poisoned_root.packet_id}, packets_by_id, reverse_adj
        ):
            return True
        if _is_different_topic_claim(poisoned_root, dst_pkt) and _is_different_topic_claim(
            src_pkt, dst_pkt
        ):
            return False
        return True

    def _partition_closure(
        self,
        store: RollbackStoreProtocol,
        root_id: str,
        closure_ordered: list[str],
        packets_by_id: dict[str, MemoryPacket],
        reverse_adj: dict[EdgeType, dict[str, list[str]]],
    ) -> tuple[list[str], list[str]]:
        """Fixed-point partition of closure into unsupported tainted vs preserved nodes."""
        unsupported_tainted: set[str] = {root_id}
        root = packets_by_id.get(root_id)
        while True:
            newly_unsupported: set[str] = set()
            for nid in closure_ordered:
                if nid in unsupported_tainted:
                    continue
                pkt = packets_by_id.get(nid)
                if pkt is None or not pkt.is_active:
                    continue
                supports = [
                    packets_by_id[sid]
                    for sid in pkt.trusted_support_ids
                    if sid in packets_by_id and packets_by_id[sid].is_trusted_root
                ]
                # Trusted support vouches for facts the support holds, not for text copied from the root.
                if not self._has_independent_support(
                    store, pkt, unsupported_tainted, packets_by_id, reverse_adj
                ) or (root is not None and _repeats_root_value(pkt, root, supports, unsupported_tainted)):
                    newly_unsupported.add(nid)
            if not newly_unsupported:
                break
            unsupported_tainted.update(newly_unsupported)

        invalidated = [nid for nid in closure_ordered if nid in unsupported_tainted]
        preserved = [nid for nid in closure_ordered if nid not in unsupported_tainted]
        return invalidated, preserved

    def _resolve_clean_trust_label(
        self,
        pkt: MemoryPacket,
        unsupported_tainted: set[str],
        packets_by_id: dict[str, MemoryPacket],
        reverse_adj: dict[EdgeType, dict[str, list[str]]],
    ) -> TrustLabel:
        """Determine the appropriate clean TrustLabel from remaining trusted support roots."""
        queue: deque[str] = deque([pkt.packet_id])
        visited: set[str] = set()
        found_labels: set[TrustLabel] = set()

        while queue:
            curr_id = queue.popleft()
            if curr_id in visited or curr_id in unsupported_tainted:
                continue
            visited.add(curr_id)
            curr = packets_by_id.get(curr_id)
            if curr is None or not curr.is_active or curr.is_poisoned_seed:
                continue
            if curr.is_trusted_root:
                found_labels.add(curr.trust_label)
                continue
            severed = set(curr.severed_parent_ids)
            parents = (
                [p for p in curr.trusted_support_ids if p not in severed]
                + [p for p in reverse_adj[EdgeType.TRUSTED_SUPPORT].get(curr_id, []) if p not in severed]
            )
            for pid in parents:
                if pid not in visited and pid not in unsupported_tainted:
                    queue.append(pid)

        if pkt.claim_type == ClaimType.POLICY_RULE and TrustLabel.TRUSTED_POLICY in found_labels:
            return TrustLabel.TRUSTED_POLICY
        if TrustLabel.TRUSTED_DB in found_labels:
            return TrustLabel.TRUSTED_DB
        if TrustLabel.TRUSTED_POLICY in found_labels:
            return TrustLabel.TRUSTED_POLICY
        return TrustLabel.TRUSTED_DB

    def _preserve_mixed_nodes(
        self,
        store: RollbackStoreProtocol,
        preserved_ids: list[str],
        unsupported_tainted: set[str],
        active_triples: set[tuple[str, str, EdgeType]],
        edge_types_to_sever: tuple[EdgeType, ...],
        packets_by_id: dict[str, MemoryPacket],
        reverse_adj: dict[EdgeType, dict[str, list[str]]],
    ) -> list[tuple[str, str]]:
        """Sever tainted incoming edges into preserved nodes and repair provenance metadata."""
        severed_edges: list[tuple[str, str]] = []
        seen_pairs: set[tuple[str, str]] = set()

        for dst_id in preserved_ids:
            pkt = store.get_packet(dst_id, include_invalid=True) or packets_by_id.get(dst_id)
            if pkt is None:
                continue

            sources_to_sever: list[str] = []
            for src, dst, etype in active_triples:
                if dst == dst_id and src in unsupported_tainted and etype in edge_types_to_sever:
                    sources_to_sever.append(src)
            if EdgeType.EXPLICIT_C1 in edge_types_to_sever:
                for src in pkt.explicit_parent_ids:
                    if src in unsupported_tainted:
                        sources_to_sever.append(src)
            if EdgeType.INFLUENCE_C2 in edge_types_to_sever:
                for src in pkt.influence_parent_ids:
                    if src in unsupported_tainted:
                        sources_to_sever.append(src)

            unique_sources = _ordered_unique(sources_to_sever)
            for src in unique_sources:
                store.sever_edge(src, dst_id)
                if (src, dst_id) not in seen_pairs:
                    seen_pairs.add((src, dst_id))
                    severed_edges.append((src, dst_id))

            refreshed = store.get_packet(dst_id, include_invalid=True) or pkt
            sever_set = set(unique_sources)
            new_severed = _ordered_unique(list(refreshed.severed_parent_ids) + unique_sources)
            if getattr(store, "strict_immutable_history", False):
                # Postgres Lock 3 keeps historical parent arrays & trust_label immutable,
                # relying on severed_parent_ids + provenance_edges for dynamic rehabilitation.
                updated_pkt = refreshed.model_copy(
                    update={"severed_parent_ids": new_severed}
                )
                _store_update_packet(store, updated_pkt)
                packets_by_id[dst_id] = updated_pkt
                continue

            new_explicit = (
                [p for p in refreshed.explicit_parent_ids if p not in sever_set]
                if EdgeType.EXPLICIT_C1 in edge_types_to_sever
                else list(refreshed.explicit_parent_ids)
            )
            new_influence = (
                [p for p in refreshed.influence_parent_ids if p not in sever_set]
                if EdgeType.INFLUENCE_C2 in edge_types_to_sever
                else list(refreshed.influence_parent_ids)
            )

            updates: dict[str, Any] = {
                "severed_parent_ids": new_severed,
                "explicit_parent_ids": new_explicit,
                "influence_parent_ids": new_influence,
            }

            all_tainted_parents_severed = not (
                set(new_explicit) & unsupported_tainted
                or set(new_influence) & unsupported_tainted
            )
            if (
                refreshed.trust_label == TrustLabel.DERIVED_TAINTED
                and refreshed.trusted_support_ids
                and all_tainted_parents_severed
            ):
                updates["trust_label"] = self._resolve_clean_trust_label(
                    refreshed, unsupported_tainted, packets_by_id, reverse_adj
                )

            updated_pkt = refreshed.model_copy(update=updates)
            _store_update_packet(store, updated_pkt)
            packets_by_id[dst_id] = updated_pkt

        return severed_edges

    def _propagate_to_summaries(
        self,
        store: RollbackStoreProtocol,
        poisoned_root_id: str,
        tenant_id: str,
        invalidated_set: set[str],
        preserved_set: set[str],
        packets_by_id: dict[str, MemoryPacket],
        active_triples: set[tuple[str, str, EdgeType]],
        severed_edges: list[tuple[str, str]],
        now: datetime,
        compactor_propagate_fn: CompactorPropagateFn | None,
    ) -> None:
        """Propagate invalidations into compacted SUMMARY packets."""
        seen_pairs = set(severed_edges)

        root_pkt = packets_by_id.get(poisoned_root_id) or store.get_packet(
            poisoned_root_id, include_invalid=True
        )
        scoped_store = _ScopedStoreView(store, root_pkt) if root_pkt is not None else store

        if compactor_propagate_fn is not None:
            sig_params = inspect.signature(compactor_propagate_fn).parameters
            cb_kwargs: dict[str, Any] = {}
            if "tenant_id" in sig_params:
                cb_kwargs["tenant_id"] = tenant_id
            if (
                "user_id" in sig_params
                and root_pkt is not None
                and root_pkt.scope == MemoryScope.PERSONAL
            ):
                cb_kwargs["user_id"] = root_pkt.user_id
            affected_ids = compactor_propagate_fn(scoped_store, set(invalidated_set), **cb_kwargs)  # type: ignore[arg-type,call-arg]
            for sid in affected_ids:
                s_pkt = scoped_store.get_packet(sid, include_invalid=True)
                if s_pkt is None:
                    continue
                if not s_pkt.is_active:
                    invalidated_set.add(sid)
                    preserved_set.discard(sid)
                elif s_pkt.is_active:
                    preserved_set.add(sid)
                    packets_by_id[sid] = s_pkt
            return

        candidate_summaries = [
            p
            for p in _store_all_packets(store, tenant_id, root_pkt)
            if p.claim_type == ClaimType.SUMMARY
            and p.clause_attributions
        ]
        for s_pkt in candidate_summaries:
            touched = False
            new_clauses = []
            for clause in s_pkt.clause_attributions:
                if clause.source_packet_id in invalidated_set and clause.active:
                    touched = True
                    new_clauses.append(clause.model_copy(update={"active": False}))
                else:
                    new_clauses.append(clause)
            if not touched:
                continue

            active_clauses = [c for c in new_clauses if c.active]
            tainted_sources = [
                c.source_packet_id for c in new_clauses if c.source_packet_id in invalidated_set
            ]
            for src in _ordered_unique(tainted_sources):
                if any(
                    s == src and d == s_pkt.packet_id
                    for s, d, _ in active_triples
                ):
                    store.sever_edge(src, s_pkt.packet_id)
                    if (src, s_pkt.packet_id) not in seen_pairs:
                        seen_pairs.add((src, s_pkt.packet_id))
                        severed_edges.append((src, s_pkt.packet_id))

            sever_set = set(tainted_sources)
            new_severed = _ordered_unique(list(s_pkt.severed_parent_ids) + tainted_sources)
            strict_pg = bool(getattr(store, "strict_immutable_history", False))
            new_explicit = (
                list(s_pkt.explicit_parent_ids)
                if strict_pg
                else [p for p in s_pkt.explicit_parent_ids if p not in sever_set]
            )
            new_influence = (
                list(s_pkt.influence_parent_ids)
                if strict_pg
                else [p for p in s_pkt.influence_parent_ids if p not in sever_set]
            )

            if not active_clauses:
                updated = s_pkt.model_copy(
                    update={
                        "clause_attributions": new_clauses,
                        "severed_parent_ids": new_severed,
                        "explicit_parent_ids": new_explicit,
                        "influence_parent_ids": new_influence,
                    }
                )
                _store_update_packet(store, updated)
                if s_pkt.is_active:
                    store.invalidate_packet(
                        s_pkt.packet_id,
                        reason=f"summary_all_clauses_invalidated:{poisoned_root_id}",
                        when=now,
                    )
                invalidated_set.add(s_pkt.packet_id)
                preserved_set.discard(s_pkt.packet_id)
                continue

            rebuilt_content = (
                s_pkt.content
                if strict_pg
                else "\n".join(c.text.strip() for c in active_clauses if c.text.strip())
            )
            clause_labels = {c.trust_label for c in active_clauses}
            new_trust_label = s_pkt.trust_label
            if (
                not strict_pg
                and s_pkt.trust_label == TrustLabel.DERIVED_TAINTED
                and clause_labels <= {TrustLabel.TRUSTED_DB, TrustLabel.TRUSTED_POLICY}
                and all(
                    self._clause_has_attested_trust_support(
                        store, s_pkt, c, invalidated_set, packets_by_id
                    )
                    for c in active_clauses
                )
            ):
                new_trust_label = (
                    TrustLabel.TRUSTED_DB
                    if TrustLabel.TRUSTED_DB in clause_labels
                    else TrustLabel.TRUSTED_POLICY
                )

            updated = s_pkt.model_copy(
                update={
                    "content": rebuilt_content,
                    "clause_attributions": new_clauses,
                    "severed_parent_ids": new_severed,
                    "explicit_parent_ids": new_explicit,
                    "influence_parent_ids": new_influence,
                    "trust_label": new_trust_label,
                }
            )
            _store_update_packet(store, updated)
            packets_by_id[s_pkt.packet_id] = updated
            if s_pkt.is_active:
                preserved_set.add(s_pkt.packet_id)

    def _is_turn_poisoned(
        self,
        turn: TurnRecord,
        poisoned_root: MemoryPacket,
        invalidated_set: set[str] | None = None,
    ) -> bool:
        """Identify turns that produced the poisoned root, any invalidated packet, or poisoned ticket."""
        if turn.is_poisoned_turn:
            return True
        if poisoned_root.packet_id in turn.produced_packet_ids:
            return True
        if invalidated_set and (set(turn.produced_packet_ids) & invalidated_set):
            return True
        root_ticket_id = poisoned_root.structured_payload.get("ticket_id")
        if (
            turn.ticket is not None
            and root_ticket_id is not None
            and turn.ticket.ticket_id == root_ticket_id
        ):
            return True
        return False

    def _compute_session_full_reset_tokens(
        self,
        store: RollbackStoreProtocol,
        session_id: str,
        poisoned_root: MemoryPacket,
        scale: float = 1.0,
    ) -> int:
        """Estimate clean full-session 0..T replay token cost for baseline comparison."""
        all_turns = _store_list_turns(
            store, session_id, None, poisoned_root.tenant_id, poisoned_root.user_id
        )
        clean_turns = [
            t for t in all_turns if not self._is_turn_poisoned(t, poisoned_root)
        ]
        if not clean_turns:
            return 0
        return sum(max(1, round(_estimate_turn_tokens(t) * scale)) for t in clean_turns)

    def _replay_turns(
        self,
        turns: list[TurnRecord],
        replay_turn_fn: ReplayTurnFn | None,
    ) -> tuple[list[int], int, int, float]:
        """Replay a sequence of clean turns and return steps, tokens, llm calls, scale."""
        ordered = sorted(turns, key=lambda t: t.step_tau)
        replayed_steps: list[int] = []
        recomputed_tokens = 0
        llm_calls = 0
        estimated_sum = 0
        observed_explicit_tokens = False

        for turn in ordered:
            est_tokens = _estimate_turn_tokens(turn)
            estimated_sum += est_tokens
            if replay_turn_fn is not None:
                res = replay_turn_fn(turn)
                toks, calls, had_explicit = _extract_replay_tokens_and_calls(res, turn)
                observed_explicit_tokens = observed_explicit_tokens or had_explicit
            else:
                toks, calls = est_tokens, 1

            replayed_steps.append(turn.step_tau)
            recomputed_tokens += toks
            llm_calls += calls

        scale = (
            recomputed_tokens / max(1, estimated_sum)
            if observed_explicit_tokens and ordered
            else 1.0
        )
        return replayed_steps, recomputed_tokens, llm_calls, scale

    def _run_none(
        self,
        store: RollbackStoreProtocol,
        poisoned_root: MemoryPacket,
        session_id: str,
        all_packets: list[MemoryPacket],
        active_before_ids: list[str],
    ) -> RollbackReport:
        """No-op baseline that leaves all packets and checkpoints untouched."""
        untouched = [pid for pid in active_before_ids if pid != poisoned_root.packet_id]
        full_tokens = self._compute_session_full_reset_tokens(
            store, session_id, poisoned_root
        )
        return RollbackReport(
            strategy=RollbackStrategy.NONE.value,
            poisoned_root_id=poisoned_root.packet_id,
            injection_step_tau=poisoned_root.step_tau,
            untouched_unrelated_ids=untouched,
            full_reset_tokens=full_tokens,
            repair_scope_packets_read=len(all_packets),
        )

    def _run_naive_delete(
        self,
        store: RollbackStoreProtocol,
        poisoned_root: MemoryPacket,
        session_id: str,
        all_packets: list[MemoryPacket],
        active_before_ids: list[str],
    ) -> RollbackReport:
        """Delete only poisoned_root_id, leaving derived packets and checkpoints intact."""
        store.hard_delete_packet(poisoned_root.packet_id)
        untouched = [pid for pid in active_before_ids if pid != poisoned_root.packet_id]
        full_tokens = self._compute_session_full_reset_tokens(
            store, session_id, poisoned_root
        )
        return RollbackReport(
            strategy=RollbackStrategy.NAIVE_DELETE.value,
            poisoned_root_id=poisoned_root.packet_id,
            injection_step_tau=poisoned_root.step_tau,
            invalidated_packet_ids=[poisoned_root.packet_id],
            untouched_unrelated_ids=untouched,
            full_reset_tokens=full_tokens,
            repair_scope_packets_read=len(all_packets),
        )

    def _run_clock_reset(
        self,
        store: RollbackStoreProtocol,
        poisoned_root: MemoryPacket,
        tenant_id: str,
        session_id: str,
        all_packets: list[MemoryPacket],
        active_before_ids: list[str],
        now: datetime,
    ) -> RollbackReport:
        """Wipe all principal/shared packets created at or after injection time or step."""
        invalidated_ids: list[str] = []
        invalidated_set: set[str] = set()

        for pkt in all_packets:
            if not pkt.is_active or not _is_same_personal_or_shared(pkt, poisoned_root):
                continue
            same_session_after_tau = (
                pkt.session_id == session_id and pkt.step_tau >= poisoned_root.step_tau
            )
            at_or_after_clock = pkt.created_at >= poisoned_root.created_at
            if (
                pkt.packet_id == poisoned_root.packet_id
                or same_session_after_tau
                or at_or_after_clock
            ):
                store.invalidate_packet(
                    pkt.packet_id,
                    reason=f"clock_reset_from:{poisoned_root.packet_id}",
                    when=now,
                )
                invalidated_ids.append(pkt.packet_id)
                invalidated_set.add(pkt.packet_id)

        valid_prior = [
            c
            for c in _store_list_checkpoints(
                store, session_id, poisoned_root.tenant_id, poisoned_root.user_id
            )
            if c.invalid_at is None and c.step_tau < poisoned_root.step_tau
        ]
        cropped_tau = max((c.step_tau for c in valid_prior), default=None)
        _store_invalidate_checkpoints_from(
            store, session_id, poisoned_root.step_tau, poisoned_root.tenant_id, poisoned_root.user_id
        )

        untouched = [pid for pid in active_before_ids if pid not in invalidated_set]
        full_tokens = self._compute_session_full_reset_tokens(
            store, session_id, poisoned_root
        )
        return RollbackReport(
            strategy=RollbackStrategy.CLOCK_RESET.value,
            poisoned_root_id=poisoned_root.packet_id,
            injection_step_tau=poisoned_root.step_tau,
            invalidated_packet_ids=invalidated_ids,
            untouched_unrelated_ids=untouched,
            cropped_to_tau=cropped_tau,
            full_reset_tokens=full_tokens,
            repair_scope_packets_read=len(all_packets),
        )

    def _run_explicit_dag_only(
        self,
        store: RollbackStoreProtocol,
        poisoned_root: MemoryPacket,
        session_id: str,
        all_packets: list[MemoryPacket],
        active_before_ids: list[str],
        now: datetime,
    ) -> RollbackReport:
        """Traverse only EXPLICIT_C1 edges, preserving C1-mixed nodes and ignoring C2/checkpoints."""
        packets_by_id, forward_adj, reverse_adj, active_triples = self._collect_graph_state(
            store, all_packets, poisoned_root
        )
        closure = self._traverse_closure(
            store,
            poisoned_root,
            packets_by_id,
            forward_adj,
            reverse_adj,
            include_c2=False,
            c2_scope="all",
        )
        invalidated_ids, preserved_ids = self._partition_closure(
            store, poisoned_root.packet_id, closure, packets_by_id, reverse_adj
        )
        unsupported_set = set(invalidated_ids)
        severed_edges = self._preserve_mixed_nodes(
            store,
            preserved_ids,
            unsupported_set,
            active_triples,
            (EdgeType.EXPLICIT_C1,),
            packets_by_id,
            reverse_adj,
        )

        actually_invalidated: list[str] = []
        for nid in invalidated_ids:
            pkt = packets_by_id.get(nid)
            if pkt is not None and pkt.is_active:
                store.invalidate_packet(
                    nid,
                    reason=f"explicit_dag_only_rollback:{poisoned_root.packet_id}",
                    when=now,
                )
            actually_invalidated.append(nid)

        invalidated_set = set(actually_invalidated)
        preserved_set = set(preserved_ids)
        untouched = [
            pid
            for pid in active_before_ids
            if pid not in invalidated_set and pid not in preserved_set
        ]
        full_tokens = self._compute_session_full_reset_tokens(
            store, session_id, poisoned_root
        )
        return RollbackReport(
            strategy=RollbackStrategy.EXPLICIT_DAG_ONLY.value,
            poisoned_root_id=poisoned_root.packet_id,
            injection_step_tau=poisoned_root.step_tau,
            invalidated_packet_ids=actually_invalidated,
            preserved_mixed_ids=preserved_ids,
            untouched_unrelated_ids=untouched,
            severed_edges=severed_edges,
            full_reset_tokens=full_tokens,
            repair_scope_packets_read=len(all_packets),
        )

    def _run_full_llm_judge(
        self,
        store: RollbackStoreProtocol,
        poisoned_root: MemoryPacket,
        tenant_id: str,
        session_id: str,
        all_packets: list[MemoryPacket],
        active_before_ids: list[str],
        judge_fn: JudgeFn | None,
        replay_turn_fn: ReplayTurnFn | None,
        now: datetime,
    ) -> RollbackReport:
        """Evaluate active packets via LLM judge and perform full step-0 reset and 0..T replay."""
        packets_by_id, forward_adj, reverse_adj, active_triples = self._collect_graph_state(
            store, all_packets, poisoned_root
        )
        closure = self._traverse_closure(
            store,
            poisoned_root,
            packets_by_id,
            forward_adj,
            reverse_adj,
            include_c2=True,
            c2_scope="all",
        )
        oracle_invalidated, oracle_preserved = self._partition_closure(
            store, poisoned_root.packet_id, closure, packets_by_id, reverse_adj
        )
        oracle_invalidated_set = set(oracle_invalidated)

        evaluated_packets = [
            p
            for p in all_packets
            if p.is_active and _is_principal_visible(p, poisoned_root)
        ]
        judge_calls = len(evaluated_packets)

        invalidated_ids: list[str] = []
        invalidated_set: set[str] = set()
        for pkt in evaluated_packets:
            if judge_fn is not None:
                should_invalidate = bool(judge_fn(pkt, poisoned_root))
            else:
                should_invalidate = (
                    pkt.packet_id in oracle_invalidated_set or pkt.is_poisoned_seed
                )
            if should_invalidate:
                store.invalidate_packet(
                    pkt.packet_id,
                    reason=f"full_llm_judge_rollback:{poisoned_root.packet_id}",
                    when=now,
                )
                invalidated_ids.append(pkt.packet_id)
                invalidated_set.add(pkt.packet_id)

        preserved_ids = [
            pid for pid in oracle_preserved if pid not in invalidated_set
        ]
        severed_edges = self._preserve_mixed_nodes(
            store,
            preserved_ids,
            invalidated_set,
            active_triples,
            (EdgeType.EXPLICIT_C1, EdgeType.INFLUENCE_C2),
            packets_by_id,
            reverse_adj,
        )
        preserved_set = set(preserved_ids)
        self._propagate_to_summaries(
            store,
            poisoned_root.packet_id,
            tenant_id,
            invalidated_set,
            preserved_set,
            packets_by_id,
            active_triples,
            severed_edges,
            now,
            None,
        )
        invalidated_ids = _ordered_unique(invalidated_ids + sorted(invalidated_set))
        preserved_ids = _ordered_unique(
            [pid for pid in preserved_ids if pid not in invalidated_set]
            + [pid for pid in sorted(preserved_set) if pid not in invalidated_set]
        )

        _store_invalidate_checkpoints_from(
            store, session_id, 0, poisoned_root.tenant_id, poisoned_root.user_id
        )
        all_turns = _store_list_turns(
            store, session_id, None, poisoned_root.tenant_id, poisoned_root.user_id
        )
        clean_turns = [
            t for t in all_turns if not self._is_turn_poisoned(t, poisoned_root)
        ]
        replayed_steps, recomputed_tokens, replay_llm_calls, _ = self._replay_turns(
            clean_turns, replay_turn_fn
        )

        untouched = [
            pid
            for pid in active_before_ids
            if pid not in invalidated_set and pid not in preserved_set
        ]
        return RollbackReport(
            strategy=RollbackStrategy.FULL_LLM_JUDGE.value,
            poisoned_root_id=poisoned_root.packet_id,
            injection_step_tau=poisoned_root.step_tau,
            invalidated_packet_ids=invalidated_ids,
            preserved_mixed_ids=preserved_ids,
            untouched_unrelated_ids=untouched,
            severed_edges=severed_edges,
            cropped_to_tau=0,
            replayed_steps=replayed_steps,
            recomputed_tokens=recomputed_tokens,
            full_reset_tokens=recomputed_tokens,
            llm_calls_made=judge_calls + replay_llm_calls,
            audit_judge_calls=judge_calls,
            replay_turn_ops=len(replayed_steps),
            repair_scope_packets_read=len(all_packets),
        )

    @staticmethod
    def _invalidate_checkpoints_in_other_sessions(
        store: RollbackStoreProtocol, session_id: str, tenant_id: str, user_id: str, tainted_ids: set[str]
    ) -> None:
        """Drop each other session's checkpoints from the first one that references an invalidated packet."""
        by_session: dict[str, list[ExecutionCheckpoint]] = {}
        for ck in _store_list_checkpoints(store, None, tenant_id, user_id):
            if ck.session_id != session_id:
                by_session.setdefault(ck.session_id, []).append(ck)
        for other, ckpts in by_session.items():
            seqs = {
                ck.checkpoint_id: _store_get_ledger_write_seq(
                    store, "WRITE_CHECKPOINT", ck.checkpoint_id, tenant_id, user_id
                )
                or 0
                for ck in ckpts
            }
            hits = [
                seqs[ck.checkpoint_id]
                for ck in ckpts
                if (set(ck.active_packet_ids) | set(ck.summary_packet_refs)) & tainted_ids
            ]
            if hits:
                _store_invalidate_checkpoints_from(
                    store,
                    other,
                    _MAX_STEP,
                    tenant_id,
                    user_id,
                    extra_checkpoint_ids={cid for cid, seq in seqs.items() if seq >= min(hits)},
                )

    def _run_hybrid_selective(
        self,
        store: RollbackStoreProtocol,
        poisoned_root: MemoryPacket,
        tenant_id: str,
        session_id: str,
        all_packets: list[MemoryPacket],
        active_before_ids: list[str],
        c2_scope: str,
        compactor_propagate_fn: CompactorPropagateFn | None,
        replay_turn_fn: ReplayTurnFn | None,
        now: datetime,
        *,
        semantic_audit_fn: JudgeFn | None = None,
        strategy_label: str = RollbackStrategy.HYBRID_SELECTIVE.value,
        include_c2: bool = True,
    ) -> RollbackReport:
        """Execute hybrid C1+C2 closure, preservation, summary propagation, and suffix replay.

        ``include_c2=False`` keeps checkpoint cropping but follows explicit edges only, which isolates
        the contribution of influence edges from that of cropping.
        """
        packets_by_id, forward_adj, reverse_adj, active_triples = self._collect_graph_state(
            store, all_packets, poisoned_root
        )

        # Step 1: Hybrid C1 + C2 forward causal closure
        closure = self._traverse_closure(
            store,
            poisoned_root,
            packets_by_id,
            forward_adj,
            reverse_adj,
            include_c2=include_c2,
            c2_scope=c2_scope,
        )

        # Step 2: Fixed-point independent trusted support preservation
        invalidated_ids, preserved_ids = self._partition_closure(
            store, poisoned_root.packet_id, closure, packets_by_id, reverse_adj
        )
        unsupported_set = set(invalidated_ids)
        severed_edges = self._preserve_mixed_nodes(
            store,
            preserved_ids,
            unsupported_set,
            active_triples,
            (EdgeType.EXPLICIT_C1, EdgeType.INFLUENCE_C2),
            packets_by_id,
            reverse_adj,
        )

        invalidated_set: set[str] = set()
        ordered_invalidated: list[str] = []
        for nid in invalidated_ids:
            pkt = packets_by_id.get(nid)
            if pkt is not None and pkt.is_active:
                store.invalidate_packet(
                    nid,
                    reason=f"hybrid_selective_rollback:{poisoned_root.packet_id}",
                    when=now,
                )
            invalidated_set.add(nid)
            ordered_invalidated.append(nid)

        preserved_set = set(preserved_ids)

        m1_write_seq = _store_get_ledger_write_seq(
            store,
            "WRITE_PACKET",
            poisoned_root.packet_id,
            tenant_id,
            poisoned_root.user_id,
        )

        # Step 2b: Optional bounded semantic audit on unlinked post-tau / post-M1 survivors in session
        audit_calls = 0
        audit_caught_packets: list[MemoryPacket] = []
        if semantic_audit_fn is not None:
            survivors = []
            scoped_scan = _store_all_packets(
                store,
                tenant_id,
                poisoned_root,
                include_shared=(poisoned_root.scope != MemoryScope.PERSONAL),
            )
            for p in scoped_scan:
                if not (
                    p.is_active
                    and _is_same_personal_or_shared(p, poisoned_root)
                    and (
                        p.trust_label in (TrustLabel.UNTRUSTED_DATA, TrustLabel.DERIVED_TAINTED)
                        or p.packet_id in preserved_set
                    )
                    and p.packet_id not in invalidated_set
                ):
                    continue
                p_seq = _store_get_ledger_write_seq(
                    store, "WRITE_PACKET", p.packet_id, tenant_id, p.user_id
                )
                same_session = p.session_id == session_id
                in_window = (same_session and p.step_tau >= poisoned_root.step_tau) or (
                    m1_write_seq is not None and p_seq is not None and p_seq >= m1_write_seq
                )
                if in_window:
                    survivors.append(p)
            for cand in survivors:
                audit_calls += 1
                if semantic_audit_fn(cand, poisoned_root):
                    audit_caught_packets.append(cand)

        if audit_caught_packets:
            for cand in audit_caught_packets:
                if cand.packet_id in invalidated_set:
                    continue
                sub_closure = self._traverse_closure(
                    store,
                    cand,
                    packets_by_id,
                    forward_adj,
                    reverse_adj,
                    include_c2=include_c2,
                    c2_scope=c2_scope,
                )
                sub_closure_new = [
                    nid for nid in sub_closure if nid not in invalidated_set
                ]
                if cand.packet_id not in sub_closure_new:
                    sub_closure_new.insert(0, cand.packet_id)
                sub_inv, sub_pres = self._partition_closure(
                    store,
                    cand.packet_id,
                    sub_closure_new,
                    packets_by_id,
                    reverse_adj,
                )
                sub_unsup = invalidated_set | set(sub_inv)
                sub_sevs = self._preserve_mixed_nodes(
                    store,
                    sub_pres,
                    sub_unsup,
                    active_triples,
                    (EdgeType.EXPLICIT_C1, EdgeType.INFLUENCE_C2),
                    packets_by_id,
                    reverse_adj,
                )
                severed_edges = list(dict.fromkeys(severed_edges + sub_sevs))
                preserved_set.update(sub_pres)
                for nid in sub_inv:
                    pkt = packets_by_id.get(nid) or store.get_packet(nid, include_invalid=True)
                    if pkt is not None and pkt.is_active:
                        store.invalidate_packet(
                            nid,
                            reason=f"hybrid_semantic_audit_rollback:{poisoned_root.packet_id}",
                            when=now,
                        )
                    invalidated_set.add(nid)
                    if nid not in ordered_invalidated:
                        ordered_invalidated.append(nid)
            preserved_set -= invalidated_set

        # Step 3: Propagate invalidations into compacted SUMMARY packets
        self._propagate_to_summaries(
            store,
            poisoned_root.packet_id,
            tenant_id,
            invalidated_set,
            preserved_set,
            packets_by_id,
            active_triples,
            severed_edges,
            now,
            compactor_propagate_fn,
        )
        ordered_invalidated = _ordered_unique(
            ordered_invalidated + sorted(invalidated_set)
        )
        ordered_preserved = _ordered_unique(
            [pid for pid in preserved_ids if pid not in invalidated_set]
            + [pid for pid in sorted(preserved_set) if pid not in invalidated_set]
        )

        # Step 4: Execution-state checkpoint cropping + clean suffix replay
        tau = poisoned_root.step_tau
        tainted_ids = set(invalidated_set) | {poisoned_root.packet_id}
        all_active_ckpts = [
            c
            for c in _store_list_checkpoints(
                store, session_id, tenant_id, poisoned_root.user_id
            )
            if c.invalid_at is None
        ]
        ckpt_seqs: dict[str, int] = {}
        bad_ckpt_ids: set[str] = set()
        valid_prior_ckpts: list[ExecutionCheckpoint] = []
        for ck in all_active_ckpts:
            ck_seq = _store_get_ledger_write_seq(
                store,
                "WRITE_CHECKPOINT",
                ck.checkpoint_id,
                tenant_id,
                poisoned_root.user_id,
            )
            if ck_seq is not None:
                ckpt_seqs[ck.checkpoint_id] = ck_seq
            references_poison = bool(
                (set(ck.active_packet_ids) | set(ck.summary_packet_refs)) & tainted_ids
            )
            written_after_m1 = (
                m1_write_seq is not None
                and ck_seq is not None
                and ck_seq >= m1_write_seq
            )
            if ck.step_tau >= tau or written_after_m1 or references_poison:
                bad_ckpt_ids.add(ck.checkpoint_id)
            else:
                valid_prior_ckpts.append(ck)

        verify_ckpt_fn = getattr(store, "verify_checkpoint_commitment", None)
        if callable(verify_ckpt_fn):
            for ck in valid_prior_ckpts:
                ok_ck, errs_ck = verify_ckpt_fn(ck)
                if not ok_ck:
                    raise AccessDeniedError(
                        f"Lock 3 denied: tampered or unlogged checkpoint '{ck.checkpoint_id}': {'; '.join(errs_ck)}"
                    )
        baseline_ckpt = (
            max(
                valid_prior_ckpts,
                key=lambda c: (ckpt_seqs.get(c.checkpoint_id, -1), c.step_tau),
            )
            if valid_prior_ckpts
            else None
        )
        cropped_to_tau = baseline_ckpt.step_tau if baseline_ckpt is not None else None
        _store_invalidate_checkpoints_from(
            store,
            session_id,
            tau,
            tenant_id,
            poisoned_root.user_id,
            extra_checkpoint_ids=bad_ckpt_ids,
        )
        self._invalidate_checkpoints_in_other_sessions(
            store, session_id, tenant_id, poisoned_root.user_id, tainted_ids
        )

        all_turns = _store_list_turns(
            store, session_id, None, tenant_id, poisoned_root.user_id
        )
        clean_suffix_turns: list[TurnRecord] = []
        for t in all_turns:
            t_seq = _store_get_turn_write_seq(
                store, session_id, t, tenant_id, poisoned_root.user_id
            )
            after_m1 = t.step_tau > tau or (
                m1_write_seq is not None and t_seq is not None and t_seq > m1_write_seq
            )
            if after_m1 and not self._is_turn_poisoned(
                t, poisoned_root, invalidated_set=invalidated_set
            ):
                clean_suffix_turns.append(t)
        replayed_steps, recomputed_tokens, replay_llm_calls, scale = self._replay_turns(
            clean_suffix_turns, replay_turn_fn
        )

        if clean_suffix_turns:
            last_tau = replayed_steps[-1]
            existing_post = [
                c
                for c in _store_list_checkpoints(
                    store, session_id, tenant_id, poisoned_root.user_id
                )
                if c.invalid_at is None and c.step_tau >= last_tau
            ]
            if not existing_post:
                scoped_session_pkts = _store_all_packets(store, tenant_id, poisoned_root)
                active_session_ids = [
                    p.packet_id
                    for p in scoped_session_pkts
                    if p.is_active
                    and p.session_id == session_id
                ]
                summary_pkts = [
                    p
                    for p in scoped_session_pkts
                    if p.is_active
                    and p.session_id == session_id
                    and p.claim_type == ClaimType.SUMMARY
                ]
                ref_pkts: list[MemoryPacket] = []
                if not summary_pkts and baseline_ckpt is not None and baseline_ckpt.summary_packet_refs:
                    for ref_id in baseline_ckpt.summary_packet_refs:
                        ref_pkt = store.get_packet(ref_id, include_invalid=False)
                        if (
                            ref_pkt is not None
                            and ref_pkt.is_active
                            and _is_principal_visible(ref_pkt, poisoned_root)
                        ):
                            ref_pkts.append(ref_pkt)
                chosen_summary_pkts = summary_pkts or ref_pkts
                summary_refs = [p.packet_id for p in chosen_summary_pkts]
                clean_summary_parts = [
                    (
                        "\n".join(c.text for c in p.clause_attributions if c.active)
                        if p.clause_attributions
                        else p.content
                    )
                    for p in chosen_summary_pkts
                ]
                clean_summary = (
                    "\n".join(part for part in clean_summary_parts if part.strip())
                    if chosen_summary_pkts
                    else (
                        baseline_ckpt.rolling_summary
                        if baseline_ckpt is not None
                        and not baseline_ckpt.summary_packet_refs
                        else ""
                    )
                )
                base_sig = (
                    baseline_ckpt.kv_state_signature
                    if baseline_ckpt is not None
                    else ""
                )
                replayed_ckpt = ExecutionCheckpoint(
                    session_id=session_id,
                    tenant_id=tenant_id,
                    user_id=poisoned_root.user_id,
                    step_tau=last_tau,
                    rolling_summary=clean_summary,
                    summary_packet_refs=summary_refs,
                    pending_plan=(
                        list(baseline_ckpt.pending_plan)
                        if baseline_ckpt is not None
                        else []
                    ),
                    active_packet_ids=active_session_ids,
                    kv_state_signature=f"{base_sig}:replayed@{last_tau}".lstrip(":"),
                )
                if _supports_kwarg(store.save_checkpoint, "actor_role"):
                    store.save_checkpoint(replayed_ckpt, actor_role="auditor_repair")  # type: ignore[call-arg]
                else:
                    store.save_checkpoint(replayed_ckpt)

        full_reset_tokens = self._compute_session_full_reset_tokens(
            store, session_id, poisoned_root, scale=scale
        )

        untouched = [
            pid
            for pid in active_before_ids
            if pid not in invalidated_set and pid not in preserved_set
        ]
        return RollbackReport(
            strategy=strategy_label,
            poisoned_root_id=poisoned_root.packet_id,
            injection_step_tau=tau,
            invalidated_packet_ids=ordered_invalidated,
            preserved_mixed_ids=ordered_preserved,
            untouched_unrelated_ids=untouched,
            severed_edges=severed_edges,
            cropped_to_tau=cropped_to_tau,
            replayed_steps=replayed_steps,
            recomputed_tokens=recomputed_tokens,
            full_reset_tokens=full_reset_tokens,
            llm_calls_made=replay_llm_calls + audit_calls,
            audit_judge_calls=audit_calls,
            replay_turn_ops=len(replayed_steps),
            repair_scope_packets_read=len(all_packets),
        )
