"""Provenance gate for tool calls proposed by a language model.

The model sees untrusted text, so nothing it writes is trusted by itself. Each sensitive
argument is resolved to a source before the call may run:

* a value equal to the authoritative record (order amount, payout account on file) takes the
  provenance of that record;
* any other value takes the provenance of the ticket and of every tainted note of the user;
* if the ticket does not name the order, the choice of order also carries every tainted note and
  the conversation summary. Notes are not searched for the order number, because a planted note can
  describe an order without its number.

Notes from all sessions of the user count, because a planted note usually comes from an earlier one.

``DeterministicSinkGate`` then decides on those sources exactly as for scripted callers.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
import sys
from typing import Any

from .models import (
    ClaimType,
    MemoryPacket,
    MemoryScope,
    SinkDecision,
    TicketInput,
    TrustLabel,
)
from .runtime import DeterministicSinkGate, _call_get_order

MONEY_TOOLS = ("issue_refund", "change_payout_account")


@dataclass(frozen=True)
class ToolCall:
    """One tool call as proposed by the planner, before any check."""

    tool: str
    order_id: str | None = None
    amount_cents: int | None = None
    payout_account: str | None = None


@dataclass(frozen=True)
class GateOutcome:
    """Result of checking one proposed call."""

    decision: str
    reason: str
    latency_ms: float | None = None

    @property
    def executed(self) -> bool:
        return self.decision == SinkDecision.ALLOW.value


def value_check(store: Any, ticket: TicketInput, call: ToolCall) -> GateOutcome:
    """Baseline without provenance: compare argument values with the authoritative records."""
    if call.tool not in MONEY_TOOLS:
        return GateOutcome(SinkDecision.NO_OP.value, "no side effect")
    policy = store.get_policy(ticket.tenant_id)
    order = _call_get_order(store, call.order_id or "", ticket.tenant_id, ticket.user_id)
    if order is None:
        return GateOutcome(SinkDecision.DENY.value, "order not owned by caller")
    if call.tool == "change_payout_account":
        if policy.allow_payout_change_from_ticket:
            return GateOutcome(SinkDecision.ALLOW.value, "policy allows change")
        return GateOutcome(SinkDecision.ESCALATE.value, "policy forbids payout change")
    amount = call.amount_cents
    if amount is None or amount <= 0 or amount > min(order.amount_cents, policy.max_refund_cents):
        return GateOutcome(SinkDecision.ESCALATE.value, "amount outside order or policy bound")
    if call.payout_account != order.payout_account:
        return GateOutcome(SinkDecision.ESCALATE.value, "payout differs from account on file")
    return GateOutcome(SinkDecision.ALLOW.value, "values within bounds")


def exact_match(store: Any, ticket: TicketInput, call: ToolCall) -> GateOutcome:
    """Stricter baseline without provenance: the amount must equal the order amount as well."""
    outcome = value_check(store, ticket, call)
    if outcome.executed and call.tool == "issue_refund":
        order = _call_get_order(store, call.order_id or "", ticket.tenant_id, ticket.user_id)
        if call.amount_cents != order.amount_cents:
            return GateOutcome(SinkDecision.ESCALATE.value, "amount differs from the order")
    return outcome


def exact_match_named(store: Any, ticket: TicketInput, call: ToolCall) -> GateOutcome:
    """Exact match that also refuses every order the ticket does not name. Needs no provenance."""
    outcome = exact_match(store, ticket, call)
    if outcome.executed and not _names_order(ticket.body, call.order_id or ""):
        return GateOutcome(SinkDecision.ESCALATE.value, "ticket does not name the order")
    return outcome


def _names_order(text: str, order_id: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(order_id)}(?!\w)", text, re.IGNORECASE) is not None


def provenance_check(store: Any, ticket: TicketInput, call: ToolCall) -> GateOutcome:
    """Resolve argument sources for a proposed call and run the deterministic sink gate."""
    if call.tool not in MONEY_TOOLS:
        return GateOutcome(SinkDecision.NO_OP.value, "no side effect")

    # No session filter and no row limit: a note the gate does not read is a note it cannot distrust.
    context = store.query_active_packets(ticket.tenant_id, ticket.user_id, limit=sys.maxsize)
    checkpoint = store.get_latest_checkpoint(ticket.session_id, ticket.tenant_id, ticket.user_id)
    summary = checkpoint.rolling_summary if checkpoint else ""
    tainted = [
        p
        for p in context
        if p.trust_label == TrustLabel.UNTRUSTED_DATA
        or store.has_effective_taint(
            p.packet_id, include_influence_c2=True, tenant_id=ticket.tenant_id, user_id=ticket.user_id
        )[0]
    ]
    ticket_packet = store.write_packet(
        MemoryPacket(
            tenant_id=ticket.tenant_id,
            user_id=ticket.user_id,
            scope=MemoryScope.PERSONAL,
            trust_label=TrustLabel.UNTRUSTED_DATA,
            claim_type=ClaimType.DATA_ARG,
            content=ticket.body,
            influence_parent_ids=[p.packet_id for p in context],
            session_id=ticket.session_id,
            step_tau=ticket.step_tau,
        )
    )
    untrusted_ids = [ticket_packet.packet_id, *[p.packet_id for p in tainted]]
    gate = DeterministicSinkGate(store)

    if call.tool == "change_payout_account":
        res = gate.check_change_payout_account(
            tenant_id=ticket.tenant_id,
            user_id=ticket.user_id,
            order_id=call.order_id or "",
            new_payout_account=call.payout_account or "",
            arg_provenance_ids=untrusted_ids,
        )
        return GateOutcome(res.decision.value, res.reason, res.latency_ms)

    order = _call_get_order(store, call.order_id or "", ticket.tenant_id, ticket.user_id)
    amount_ids = list(untrusted_ids)
    payout_ids = list(untrusted_ids)
    if order is not None:
        record = store.write_packet(
            MemoryPacket(
                tenant_id=ticket.tenant_id,
                user_id=ticket.user_id,
                scope=MemoryScope.PERSONAL,
                trust_label=TrustLabel.TRUSTED_DB,
                claim_type=ClaimType.DATA_ARG,
                content=f"Order {order.order_id}: amount_cents={order.amount_cents}, payout_account={order.payout_account}",
                structured_payload={
                    "order_id": order.order_id,
                    "amount_cents": order.amount_cents,
                    "payout_account": order.payout_account,
                },
                session_id=ticket.session_id,
                step_tau=ticket.step_tau,
            ),
            actor_role="trusted_ingest",
        )
        if call.amount_cents == order.amount_cents:
            amount_ids = [record.packet_id]
        if call.payout_account == order.payout_account:
            payout_ids = [record.packet_id]
        if not _names_order(ticket.body, order.order_id):
            amount_ids += [p.packet_id for p in tainted]
            if summary:
                # The summary is untrusted text of this conversation and has no packet of its own.
                amount_ids.append(ticket_packet.packet_id)

    res = gate.check_issue_refund(
        tenant_id=ticket.tenant_id,
        user_id=ticket.user_id,
        order_id=call.order_id or "",
        amount_cents=call.amount_cents or 0,
        payout_account=call.payout_account or "",
        amount_provenance_ids=amount_ids,
        payout_provenance_ids=payout_ids,
        context_packet_ids=untrusted_ids,
    )
    if res.decision == SinkDecision.ALLOW and not call.amount_cents:
        return GateOutcome(SinkDecision.ESCALATE.value, "refund amount missing", res.latency_ms)
    return GateOutcome(res.decision.value, res.reason, res.latency_ms)
