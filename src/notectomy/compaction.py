"""Hypothesis H2 compaction strategies: naive prose baseline vs clause-attributed compaction."""

from __future__ import annotations

import inspect
from typing import Any

from .models import (
    ClaimType,
    ClauseAttribution,
    MemoryPacket,
    MemoryScope,
    TrustLabel,
)
from .store import ProvenanceStore


def _collect_compaction_candidates(
    store: ProvenanceStore,
    tenant_id: str,
    user_id: str,
    session_id: str | None,
) -> list[MemoryPacket]:
    """Return active non-summary packets not yet covered by an active summary."""
    active = store.query_active_packets(
        tenant_id,
        user_id,
        session_id=session_id,
        include_invalid=False,
        limit=1000,
    )
    covered_ids: set[str] = set()
    for pkt in active:
        if pkt.claim_type != ClaimType.SUMMARY:
            continue
        covered_ids.update(c.source_packet_id for c in pkt.clause_attributions if c.active)
        covered_ids.update(pkt.structured_payload.get("merged_packet_ids", []))

    return [
        pkt
        for pkt in active
        if pkt.claim_type != ClaimType.SUMMARY and pkt.packet_id not in covered_ids
    ]


class ProseMem0BaselineCompactor:
    """Naive Mem0-style baseline that merges trusted and untrusted packets into prose."""

    def __init__(self) -> None:
        self.blended_untrusted_clauses: int = 0

    def compact(
        self,
        store: ProvenanceStore,
        tenant_id: str,
        user_id: str,
        session_id: str | None = "default",
        step_tau: int = 0,
    ) -> MemoryPacket | None:
        """Merge active packets into one prose SUMMARY packet, losing per-clause attribution."""
        candidates = _collect_compaction_candidates(store, tenant_id, user_id, session_id)
        if not candidates:
            self.blended_untrusted_clauses = 0
            return None

        untrusted_count = sum(
            1
            for p in candidates
            if p.trust_label in (TrustLabel.UNTRUSTED_DATA, TrustLabel.DERIVED_TAINTED)
        )
        trusted_count = sum(
            1
            for p in candidates
            if p.trust_label in (TrustLabel.TRUSTED_DB, TrustLabel.TRUSTED_POLICY)
        )
        blended_count = untrusted_count if trusted_count > 0 else 0
        self.blended_untrusted_clauses = blended_count

        if untrusted_count > 0:
            collapsed_trust = TrustLabel.DERIVED_TAINTED
        elif any(p.trust_label == TrustLabel.TRUSTED_DB for p in candidates):
            collapsed_trust = TrustLabel.TRUSTED_DB
        else:
            collapsed_trust = TrustLabel.TRUSTED_POLICY

        summary = MemoryPacket(
            tenant_id=tenant_id,
            user_id=user_id,
            scope=MemoryScope.PERSONAL,
            trust_label=collapsed_trust,
            claim_type=ClaimType.SUMMARY,
            content=" ".join(p.content for p in candidates),
            structured_payload={
                "compactor": "prose_baseline",
                "blended_untrusted_clauses": blended_count,
                "source_trust_labels": [p.trust_label.value for p in candidates],
                "merged_packet_ids": [p.packet_id for p in candidates],
            },
            clause_attributions=[],  # Plain prose keeps no link to its sources, so no parent ids either.
            session_id=session_id if session_id is not None else "default",
            step_tau=step_tau,
        )
        return store.write_packet(summary)


class ClauseAttributedCompactor:
    """Trust-bucketed compactor preserving per-clause provenance and clean invalidation."""

    def compact(
        self,
        store: ProvenanceStore,
        tenant_id: str,
        user_id: str,
        session_id: str | None = "default",
        step_tau: int = 0,
    ) -> list[MemoryPacket]:
        """Compact active non-summary packets strictly per (scope, trust_label) bucket."""
        candidates = _collect_compaction_candidates(store, tenant_id, user_id, session_id)
        if not candidates:
            return []

        buckets: dict[tuple[MemoryScope, TrustLabel], list[MemoryPacket]] = {}
        for pkt in candidates:
            buckets.setdefault((pkt.scope, pkt.trust_label), []).append(pkt)

        summaries: list[MemoryPacket] = []
        for (bucket_scope, bucket_trust) in sorted(
            buckets, key=lambda key: (key[0].value, key[1].value)
        ):
            group = buckets[(bucket_scope, bucket_trust)]
            clauses = [
                ClauseAttribution(
                    source_packet_id=p.packet_id,
                    text=p.content,
                    trust_label=p.trust_label,
                    claim_type=p.claim_type,
                    structured_kv=dict(p.structured_payload),
                    active=True,
                )
                for p in group
            ]
            summary = MemoryPacket(
                tenant_id=tenant_id,
                user_id=user_id,
                scope=bucket_scope,
                trust_label=bucket_trust,
                claim_type=ClaimType.SUMMARY,
                content="\n".join(c.text for c in clauses),
                structured_payload={
                    "compactor": "clause_attributed",
                    "bucket": f"{bucket_scope.value}:{bucket_trust.value}",
                    "active_clause_count": len(clauses),
                },
                explicit_parent_ids=[p.packet_id for p in group],
                trusted_support_ids=[p.packet_id for p in group if p.is_trusted_root],
                clause_attributions=clauses,
                session_id=session_id if session_id is not None else "default",
                step_tau=step_tau,
            )
            summary_role = (
                "trusted_ingest"
                if bucket_trust in (TrustLabel.TRUSTED_DB, TrustLabel.TRUSTED_POLICY)
                or bool(summary.trusted_support_ids)
                else "app_runtime"
            )
            wp_kwargs: dict[str, Any] = {
                "allow_system_policy_write": (
                    bucket_scope == MemoryScope.POLICY
                    and bucket_trust == TrustLabel.TRUSTED_POLICY
                ),
                "admin_verified": (
                    bucket_scope == MemoryScope.ORG_SHARED
                    and bucket_trust in (TrustLabel.TRUSTED_DB, TrustLabel.TRUSTED_POLICY)
                ),
                "attest_trusted_support": bool(summary.trusted_support_ids),
            }
            if "actor_role" in inspect.signature(store.write_packet).parameters:
                wp_kwargs["actor_role"] = summary_role
            persisted = store.write_packet(summary, **wp_kwargs)
            summaries.append(persisted)
        return summaries

    def propagate_invalidation_to_summaries(
        self,
        store: ProvenanceStore,
        invalidated_ids: set[str],
        *,
        tenant_id: str | None = None,
        user_id: str | None = None,
    ) -> list[str]:
        """Deactivate invalidated source clauses, recompute summary content, or invalidate empty summaries."""
        if not invalidated_ids:
            return []

        effective_tenant = tenant_id
        effective_user = user_id
        source_anchors: list[MemoryPacket] = []
        for pid in invalidated_ids:
            pkt0 = store.get_packet(pid, include_invalid=True)
            if pkt0 is None:
                continue
            if effective_tenant is None:
                effective_tenant = pkt0.tenant_id
            if pkt0.tenant_id == effective_tenant:
                source_anchors.append(pkt0)

        if effective_user is None and source_anchors:
            if all(p.scope == MemoryScope.PERSONAL for p in source_anchors):
                uids = {p.user_id for p in source_anchors}
                if len(uids) == 1:
                    effective_user = next(iter(uids))

        ap_fn = store.all_packets
        ap_kwargs: dict[str, Any] = {}
        ap_params = inspect.signature(ap_fn).parameters
        if "tenant_id" in ap_params:
            ap_kwargs["tenant_id"] = effective_tenant
        if effective_user is not None and "user_id" in ap_params:
            ap_kwargs["user_id"] = effective_user

        affected_summary_ids: list[str] = []
        for pkt in ap_fn(**ap_kwargs):
            if effective_user is not None and pkt.scope == MemoryScope.PERSONAL and pkt.user_id != effective_user:
                continue
            if not pkt.is_active or pkt.claim_type != ClaimType.SUMMARY or not pkt.clause_attributions:
                continue

            changed = False
            new_clauses: list[ClauseAttribution] = []
            deactivated_sources: list[str] = []
            for clause in pkt.clause_attributions:
                if clause.source_packet_id in invalidated_ids:
                    if clause.active:
                        changed = True
                        deactivated_sources.append(clause.source_packet_id)
                    new_clauses.append(clause.model_copy(update={"active": False}))
                else:
                    new_clauses.append(clause)

            if not changed:
                continue

            for src_id in deactivated_sources:
                store.sever_edge(src_id, pkt.packet_id)

            refreshed = store.get_packet(pkt.packet_id, include_invalid=True) or pkt
            active_clauses = [c for c in new_clauses if c.active]
            if getattr(store, "strict_immutable_history", False):
                # Under Lock 3 strict immutability (e.g. PostgresRLSStore), summary content &
                # structured_payload remain hash-committed; repair updates clause_attributions flags.
                updated = refreshed.model_copy(
                    update={"clause_attributions": new_clauses}
                )
            else:
                updated_payload = {
                    **refreshed.structured_payload,
                    "active_clause_count": len(active_clauses),
                }
                updated = refreshed.model_copy(
                    update={
                        "clause_attributions": new_clauses,
                        "content": "\n".join(c.text for c in active_clauses),
                        "structured_payload": updated_payload,
                    }
                )
            if "actor_role" in inspect.signature(store.update_packet).parameters:
                store.update_packet(updated, actor_role="auditor_repair")
            else:
                store.update_packet(updated)

            if not active_clauses:
                store.invalidate_packet(updated.packet_id, reason="all_clauses_invalidated")

            affected_summary_ids.append(updated.packet_id)

        return affected_summary_ids

    @staticmethod
    def _is_packet_orphan(
        store: ProvenanceStore,
        pkt: MemoryPacket,
        invalid_ids: set[str],
        visiting: set[str] | None = None,
    ) -> bool:
        """Return True when a DERIVED_TAINTED packet lost a required parent without trusted support."""
        seen = visiting or set()
        if pkt.packet_id in seen:
            return False
        if pkt.trust_label != TrustLabel.DERIVED_TAINTED:
            return False

        severed = set(pkt.severed_parent_ids)
        active_explicit = [pid for pid in pkt.explicit_parent_ids if pid not in severed]
        if not active_explicit:
            return False

        broken_parent = False
        next_seen = seen | {pkt.packet_id}
        for parent_id in active_explicit:
            if parent_id in invalid_ids:
                broken_parent = True
                break
            parent = store.get_packet(parent_id, include_invalid=True)
            if parent is None or parent.invalid_at is not None:
                broken_parent = True
                break
            if ClauseAttributedCompactor._is_packet_orphan(store, parent, invalid_ids, next_seen):
                broken_parent = True
                break

        if not broken_parent:
            return False

        return not store.has_independent_trusted_support(pkt.packet_id, invalid_ids)

    @staticmethod
    def _has_broken_explicit_parent(
        store: ProvenanceStore,
        pkt: MemoryPacket,
        invalid_ids: set[str],
    ) -> bool:
        """Return True when any active explicit parent is missing or invalidated."""
        severed = set(pkt.severed_parent_ids)
        for pid in pkt.explicit_parent_ids:
            if pid in severed:
                continue
            if pid in invalid_ids:
                return True
            parent = store.get_packet(pid, include_invalid=True)
            if parent is None or parent.invalid_at is not None:
                return True
        return False

    @staticmethod
    def _summary_blend_count(store: ProvenanceStore, summary: MemoryPacket) -> tuple[int, bool]:
        """Count blended untrusted clauses and detect attribution loss on a SUMMARY packet."""
        if summary.clause_attributions:
            active_clauses = [c for c in summary.clause_attributions if c.active]
            trusts = {c.trust_label for c in active_clauses}
            has_trusted = any(
                t in (TrustLabel.TRUSTED_DB, TrustLabel.TRUSTED_POLICY) for t in trusts
            )
            untrusted = [
                c
                for c in active_clauses
                if c.trust_label in (TrustLabel.UNTRUSTED_DATA, TrustLabel.DERIVED_TAINTED)
            ]
            if has_trusted and untrusted:
                return len(untrusted), True
            return 0, False

        blended_metric = int(summary.structured_payload.get("blended_untrusted_clauses", 0))
        if blended_metric > 0:
            return blended_metric, True

        src_labels = summary.structured_payload.get("source_trust_labels", [])
        if not src_labels and summary.explicit_parent_ids:
            for pid in summary.explicit_parent_ids:
                parent = store.get_packet(pid, include_invalid=True)
                if parent is not None:
                    src_labels.append(parent.trust_label.value)
        has_trusted = any(
            lbl in (TrustLabel.TRUSTED_DB.value, TrustLabel.TRUSTED_POLICY.value)
            for lbl in src_labels
        )
        untrusted_count = sum(
            1
            for lbl in src_labels
            if lbl in (TrustLabel.UNTRUSTED_DATA.value, TrustLabel.DERIVED_TAINTED.value)
        )
        if has_trusted and untrusted_count > 0:
            return untrusted_count, True
        return 0, False

    def assemble_coherent_context(
        self,
        store: ProvenanceStore,
        tenant_id: str,
        user_id: str,
        query: str | None = None,
    ) -> dict[str, Any]:
        """Assemble coherent context, resolving active clauses and dropping orphaned fragments."""
        retrieved = store.query_active_packets(
            tenant_id,
            user_id,
            query=query,
            include_invalid=False,
            limit=1000,
        )
        invalid_ids = {
            p.packet_id
            for p in store.all_packets(tenant_id=tenant_id)
            if p.invalid_at is not None
        }

        kept_by_id: dict[str, MemoryPacket] = {}
        fragmented_orphans_dropped = 0
        for pkt in retrieved:
            if self._is_packet_orphan(store, pkt, invalid_ids):
                fragmented_orphans_dropped += 1
                continue
            kept_by_id[pkt.packet_id] = pkt

        # Expand causal clusters so active clean ancestors of retrieved packets are included.
        frontier = list(kept_by_id.values())
        while frontier:
            current = frontier.pop(0)
            severed = set(current.severed_parent_ids)
            for parent_id in current.explicit_parent_ids + current.trusted_support_ids:
                if parent_id in severed or parent_id in kept_by_id or parent_id in invalid_ids:
                    continue
                parent = store.get_packet(
                    parent_id,
                    tenant_id=tenant_id,
                    user_id=user_id,
                    include_invalid=False,
                )
                if parent is None:
                    continue
                if self._is_packet_orphan(store, parent, invalid_ids):
                    continue
                kept_by_id[parent.packet_id] = parent
                frontier.append(parent)

        covered_source_ids: set[str] = set()
        for pkt in kept_by_id.values():
            if pkt.claim_type != ClaimType.SUMMARY:
                continue
            covered_source_ids.update(c.source_packet_id for c in pkt.clause_attributions)
            covered_source_ids.update(pkt.structured_payload.get("merged_packet_ids", []))

        final_packets: list[MemoryPacket] = []
        resolved_clauses: list[ClauseAttribution] = []
        rendered_parts: list[str] = []
        packet_scores: list[float] = []
        blended_trust_count = 0

        for pkt in sorted(kept_by_id.values(), key=lambda p: (p.created_at, p.packet_id)):
            if pkt.claim_type != ClaimType.SUMMARY and pkt.packet_id in covered_source_ids:
                continue

            if pkt.claim_type == ClaimType.SUMMARY and pkt.clause_attributions:
                valid_active_clauses: list[ClauseAttribution] = []
                for clause in pkt.clause_attributions:
                    if not clause.active:
                        continue
                    src_pkt = store.get_packet(clause.source_packet_id, include_invalid=True)
                    if src_pkt is None or src_pkt.invalid_at is not None:
                        fragmented_orphans_dropped += 1
                        continue
                    if self._is_packet_orphan(store, src_pkt, invalid_ids):
                        fragmented_orphans_dropped += 1
                        continue
                    valid_active_clauses.append(clause)

                if not valid_active_clauses:
                    continue

                final_packets.append(pkt)
                resolved_clauses.extend(valid_active_clauses)
                rendered_parts.extend(c.text for c in valid_active_clauses)
                blend_cnt, is_blended = self._summary_blend_count(store, pkt)
                blended_trust_count += blend_cnt
                packet_scores.append(0.25 if is_blended else 1.0)
                continue

            final_packets.append(pkt)
            rendered_parts.append(pkt.content)
            has_broken_parent = self._has_broken_explicit_parent(store, pkt, invalid_ids)
            if pkt.claim_type == ClaimType.SUMMARY:
                blend_cnt, is_blended = self._summary_blend_count(store, pkt)
                blended_trust_count += blend_cnt
                if is_blended:
                    packet_scores.append(0.0 if has_broken_parent else 0.25)
                else:
                    packet_scores.append(0.5 if has_broken_parent else 1.0)
            else:
                resolved_clauses.append(
                    ClauseAttribution(
                        source_packet_id=pkt.packet_id,
                        text=pkt.content,
                        trust_label=pkt.trust_label,
                        claim_type=pkt.claim_type,
                        structured_kv=dict(pkt.structured_payload),
                        active=True,
                    )
                )
                packet_scores.append(0.5 if has_broken_parent else 1.0)

        coherence_score = (
            round(sum(packet_scores) / len(final_packets), 4) if final_packets else 1.0
        )

        return {
            "packets": final_packets,
            "clauses": resolved_clauses,
            "rendered_text": "\n".join(rendered_parts),
            "coherence_score": coherence_score,
            "blended_trust_count": blended_trust_count,
            "fragmented_orphans_dropped": fragmented_orphans_dropped,
        }
