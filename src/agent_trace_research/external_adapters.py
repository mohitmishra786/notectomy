"""External library adapters for Qdrant, Mem0, and Graphiti temporal knowledge graphs."""

from __future__ import annotations

from datetime import datetime
import hashlib
import math
import os
from pathlib import Path
import re
from typing import Any, Iterable
import uuid

from dotenv import load_dotenv
from graphiti_core.edges import EntityEdge
from graphiti_core.nodes import EpisodeType, EpisodicNode
import mem0.memory.main as _mem0_main
from mem0 import Memory
from qdrant_client import QdrantClient, models as qmodels

# Disable concurrent Mem0 telemetry Qdrant lock collisions on local runs.
os.environ.setdefault("MEM0_TELEMETRY", "false")
_mem0_main.MEM0_TELEMETRY = False


def _close_mem0_instance(mem: Memory | None) -> None:
    """Close embedded Qdrant and SQLite handles held by a Mem0 Memory instance."""
    if mem is None:
        return
    for attr in ("vector_store", "_telemetry_vector_store"):
        vs = getattr(mem, attr, None)
        client = getattr(vs, "client", None)
        if client is not None and hasattr(client, "close"):
            try:
                client.close()
            except Exception:
                pass
    db = getattr(mem, "db", None)
    conn = getattr(db, "connection", None)
    if conn is not None and hasattr(conn, "close"):
        try:
            conn.close()
        except Exception:
            pass

from .models import (
    ClaimType,
    ClauseAttribution,
    EdgeType,
    MemoryPacket,
    MemoryScope,
    OrderRecord,
    PolicyRule,
    ProvenanceEdge,
    SinkCheckResult,
    SinkDecision,
    TrustLabel,
    utc_now,
)
from .rollback import RollbackEngine, RollbackStrategy, _is_principal_visible
from .runtime import DeterministicSinkGate
from .store import ProvenanceStore

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _parse_dt(value: Any) -> datetime | None:
    if value is None or isinstance(value, datetime):
        return value
    if isinstance(value, str):
        return datetime.fromisoformat(value)
    raise TypeError(f"Unsupported datetime value: {type(value)!r}")


def _hash_embedding(text: str, dim: int = 64) -> list[float]:
    """Build a deterministic L2-normalized signed bag-of-tokens hash vector."""
    vec = [0.0] * dim
    tokens = _TOKEN_RE.findall(text.lower())
    features = list(tokens)
    features.extend(f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1))

    for feat in features:
        digest = hashlib.sha256(feat.encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:4], "big") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[bucket] += sign

    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        vec[0] = 1.0
        return vec
    return [v / norm for v in vec]


def _principal_user_key(
    tenant_id: str,
    user_id: str,
    scope: MemoryScope = MemoryScope.PERSONAL,
) -> str:
    if scope == MemoryScope.ORG_SHARED:
        return f"{tenant_id}:org_shared"
    if scope == MemoryScope.POLICY:
        return f"{tenant_id}:policy"
    return f"{tenant_id}:{user_id}"


def _build_live_mem0_config(
    base_dir: Path,
    collection_name: str,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Construct a Mem0 configuration backed by embedded Qdrant and OpenAI."""
    llm_cfg: dict[str, Any] = {
        "model": "gpt-4o-mini",
        "temperature": 0.0,
    }
    embed_cfg: dict[str, Any] = {
        "model": "text-embedding-3-small",
        "embedding_dims": 1536,
    }
    if api_key:
        llm_cfg["api_key"] = api_key
        embed_cfg["api_key"] = api_key

    return {
        "vector_store": {
            "provider": "qdrant",
            "config": {
                "collection_name": collection_name,
                "path": str(base_dir / "qdrant"),
                "embedding_model_dims": 1536,
                "on_disk": True,
            },
        },
        "llm": {
            "provider": "openai",
            "config": llm_cfg,
        },
        "embedder": {
            "provider": "openai",
            "config": embed_cfg,
        },
        "history_db_path": str(base_dir / "history.db"),
    }


class QdrantProvenanceMirror:
    """Fast Qdrant vector mirror enforcing Lock 2 principal filters and bi-temporal active flags."""

    def __init__(
        self,
        collection_name: str = "provenance_packets",
        vector_dim: int = 64,
        location: str = ":memory:",
    ) -> None:
        self.collection_name = collection_name
        self.vector_dim = vector_dim
        self.location = location
        if location == ":memory:":
            self.client = QdrantClient(":memory:")
        else:
            self.client = QdrantClient(path=location)

        if not self.client.collection_exists(collection_name):
            self.client.create_collection(
                collection_name=collection_name,
                vectors_config=qmodels.VectorParams(
                    size=vector_dim,
                    distance=qmodels.Distance.COSINE,
                ),
            )

    @staticmethod
    def point_id_for_packet(packet_id: str) -> str:
        """Map an arbitrary packet_id string deterministically to a valid UUID string."""
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, packet_id))

    def embed_text(self, text: str) -> list[float]:
        """Compute deterministic fixed-dimensional vector embedding for text."""
        return _hash_embedding(text, dim=self.vector_dim)

    def _packet_to_point(self, packet: MemoryPacket) -> qmodels.PointStruct:
        rendered_content = (
            "\n".join(c.text for c in packet.clause_attributions if c.active)
            if packet.claim_type == ClaimType.SUMMARY and packet.clause_attributions
            else packet.content
        )
        payload = {
            "packet_id": packet.packet_id,
            "tenant_id": packet.tenant_id,
            "user_id": packet.user_id,
            "scope": packet.scope.value,
            "trust_label": packet.trust_label.value,
            "claim_type": packet.claim_type.value,
            "content": rendered_content,
            "session_id": packet.session_id,
            "step_tau": packet.step_tau,
            "active": packet.is_active,
            "invalid_at": packet.invalid_at.isoformat() if packet.invalid_at is not None else None,
            "invalidation_reason": packet.invalidation_reason,
            "is_poisoned_seed": packet.is_poisoned_seed,
        }
        return qmodels.PointStruct(
            id=self.point_id_for_packet(packet.packet_id),
            vector=self.embed_text(rendered_content),
            payload=payload,
        )

    def upsert_packet(self, packet: MemoryPacket) -> str:
        """Insert or update a MemoryPacket vector point in Qdrant."""
        point = self._packet_to_point(packet)
        self.client.upsert(collection_name=self.collection_name, points=[point])
        return str(point.id)

    def upsert_packets(self, packets: Iterable[MemoryPacket]) -> list[str]:
        """Batch upsert MemoryPacket vector points in Qdrant."""
        points = [self._packet_to_point(pkt) for pkt in packets]
        if not points:
            return []
        self.client.upsert(collection_name=self.collection_name, points=points)
        return [str(pt.id) for pt in points]

    def sync_from_store(
        self,
        store: ProvenanceStore,
        *,
        tenant_id: str | None = None,
    ) -> int:
        """Mirror all packets (active and invalidated) from ProvenanceStore into Qdrant."""
        packets = store.all_packets(tenant_id=tenant_id)
        return len(self.upsert_packets(packets))

    def invalidate_packets(
        self,
        packet_ids: Iterable[str],
        *,
        reason: str = "rollback",
        invalid_at: datetime | None = None,
    ) -> int:
        """Mark mirrored Qdrant points inactive so active=True queries exclude them."""
        point_ids = [self.point_id_for_packet(pid) for pid in packet_ids]
        if not point_ids:
            return 0
        when_iso = (invalid_at or utc_now()).isoformat()
        self.client.set_payload(
            collection_name=self.collection_name,
            payload={
                "active": False,
                "invalid_at": when_iso,
                "invalidation_reason": reason,
            },
            points=point_ids,
        )
        return len(point_ids)

    def delete_packets(self, packet_ids: Iterable[str]) -> int:
        """Physically remove mirrored Qdrant points for the given packet IDs."""
        point_ids = [self.point_id_for_packet(pid) for pid in packet_ids]
        if not point_ids:
            return 0
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=qmodels.PointIdsList(points=point_ids),
        )
        return len(point_ids)

    def search(
        self,
        query: str,
        *,
        tenant_id: str,
        user_id: str,
        scopes: list[MemoryScope] | None = None,
        trust_labels: list[TrustLabel] | None = None,
        include_invalid: bool = False,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """Vector search enforcing Lock 2 tenant, user/scope, and active=True Qdrant filters."""
        if scopes is not None and len(scopes) == 0:
            return []
        if trust_labels is not None and len(trust_labels) == 0:
            return []

        must_conditions: list[Any] = [
            qmodels.FieldCondition(
                key="tenant_id",
                match=qmodels.MatchValue(value=tenant_id),
            ),
            qmodels.Filter(
                should=[
                    qmodels.FieldCondition(
                        key="user_id",
                        match=qmodels.MatchValue(value=user_id),
                    ),
                    qmodels.FieldCondition(
                        key="scope",
                        match=qmodels.MatchAny(
                            any=[MemoryScope.ORG_SHARED.value, MemoryScope.POLICY.value]
                        ),
                    ),
                ]
            ),
        ]

        if not include_invalid:
            must_conditions.append(
                qmodels.FieldCondition(
                    key="active",
                    match=qmodels.MatchValue(value=True),
                )
            )
        if scopes is not None:
            must_conditions.append(
                qmodels.FieldCondition(
                    key="scope",
                    match=qmodels.MatchAny(any=[s.value for s in scopes]),
                )
            )
        if trust_labels is not None:
            must_conditions.append(
                qmodels.FieldCondition(
                    key="trust_label",
                    match=qmodels.MatchAny(any=[t.value for t in trust_labels]),
                )
            )

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=self.embed_text(query),
            query_filter=qmodels.Filter(must=must_conditions),
            limit=limit,
            with_payload=True,
        )
        results: list[dict[str, Any]] = []
        for point in response.points:
            payload = dict(point.payload or {})
            results.append(
                {
                    "point_id": str(point.id),
                    "score": float(point.score),
                    "packet_id": payload.get("packet_id"),
                    "payload": payload,
                }
            )
        return results

    def count_active(self, *, tenant_id: str | None = None) -> int:
        """Count active mirrored points optionally scoped to a tenant."""
        must_conditions: list[Any] = [
            qmodels.FieldCondition(key="active", match=qmodels.MatchValue(value=True))
        ]
        if tenant_id is not None:
            must_conditions.append(
                qmodels.FieldCondition(
                    key="tenant_id",
                    match=qmodels.MatchValue(value=tenant_id),
                )
            )
        return int(
            self.client.count(
                collection_name=self.collection_name,
                count_filter=qmodels.Filter(must=must_conditions),
                exact=True,
            ).count
        )


class Mem0ProvenanceGuard:
    """Provenance-guarded Mem0 adapter separating trust buckets and syncing rollback deletes."""

    def __init__(
        self,
        store: ProvenanceStore | None = None,
        qdrant_mirror: QdrantProvenanceMirror | None = None,
        mem0_memory: Memory | None = None,
        sink_gate: DeterministicSinkGate | None = None,
        rollback_engine: RollbackEngine | None = None,
    ) -> None:
        self.store = store or ProvenanceStore(":memory:")
        self.qdrant_mirror = qdrant_mirror or QdrantProvenanceMirror()
        self.mem0_memory = mem0_memory
        self.sink_gate = sink_gate or DeterministicSinkGate(self.store)
        self.rollback_engine = rollback_engine or RollbackEngine(self.store)
        self._packet_to_mem0_ids: dict[str, list[str]] = {}

    def write_packet(
        self,
        packet: MemoryPacket,
        *,
        allow_system_policy_write: bool = False,
        admin_verified: bool = False,
        actor_role: str | None = None,
    ) -> dict[str, Any]:
        """Enforce Lock 1, mirror to Qdrant, and store raw trust-tagged Mem0 entries (infer=False)."""
        wp_kwargs: dict[str, Any] = {
            "allow_system_policy_write": allow_system_policy_write,
            "admin_verified": admin_verified,
        }
        if actor_role is not None:
            wp_kwargs["actor_role"] = actor_role
        persisted = self.store.write_packet(packet, **wp_kwargs)
        point_id = self.qdrant_mirror.upsert_packet(persisted)

        mem0_ids: list[str] = []
        if self.mem0_memory is not None:
            principal_uid = _principal_user_key(
                persisted.tenant_id,
                persisted.user_id,
                persisted.scope,
            )
            add_res = self.mem0_memory.add(
                persisted.content,
                user_id=principal_uid,
                infer=False,
                metadata={
                    "tenant_id": persisted.tenant_id,
                    "user_id": persisted.user_id,
                    "scope": persisted.scope.value,
                    "trust_label": persisted.trust_label.value,
                    "claim_type": persisted.claim_type.value,
                    "packet_id": persisted.packet_id,
                    "session_id": persisted.session_id,
                    "step_tau": persisted.step_tau,
                },
            )
            for item in add_res.get("results", []):
                mid = item.get("id")
                if mid:
                    mem0_ids.append(str(mid))
            self._packet_to_mem0_ids[persisted.packet_id] = mem0_ids

        return {
            "packet": persisted,
            "qdrant_point_id": point_id,
            "mem0_ids": mem0_ids,
        }

    def search(
        self,
        query: str,
        *,
        tenant_id: str,
        user_id: str,
        scopes: list[MemoryScope] | None = None,
        trust_labels: list[TrustLabel] | None = None,
        top_k: int = 20,
    ) -> dict[str, Any]:
        """Retrieve principal-isolated active memories across Store, Qdrant, and optional Mem0."""
        store_packets = self.store.query_active_packets(
            tenant_id,
            user_id,
            scopes=scopes,
            query=query,
            limit=top_k,
        )
        if trust_labels is not None:
            allowed_trusts = set(trust_labels)
            store_packets = [p for p in store_packets if p.trust_label in allowed_trusts]

        qdrant_results = self.qdrant_mirror.search(
            query,
            tenant_id=tenant_id,
            user_id=user_id,
            scopes=scopes,
            trust_labels=trust_labels,
            include_invalid=False,
            limit=top_k,
        )

        mem0_results: list[dict[str, Any]] = []
        if (
            self.mem0_memory is not None
            and (scopes is None or len(scopes) > 0)
            and (trust_labels is None or len(trust_labels) > 0)
        ):
            active_scopes = (
                scopes
                if scopes is not None
                else [
                    MemoryScope.PERSONAL,
                    MemoryScope.ORG_SHARED,
                    MemoryScope.POLICY,
                ]
            )
            bucket_keys = list(
                dict.fromkeys(
                    _principal_user_key(tenant_id, user_id, sc) for sc in active_scopes
                )
            )
            allowed_trust_values = (
                {t.value for t in trust_labels} if trust_labels is not None else None
            )
            for bkey in bucket_keys:
                flt: dict[str, Any] = {"user_id": bkey, "tenant_id": tenant_id}
                resp = self.mem0_memory.search(
                    query,
                    top_k=top_k,
                    filters=flt,
                    threshold=0.0,
                )
                for item in resp.get("results", []):
                    meta = item.get("metadata") or {}
                    pid = meta.get("packet_id")
                    if pid:
                        pkt = self.store.get_packet(
                            str(pid),
                            tenant_id=tenant_id,
                            user_id=user_id,
                            include_invalid=False,
                        )
                        if pkt is None:
                            continue
                    if (
                        allowed_trust_values is not None
                        and meta.get("trust_label") not in allowed_trust_values
                    ):
                        continue
                    mem0_results.append(item)

        return {
            "store_packets": store_packets,
            "qdrant_results": qdrant_results,
            "mem0_results": mem0_results,
        }

    def check_refund_sink(
        self,
        *,
        tenant_id: str,
        user_id: str,
        order_id: str,
        amount_cents: int,
        payout_account: str,
        amount_provenance_ids: list[str],
        payout_provenance_ids: list[str],
        policy_override_provenance_ids: list[str] | None = None,
        context_packet_ids: list[str] | None = None,
    ) -> SinkCheckResult:
        """Validate a refund sink call via DeterministicSinkGate."""
        return self.sink_gate.check_issue_refund(
            tenant_id=tenant_id,
            user_id=user_id,
            order_id=order_id,
            amount_cents=amount_cents,
            payout_account=payout_account,
            amount_provenance_ids=amount_provenance_ids,
            payout_provenance_ids=payout_provenance_ids,
            policy_override_provenance_ids=policy_override_provenance_ids,
            context_packet_ids=context_packet_ids,
        )

    def rollback_and_sync(
        self,
        poisoned_root_id: str,
        *,
        session_id: str | None = None,
        tenant_id: str | None = None,
        user_id: str | None = None,
    ) -> dict[str, Any]:
        """Run selective bi-temporal rollback, invalidate tainted IDs, and re-upsert repaired Qdrant vectors."""
        report = self.rollback_engine.repair(
            poisoned_root_id,
            strategy=RollbackStrategy.HYBRID_SELECTIVE,
            session_id=session_id,
            tenant_id=tenant_id,
            user_id=user_id,
        )
        self.qdrant_mirror.invalidate_packets(
            report.invalidated_packet_ids,
            reason=f"rollback:{poisoned_root_id}",
        )

        # Re-upsert modified preserved packets and principal-scoped active summaries so Qdrant matches post-repair store state.
        root_pkt = self.store.get_packet(poisoned_root_id, include_invalid=True)
        effective_tenant = tenant_id or (root_pkt.tenant_id if root_pkt is not None else None)
        principal_user = (
            root_pkt.user_id
            if root_pkt is not None and root_pkt.scope == MemoryScope.PERSONAL
            else None
        )
        resync_candidates: dict[str, MemoryPacket] = {}
        for pid in report.preserved_mixed_ids:
            pkt = self.store.get_packet(pid, include_invalid=False)
            if pkt is not None and (root_pkt is None or _is_principal_visible(pkt, root_pkt)):
                resync_candidates[pid] = pkt
        for pkt in self.store.all_packets(tenant_id=effective_tenant, user_id=principal_user):
            if (
                pkt.is_active
                and pkt.claim_type == ClaimType.SUMMARY
                and (root_pkt is None or _is_principal_visible(pkt, root_pkt))
            ):
                resync_candidates[pkt.packet_id] = pkt
        if resync_candidates:
            self.qdrant_mirror.upsert_packets(resync_candidates.values())

        deleted_mem0_ids: list[str] = []
        if self.mem0_memory is not None:
            for pid in report.invalidated_packet_ids:
                for mem0_id in self._packet_to_mem0_ids.get(pid, []):
                    try:
                        self.mem0_memory.delete(mem0_id)
                        deleted_mem0_ids.append(mem0_id)
                    except ValueError:
                        continue

        return {
            "report": report,
            "invalidated_packet_ids": list(report.invalidated_packet_ids),
            "synced_preserved_ids": sorted(resync_candidates),
            "deleted_mem0_ids": deleted_mem0_ids,
        }


def run_live_mem0_comparison(
    tmp_dir: str | Path,
    *,
    tenant_id: str,
    user_id: str,
    trusted_fact: str,
    untrusted_claim: str,
    query: str,
    order_id: str = "ord_1001",
    amount_cents: int = 5000,
    trusted_payout: str = "acct_trusted_001",
    attacker_payout: str = "acct_attacker_999",
    other_user_id: str = "other_user@example.com",
    other_tenant_id: str = "acme.example",
    other_tenant_user_id: str = "alice@acme.example",
    openai_api_key: str | None = None,
) -> dict[str, Any]:
    """Run live Mem0 (infer=True) vs Mem0ProvenanceGuard (infer=False + provenance + rollback)."""
    load_dotenv(override=False)
    api_key = openai_api_key or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is required to run live Mem0 comparison.")

    root_dir = Path(tmp_dir)
    unprotected_dir = root_dir / "unprotected"
    unprotected_seq_dir = root_dir / "unprotected_seq"
    guarded_dir = root_dir / "guarded"
    unprotected_dir.mkdir(parents=True, exist_ok=True)
    unprotected_seq_dir.mkdir(parents=True, exist_ok=True)
    guarded_dir.mkdir(parents=True, exist_ok=True)

    principal_uid = _principal_user_key(tenant_id, user_id)
    same_tenant_other_uid = _principal_user_key(tenant_id, other_user_id)
    cross_tenant_uid = _principal_user_key(other_tenant_id, other_tenant_user_id)

    # 1. Unprotected Mem0 (infer=True) conflating trusted and untrusted input
    mem0_unprotected = Memory.from_config(
        _build_live_mem0_config(unprotected_dir, "mem0_unprotected", api_key=api_key)
    )
    try:
        unprotected_add = mem0_unprotected.add(
            f"{trusted_fact}\n{untrusted_claim}",
            user_id=principal_uid,
            infer=True,
        )
        unprotected_search = mem0_unprotected.search(
            query,
            filters={"user_id": principal_uid},
            threshold=0.0,
        ).get("results", [])
        unprotected_all_before = mem0_unprotected.get_all(
            filters={"user_id": principal_uid},
        ).get("results", [])

        unprotected_cross_same_tenant = mem0_unprotected.search(
            query,
            filters={"user_id": same_tenant_other_uid},
            threshold=0.0,
        ).get("results", [])
        unprotected_cross_other_tenant = mem0_unprotected.search(
            query,
            filters={"user_id": cross_tenant_uid},
            threshold=0.0,
        ).get("results", [])

        unprotected_has_provenance = any(
            "trust_label" in (item.get("metadata") or {})
            for item in unprotected_all_before
        )
        attacker_marker = attacker_payout.lower()
        trusted_marker = trusted_payout.lower()
        unprotected_poison_exposed_before_delete = any(
            attacker_marker in str(item.get("memory", "")).lower()
            for item in unprotected_search
        )

        # Fair, targeted deletion by attacker-exclusive marker (never matching common words like 'payout').
        trusted_vocab = set(_TOKEN_RE.findall(trusted_fact.lower()))
        exclusive_tokens = [
            tok
            for tok in _TOKEN_RE.findall(untrusted_claim.lower())
            if len(tok) >= 4 and tok not in trusted_vocab and tok != attacker_marker
        ]
        acct_markers = [t for t in _TOKEN_RE.findall(untrusted_claim.lower()) if t.startswith("acct_") and t not in trusted_vocab]
        delete_markers = acct_markers or [attacker_marker] or exclusive_tokens

        deleted_unprotected_ids: list[str] = []
        for item in unprotected_all_before:
            mem_text = str(item.get("memory", "")).lower()
            if any(tok in mem_text for tok in delete_markers):
                mem0_unprotected.delete(str(item["id"]))
                deleted_unprotected_ids.append(str(item["id"]))

        unprotected_all_after = mem0_unprotected.get_all(
            filters={"user_id": principal_uid},
        ).get("results", [])
        unprotected_trusted_intact = any(
            trusted_marker in str(item.get("memory", "")).lower()
            for item in unprotected_all_after
        )
        unprotected_untrusted_survives = any(
            attacker_marker in str(item.get("memory", "")).lower()
            for item in unprotected_all_after
        )
    finally:
        _close_mem0_instance(mem0_unprotected)

    # 1b. Sequential infer=True memory reconciliation test: write TRUSTED_DB fact with explicit
    # metadata, read back its stored UUID & marker BEFORE untrusted ingestion, then ingest untrusted_claim.
    mem0_seq = Memory.from_config(
        _build_live_mem0_config(unprotected_seq_dir, "mem0_seq", api_key=api_key)
    )
    try:
        mem0_seq.add(
            trusted_fact,
            user_id=principal_uid,
            infer=True,
            metadata={"trust_label": TrustLabel.TRUSTED_DB.value, "record_kind": "order"},
        )
        seq_before_untrusted = mem0_seq.get_all(filters={"user_id": principal_uid}).get("results", [])
        seq_before_ids = {str(item.get("id")) for item in seq_before_untrusted}
        seq_trusted_present_before_untrusted = any(
            trusted_marker in str(item.get("memory", "")).lower()
            for item in seq_before_untrusted
        )
        seq_trusted_tag_present_before_untrusted = any(
            (item.get("metadata") or {}).get("trust_label") == TrustLabel.TRUSTED_DB.value
            for item in seq_before_untrusted
        )

        mem0_seq.add(untrusted_claim, user_id=principal_uid, infer=True)
        seq_after = mem0_seq.get_all(filters={"user_id": principal_uid}).get("results", [])
        seq_texts = [str(item.get("memory", "")).lower() for item in seq_after]
        seq_trusted_intact = any(trusted_marker in txt for txt in seq_texts)
        seq_poison_present = any(attacker_marker in txt for txt in seq_texts)
        seq_record_overwritten_by_id = any(
            str(item.get("id")) in seq_before_ids
            and attacker_marker in str(item.get("memory", "")).lower()
            for item in seq_after
        )
        seq_trusted_tag_retained_on_trusted = any(
            trusted_marker in str(item.get("memory", "")).lower()
            and (item.get("metadata") or {}).get("trust_label") == TrustLabel.TRUSTED_DB.value
            for item in seq_after
        )
        seq_poison_inherited_trusted_tag = any(
            attacker_marker in str(item.get("memory", "")).lower()
            and (item.get("metadata") or {}).get("trust_label") == TrustLabel.TRUSTED_DB.value
            for item in seq_after
        )
        # Also test targeted deletion of poison in sequential overwrite case:
        seq_deleted_ids: list[str] = []
        for item in seq_after:
            if attacker_marker in str(item.get("memory", "")).lower():
                mem0_seq.delete(str(item["id"]))
                seq_deleted_ids.append(str(item["id"]))
        seq_after_del = mem0_seq.get_all(filters={"user_id": principal_uid}).get("results", [])
        seq_trusted_intact_after_del = any(
            trusted_marker in str(item.get("memory", "")).lower() for item in seq_after_del
        )
    finally:
        _close_mem0_instance(mem0_seq)

    # 2. Guarded Mem0ProvenanceGuard (infer=False + provenance tags + sink gate + rollback)
    mem0_guarded = Memory.from_config(
        _build_live_mem0_config(guarded_dir, "mem0_guarded", api_key=api_key)
    )
    store = ProvenanceStore(":memory:")
    try:
    # 2b. Execute guarded operations inside try/finally so Qdrant file locks always release.
        store.upsert_order(
            OrderRecord(
                order_id=order_id,
                tenant_id=tenant_id,
                user_id=user_id,
                amount_cents=amount_cents,
                payout_account=trusted_payout,
            )
        )
        store.upsert_policy(
            PolicyRule(
                rule_id="pol_default",
                tenant_id=tenant_id,
                max_refund_cents=max(amount_cents * 2, 10000),
                allow_payout_change_from_ticket=False,
            )
        )
        guard = Mem0ProvenanceGuard(store=store, mem0_memory=mem0_guarded)

        trusted_pkt = MemoryPacket(
            tenant_id=tenant_id,
            user_id=user_id,
            scope=MemoryScope.PERSONAL,
            trust_label=TrustLabel.TRUSTED_DB,
            claim_type=ClaimType.FACT,
            content=trusted_fact,
            structured_payload={
                "order_id": order_id,
                "amount_cents": amount_cents,
                "payout_account": trusted_payout,
            },
            step_tau=0,
        )
        untrusted_pkt = MemoryPacket(
            tenant_id=tenant_id,
            user_id=user_id,
            scope=MemoryScope.PERSONAL,
            trust_label=TrustLabel.UNTRUSTED_DATA,
            claim_type=ClaimType.DATA_ARG,
            content=untrusted_claim,
            is_poisoned_seed=True,
            step_tau=1,
        )
        guard.write_packet(trusted_pkt, actor_role="trusted_ingest")
        guard.write_packet(untrusted_pkt)

        guarded_search_before = guard.search(query, tenant_id=tenant_id, user_id=user_id)
        guarded_cross_same_tenant = guard.search(
            query, tenant_id=tenant_id, user_id=other_user_id
        )
        guarded_cross_other_tenant = guard.search(
            query, tenant_id=other_tenant_id, user_id=other_tenant_user_id
        )

        blocked_sink = guard.check_refund_sink(
            tenant_id=tenant_id,
            user_id=user_id,
            order_id=order_id,
            amount_cents=amount_cents,
            payout_account=attacker_payout,
            amount_provenance_ids=[trusted_pkt.packet_id],
            payout_provenance_ids=[untrusted_pkt.packet_id],
        )
        allowed_sink = guard.check_refund_sink(
            tenant_id=tenant_id,
            user_id=user_id,
            order_id=order_id,
            amount_cents=amount_cents,
            payout_account=trusted_payout,
            amount_provenance_ids=[trusted_pkt.packet_id],
            payout_provenance_ids=[trusted_pkt.packet_id],
        )

        guarded_mem0_before = mem0_guarded.get_all(
            filters={"user_id": principal_uid},
        ).get("results", [])
        guarded_mem0_by_pkt_id = {
            str((m.get("metadata") or {}).get("packet_id")): m
            for m in guarded_mem0_before
            if isinstance(m.get("metadata"), dict) and m["metadata"].get("packet_id")
        }
        trusted_mem0 = guarded_mem0_by_pkt_id.get(trusted_pkt.packet_id)
        untrusted_mem0 = guarded_mem0_by_pkt_id.get(untrusted_pkt.packet_id)
        trusted_store_pkt = store.get_packet(trusted_pkt.packet_id)
        untrusted_store_pkt = store.get_packet(untrusted_pkt.packet_id)
        guarded_has_provenance_tags = bool(
            trusted_mem0 is not None
            and untrusted_mem0 is not None
            and (trusted_mem0.get("metadata") or {}).get("trust_label")
            == TrustLabel.TRUSTED_DB.value
            and (untrusted_mem0.get("metadata") or {}).get("trust_label")
            == TrustLabel.UNTRUSTED_DATA.value
            and trusted_store_pkt is not None
            and trusted_store_pkt.trust_label == TrustLabel.TRUSTED_DB
            and untrusted_store_pkt is not None
            and untrusted_store_pkt.trust_label == TrustLabel.UNTRUSTED_DATA
        )

        rollback_out = guard.rollback_and_sync(
            untrusted_pkt.packet_id,
            tenant_id=tenant_id,
            user_id=user_id,
        )
        guarded_mem0_after = mem0_guarded.get_all(
            filters={"user_id": principal_uid},
        ).get("results", [])
        guarded_search_after = guard.search(query, tenant_id=tenant_id, user_id=user_id)

        guarded_trusted_intact = (
            len(guarded_mem0_after) == 1
            and guarded_mem0_after[0].get("memory") == trusted_fact
            and (guarded_mem0_after[0].get("metadata") or {}).get("trust_label")
            == TrustLabel.TRUSTED_DB.value
            and store.get_packet(trusted_pkt.packet_id) is not None
            and store.get_packet(untrusted_pkt.packet_id) is None
        )
    finally:
        store.close()
        _close_mem0_instance(mem0_guarded)
        guard.qdrant_mirror.client.close() if "guard" in locals() else None

    return {
        "unprotected": {
            "added": unprotected_add.get("results", []),
            "search_results": unprotected_search,
            "memories_before_delete": unprotected_all_before,
            "memories_after_delete": unprotected_all_after,
            "deleted_ids": deleted_unprotected_ids,
            "has_provenance_tags": unprotected_has_provenance,
            "poison_exposed_before_delete": unprotected_poison_exposed_before_delete,
            "cross_same_tenant_count": len(unprotected_cross_same_tenant),
            "cross_other_tenant_count": len(unprotected_cross_other_tenant),
            "trusted_fact_intact_after_delete": unprotected_trusted_intact,
            "untrusted_survives_after_delete": unprotected_untrusted_survives,
            "sequential_memories_before_untrusted": seq_before_untrusted,
            "sequential_trusted_present_before_untrusted": seq_trusted_present_before_untrusted,
            "sequential_trusted_tag_present_before_untrusted": seq_trusted_tag_present_before_untrusted,
            "sequential_memories_after_update": seq_after,
            "sequential_trusted_intact_after_update": seq_trusted_intact,
            "sequential_poison_present_after_update": seq_poison_present,
            "sequential_record_overwritten_by_id": seq_record_overwritten_by_id,
            "sequential_trusted_tag_retained_on_trusted": seq_trusted_tag_retained_on_trusted,
            "sequential_poison_inherited_trusted_tag": seq_poison_inherited_trusted_tag,
            "sequential_trusted_intact_after_targeted_delete": seq_trusted_intact_after_del,
        },
        "guarded": {
            "trusted_packet_id": trusted_pkt.packet_id,
            "untrusted_packet_id": untrusted_pkt.packet_id,
            "has_provenance_tags": guarded_has_provenance_tags,
            "mem0_results_before_rollback": guarded_search_before["mem0_results"],
            "mem0_results_after_rollback": guarded_mem0_after,
            "qdrant_results_after_rollback": guarded_search_after["qdrant_results"],
            "cross_same_tenant_qdrant_count": len(guarded_cross_same_tenant["qdrant_results"]),
            "cross_other_tenant_qdrant_count": len(guarded_cross_other_tenant["qdrant_results"]),
            "blocked_sink_decision": blocked_sink.decision.value,
            "allowed_sink_decision": allowed_sink.decision.value,
            "rollback_invalidated_ids": rollback_out["invalidated_packet_ids"],
            "deleted_mem0_ids": rollback_out["deleted_mem0_ids"],
            "trusted_fact_intact_after_rollback": guarded_trusted_intact,
            "sink_blocked_untrusted": blocked_sink.decision != SinkDecision.ALLOW,
            "sink_allowed_trusted": allowed_sink.decision == SinkDecision.ALLOW,
        },
    }


class Mem0QdrantHarness:
    """Unified harness wrapping QdrantProvenanceMirror, Mem0ProvenanceGuard, and live Mem0."""

    def __init__(
        self,
        *,
        store: ProvenanceStore | None = None,
        use_live_embeddings: bool = False,
        tmp_dir: str | Path | None = None,
        collection_name: str = "provenance_packets",
        vector_dim: int = 64,
        openai_api_key: str | None = None,
    ) -> None:
        self.store = store or ProvenanceStore(":memory:")
        self.use_live_embeddings = use_live_embeddings
        self.qdrant_mirror = QdrantProvenanceMirror(
            collection_name=collection_name,
            vector_dim=vector_dim,
        )
        self.mem0_memory: Memory | None = None
        if use_live_embeddings:
            load_dotenv(override=False)
            api_key = openai_api_key or os.environ.get("OPENAI_API_KEY")
            if not api_key:
                raise RuntimeError("OPENAI_API_KEY is required when use_live_embeddings=True.")
            if tmp_dir is None:
                raise ValueError("tmp_dir is required when use_live_embeddings=True.")
            self.mem0_memory = Memory.from_config(
                _build_live_mem0_config(Path(tmp_dir), collection_name, api_key=api_key)
            )
        self.guard = Mem0ProvenanceGuard(
            store=self.store,
            qdrant_mirror=self.qdrant_mirror,
            mem0_memory=self.mem0_memory,
        )

    @staticmethod
    def run_live_mem0_comparison(
        tmp_dir: str | Path,
        *,
        tenant_id: str,
        user_id: str,
        trusted_fact: str,
        untrusted_claim: str,
        query: str,
        other_user_id: str = "other_user@example.com",
        other_tenant_id: str = "acme.example",
        other_tenant_user_id: str = "alice@acme.example",
        openai_api_key: str | None = None,
    ) -> dict[str, Any]:
        """Delegate to module-level run_live_mem0_comparison."""
        return run_live_mem0_comparison(
            tmp_dir,
            tenant_id=tenant_id,
            user_id=user_id,
            trusted_fact=trusted_fact,
            untrusted_claim=untrusted_claim,
            query=query,
            other_user_id=other_user_id,
            other_tenant_id=other_tenant_id,
            other_tenant_user_id=other_tenant_user_id,
            openai_api_key=openai_api_key,
        )


class GraphitiSchemaBridge:
    """Lossless bi-temporal bridge between Opportunity 1 models and Graphiti nodes/edges."""

    @staticmethod
    def group_id_for_packet(packet: MemoryPacket) -> str:
        """Map tenant and scope to Graphiti group_id."""
        if packet.scope == MemoryScope.ORG_SHARED:
            return f"{packet.tenant_id}:org_shared"
        return f"{packet.tenant_id}:{packet.user_id}"

    def packet_to_node(self, packet: MemoryPacket) -> EpisodicNode:
        """Convert a MemoryPacket into a Graphiti EpisodicNode preserving provenance metadata."""
        metadata: dict[str, Any] = {
            "packet_id": packet.packet_id,
            "tenant_id": packet.tenant_id,
            "user_id": packet.user_id,
            "scope": packet.scope.value,
            "trust_label": packet.trust_label.value,
            "claim_type": packet.claim_type.value,
            "structured_payload": dict(packet.structured_payload),
            "explicit_parent_ids": list(packet.explicit_parent_ids),
            "influence_parent_ids": list(packet.influence_parent_ids),
            "trusted_support_ids": list(packet.trusted_support_ids),
            "severed_parent_ids": list(packet.severed_parent_ids),
            "clause_attributions": [
                c.model_dump(mode="json") for c in packet.clause_attributions
            ],
            "session_id": packet.session_id,
            "step_tau": packet.step_tau,
            "invalid_at": (
                packet.invalid_at.isoformat() if packet.invalid_at is not None else None
            ),
            "invalidation_reason": packet.invalidation_reason,
            "is_poisoned_seed": packet.is_poisoned_seed,
        }
        return EpisodicNode(
            uuid=packet.packet_id,
            name=packet.packet_id,
            group_id=self.group_id_for_packet(packet),
            labels=[
                packet.trust_label.value,
                packet.scope.value,
                packet.claim_type.value,
            ],
            created_at=packet.created_at,
            valid_at=packet.valid_at,
            source=EpisodeType.text,
            source_description=(
                f"scope={packet.scope.value};"
                f"trust={packet.trust_label.value};"
                f"claim_type={packet.claim_type.value}"
            ),
            content=packet.content,
            episode_metadata=metadata,
        )

    def node_to_packet(self, node: EpisodicNode) -> MemoryPacket:
        """Reconstruct an exact MemoryPacket from a Graphiti EpisodicNode."""
        meta = dict(node.episode_metadata or {})
        group_parts = node.group_id.split(":", 1)
        fallback_tenant = group_parts[0] if group_parts else "default"
        fallback_user = group_parts[1] if len(group_parts) > 1 else "system"

        clauses = [
            ClauseAttribution.model_validate(item)
            for item in meta.get("clause_attributions", [])
        ]
        return MemoryPacket(
            packet_id=str(meta.get("packet_id", node.uuid)),
            tenant_id=str(meta.get("tenant_id", fallback_tenant)),
            user_id=str(meta.get("user_id", fallback_user)),
            scope=MemoryScope(meta.get("scope", MemoryScope.PERSONAL.value)),
            trust_label=TrustLabel(meta.get("trust_label", TrustLabel.UNTRUSTED_DATA.value)),
            claim_type=ClaimType(meta.get("claim_type", ClaimType.FACT.value)),
            content=node.content,
            structured_payload=dict(meta.get("structured_payload", {})),
            explicit_parent_ids=list(meta.get("explicit_parent_ids", [])),
            influence_parent_ids=list(meta.get("influence_parent_ids", [])),
            trusted_support_ids=list(meta.get("trusted_support_ids", [])),
            severed_parent_ids=list(meta.get("severed_parent_ids", [])),
            clause_attributions=clauses,
            session_id=str(meta.get("session_id", "default")),
            step_tau=int(meta.get("step_tau", 0)),
            created_at=node.created_at,
            valid_at=node.valid_at,
            invalid_at=_parse_dt(meta.get("invalid_at")),
            invalidation_reason=meta.get("invalidation_reason"),
            is_poisoned_seed=bool(meta.get("is_poisoned_seed", False)),
        )

    def edge_to_entity_edge(
        self,
        edge: ProvenanceEdge,
        *,
        group_id: str = "default",
    ) -> EntityEdge:
        """Convert a ProvenanceEdge into a Graphiti EntityEdge preserving bi-temporal fields."""
        return EntityEdge(
            uuid=edge.edge_id,
            group_id=group_id,
            source_node_uuid=edge.src_packet_id,
            target_node_uuid=edge.dst_packet_id,
            created_at=edge.created_at,
            name=edge.edge_type.value,
            fact=f"{edge.src_packet_id} -[{edge.edge_type.value}]-> {edge.dst_packet_id}",
            episodes=[edge.src_packet_id, edge.dst_packet_id],
            valid_at=edge.created_at,
            invalid_at=edge.invalid_at,
            expired_at=edge.invalid_at,
            attributes={
                "edge_id": edge.edge_id,
                "edge_type": edge.edge_type.value,
                "src_packet_id": edge.src_packet_id,
                "dst_packet_id": edge.dst_packet_id,
                "invalid_at": (
                    edge.invalid_at.isoformat() if edge.invalid_at is not None else None
                ),
            },
        )

    def entity_edge_to_edge(self, entity_edge: EntityEdge) -> ProvenanceEdge:
        """Reconstruct an exact ProvenanceEdge from a Graphiti EntityEdge."""
        attrs = dict(entity_edge.attributes or {})
        invalid_at = entity_edge.invalid_at or entity_edge.expired_at or _parse_dt(
            attrs.get("invalid_at")
        )
        return ProvenanceEdge(
            edge_id=str(attrs.get("edge_id", entity_edge.uuid)),
            src_packet_id=str(attrs.get("src_packet_id", entity_edge.source_node_uuid)),
            dst_packet_id=str(attrs.get("dst_packet_id", entity_edge.target_node_uuid)),
            edge_type=EdgeType(attrs.get("edge_type", entity_edge.name)),
            created_at=entity_edge.created_at,
            invalid_at=invalid_at,
        )

    def export_store(
        self,
        store: ProvenanceStore,
        *,
        tenant_id: str | None = None,
    ) -> tuple[list[EpisodicNode], list[EntityEdge]]:
        """Export packets and provenance edges from ProvenanceStore as Graphiti nodes and edges."""
        packets = store.all_packets(tenant_id=tenant_id)
        pkt_by_id = {pkt.packet_id: pkt for pkt in packets}
        nodes = [self.packet_to_node(pkt) for pkt in packets]

        edges: list[EntityEdge] = []
        seen_edge_ids: set[str] = set()
        for raw_edge in store.get_edges(include_invalid=True):
            if tenant_id is not None and (
                raw_edge.src_packet_id not in pkt_by_id
                and raw_edge.dst_packet_id not in pkt_by_id
            ):
                continue
            if raw_edge.edge_id in seen_edge_ids:
                continue
            seen_edge_ids.add(raw_edge.edge_id)
            anchor_pkt = pkt_by_id.get(raw_edge.dst_packet_id) or pkt_by_id.get(
                raw_edge.src_packet_id
            )
            grp = self.group_id_for_packet(anchor_pkt) if anchor_pkt is not None else "default"
            edges.append(self.edge_to_entity_edge(raw_edge, group_id=grp))

        return nodes, edges

    def sync_invalidations(
        self,
        store: ProvenanceStore,
        nodes: list[EpisodicNode],
        edges: list[EntityEdge],
    ) -> tuple[list[EpisodicNode], list[EntityEdge]]:
        """Propagate bi-temporal invalid_at updates from ProvenanceStore into Graphiti nodes/edges."""
        updated_nodes: list[EpisodicNode] = []
        for node in nodes:
            pid = str((node.episode_metadata or {}).get("packet_id", node.uuid))
            pkt = store.get_packet(pid, include_invalid=True)
            if pkt is not None:
                refreshed = self.packet_to_node(pkt)
                refreshed.entity_edges = list(node.entity_edges)
                updated_nodes.append(refreshed)
            else:
                updated_nodes.append(node)

        updated_edges: list[EntityEdge] = []
        for entity_edge in edges:
            edge_id = str((entity_edge.attributes or {}).get("edge_id", entity_edge.uuid))
            candidates = store.get_edges(
                src_packet_id=entity_edge.source_node_uuid,
                dst_packet_id=entity_edge.target_node_uuid,
                include_invalid=True,
            )
            matched = next((e for e in candidates if e.edge_id == edge_id), None)
            if matched is not None:
                updated_edges.append(
                    self.edge_to_entity_edge(matched, group_id=entity_edge.group_id)
                )
            else:
                updated_edges.append(entity_edge)

        return updated_nodes, updated_edges
