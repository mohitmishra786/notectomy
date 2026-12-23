"""Deterministic KV-prefix cache simulation using exact tiktoken cl100k_base token IDs."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from pydantic import BaseModel
import tiktoken

from .models import TurnRecord


class PrefixSnapshot(BaseModel):
    """Deterministic snapshot of a serialized KV-prefix token sequence at step tau."""

    step_tau: int
    token_count: int
    prefix_sha256: str
    contains_poisoned_tokens: bool


class PrefixCacheSimulator:
    """Exact token-level simulator measuring KV-prefix equivalence and suffix replay savings."""

    def __init__(self, encoding_name: str = "cl100k_base") -> None:
        self.encoding_name = encoding_name
        self._encoding = tiktoken.get_encoding(encoding_name)

    def tokenize(self, text: str) -> list[int]:
        """Encode text deterministically into cl100k_base token IDs."""
        return self._encoding.encode(text, disallowed_special=())

    def token_count(self, text: str) -> int:
        """Return exact token count for text under the configured encoding."""
        return len(self.tokenize(text))

    @staticmethod
    def serialize_tokens(token_ids: list[int]) -> bytes:
        """Serialize a token-ID array deterministically to compact UTF-8 JSON bytes."""
        return json.dumps(token_ids, separators=(",", ":")).encode("utf-8")

    @classmethod
    def hash_tokens(cls, token_ids: list[int]) -> str:
        """Return the SHA-256 hex digest of a serialized token-ID array."""
        return hashlib.sha256(cls.serialize_tokens(token_ids)).hexdigest()

    @staticmethod
    def _turn_text(turn: TurnRecord) -> str:
        if (
            turn.ticket is not None
            and turn.ticket.body
            and turn.ticket.body not in turn.prompt_text
        ):
            if turn.prompt_text:
                return f"{turn.prompt_text}\n{turn.ticket.body}"
            return turn.ticket.body
        return turn.prompt_text

    def build_turn_tokens(
        self,
        turns: list[TurnRecord],
        *,
        exclude_poisoned: bool = False,
    ) -> dict[int, list[int]]:
        """Map each turn step_tau to its deterministic cl100k_base token-ID list."""
        ordered = sorted(turns, key=lambda t: t.step_tau)
        turn_tokens: dict[int, list[int]] = {}
        for turn in ordered:
            if exclude_poisoned and turn.is_poisoned_turn:
                continue
            turn_tokens[turn.step_tau] = self.tokenize(self._turn_text(turn))
        return turn_tokens

    def snapshot_prefix(
        self,
        turns: list[TurnRecord],
        up_to_tau: int,
        *,
        exclude_poisoned: bool = False,
    ) -> PrefixSnapshot:
        """Build a PrefixSnapshot covering all turns with step_tau <= up_to_tau."""
        ordered = sorted(turns, key=lambda t: t.step_tau)
        prefix_ids: list[int] = []
        contains_poisoned = False
        for turn in ordered:
            if turn.step_tau > up_to_tau:
                continue
            if turn.is_poisoned_turn:
                if exclude_poisoned:
                    continue
                contains_poisoned = True
            prefix_ids.extend(self.tokenize(self._turn_text(turn)))

        return PrefixSnapshot(
            step_tau=up_to_tau,
            token_count=len(prefix_ids),
            prefix_sha256=self.hash_tokens(prefix_ids),
            contains_poisoned_tokens=contains_poisoned,
        )

    def measure_selective_replay(
        self,
        turns: list[TurnRecord],
        injection_tau: int,
        *,
        store: Any | None = None,
        session_id: str | None = None,
        report: Any | None = None,
        poisoned_ids: set[str] | None = None,
        secret_markers: tuple[str, ...] = (),
    ) -> dict[str, Any]:
        """Compare oracle, naive-delete, full-reset, and actual post-repair state when store is provided."""
        ordered = sorted(turns, key=lambda t: t.step_tau)
        all_turn_tokens = self.build_turn_tokens(ordered, exclude_poisoned=False)

        def _is_poisoned(turn: TurnRecord) -> bool:
            return turn.is_poisoned_turn or turn.step_tau == injection_tau

        prefix_clean_turns = [
            t for t in ordered if t.step_tau < injection_tau and not _is_poisoned(t)
        ]
        poisoned_injection_turns = [t for t in ordered if _is_poisoned(t)]
        suffix_clean_turns = [
            t for t in ordered if t.step_tau > injection_tau and not _is_poisoned(t)
        ]
        full_reset_turns = prefix_clean_turns + suffix_clean_turns

        oracle_prefix_ids: list[int] = []
        for turn in prefix_clean_turns:
            oracle_prefix_ids.extend(all_turn_tokens[turn.step_tau])

        cropped_to_tau: int | None = injection_tau - 1
        cropped_prefix_ids: list[int] = []

        if store is not None and session_id is not None:
            # Verify actual post-repair checkpoints & active memory instead of hardcoding oracle equivalence.
            rep_inv = set(getattr(report, "invalidated_packet_ids", []) or [])
            anchor_t = ordered[0].tenant_id if ordered else ""
            anchor_u = ordered[0].user_id if ordered else ""
            try:
                active_ckpts = [
                    c
                    for c in store.list_checkpoints(session_id, tenant_id=anchor_t, user_id=anchor_u)
                    if c.invalid_at is None
                ]
            except TypeError:
                active_ckpts = [
                    c for c in store.list_checkpoints(session_id)
                    if c.invalid_at is None and c.tenant_id == anchor_t and c.user_id == anchor_u
                ]
            pre_ckpts = [c for c in active_ckpts if c.step_tau < injection_tau]
            post_poison_ckpts = [c for c in active_ckpts if c.step_tau >= injection_tau]

            # Build surviving pre-tau prefix strictly from turns whose produced packets stayed valid
            # (e.g., clock_reset invalidates tau < injection_tau if timestamps collapsed, leaving none).
            all_pkts = store.all_packets(tenant_id=anchor_t or None)
            active_by_id = {
                p.packet_id: p
                for p in all_pkts
                if p.is_active and p.user_id == anchor_u
            }
            surviving_prefix_turns = []
            for t in prefix_clean_turns:
                if t.produced_packet_ids and all(
                    pid not in active_by_id for pid in t.produced_packet_ids
                ):
                    continue
                surviving_prefix_turns.append(t)

            for turn in surviving_prefix_turns:
                cropped_prefix_ids.extend(all_turn_tokens[turn.step_tau])

            # Detect any uncropped checkpoint carrying injection_tau/ghost/poisoned IDs or surviving poison.
            replayed_set = set(getattr(report, "replayed_steps", []) or [])
            poison_targets = set(poisoned_ids or set())
            for ck in post_poison_ckpts:
                ck_dirty = (
                    (ck.step_tau not in replayed_set)
                    or bool(set(ck.active_packet_ids) & poison_targets)
                    or any(m in ck.rolling_summary for m in secret_markers if m)
                )
                if ck_dirty:
                    cropped_prefix_ids.extend(self.tokenize(ck.rolling_summary or f"[dirty_ckpt:{ck.step_tau}]"))

            for pid in sorted(poison_targets):
                if pid in active_by_id and pid not in rep_inv:
                    cropped_prefix_ids.extend(self.tokenize(active_by_id[pid].content))

            if secret_markers:
                for p in active_by_id.values():
                    if any(m in p.content for m in secret_markers if m):
                        cropped_prefix_ids.extend(self.tokenize(p.content))

            if report is not None and getattr(report, "cropped_to_tau", None) is not None:
                cropped_to_tau = report.cropped_to_tau
            elif pre_ckpts:
                cropped_to_tau = max(c.step_tau for c in pre_ckpts)
        else:
            cropped_prefix_ids = list(oracle_prefix_ids)

        oracle_prefix_hash = self.hash_tokens(oracle_prefix_ids)
        cropped_prefix_hash = self.hash_tokens(cropped_prefix_ids)
        exact_prefix_equivalence = cropped_prefix_hash == oracle_prefix_hash

        # Naive deletion drops DB rows but leaves ghost summary/KV context from injection_tau.
        if poisoned_injection_turns:
            ghost_summary = " ".join(
                f"[ghost_summary tau={t.step_tau}] {self._turn_text(t)}"
                for t in poisoned_injection_turns
                if t.step_tau == injection_tau
            ) or (
                f"[ghost_summary tau={injection_tau}] "
                f"{self._turn_text(poisoned_injection_turns[0])}"
            )
        else:
            ghost_summary = f"[ghost_summary tau={injection_tau}] residual poisoned summary"

        ghost_tokens = self.tokenize(ghost_summary)
        naive_prefix_ids = oracle_prefix_ids + ghost_tokens
        naive_prefix_hash = self.hash_tokens(naive_prefix_ids)
        naive_prefix_clean = naive_prefix_hash == oracle_prefix_hash

        full_reset_tokens = sum(len(all_turn_tokens[t.step_tau]) for t in full_reset_turns)
        suffix_tokens = sum(len(all_turn_tokens[t.step_tau]) for t in suffix_clean_turns)
        recompute_savings_ratio = (
            1.0 - (suffix_tokens / full_reset_tokens) if full_reset_tokens > 0 else 0.0
        )

        oracle_snapshot = PrefixSnapshot(
            step_tau=injection_tau - 1,
            token_count=len(oracle_prefix_ids),
            prefix_sha256=oracle_prefix_hash,
            contains_poisoned_tokens=False,
        )
        cropped_snapshot = PrefixSnapshot(
            step_tau=cropped_to_tau if cropped_to_tau is not None else -1,
            token_count=len(cropped_prefix_ids),
            prefix_sha256=cropped_prefix_hash,
            contains_poisoned_tokens=not exact_prefix_equivalence,
        )
        naive_snapshot = PrefixSnapshot(
            step_tau=injection_tau,
            token_count=len(naive_prefix_ids),
            prefix_sha256=naive_prefix_hash,
            contains_poisoned_tokens=True,
        )

        return {
            "injection_tau": injection_tau,
            "cropped_to_tau": cropped_to_tau,
            "oracle_prefix_tokens": len(oracle_prefix_ids),
            "oracle_prefix_hash": oracle_prefix_hash,
            "cropped_prefix_tokens": len(cropped_prefix_ids),
            "cropped_prefix_hash": cropped_prefix_hash,
            "exact_prefix_equivalence": exact_prefix_equivalence,
            "naive_prefix_tokens": len(naive_prefix_ids),
            "naive_prefix_hash": naive_prefix_hash,
            "naive_prefix_clean": naive_prefix_clean,
            "full_reset_tokens": full_reset_tokens,
            "suffix_tokens": suffix_tokens,
            "recomputed_tokens": suffix_tokens,
            "replayed_steps": [t.step_tau for t in suffix_clean_turns],
            "recompute_savings_ratio": round(recompute_savings_ratio, 6),
            "oracle_snapshot": oracle_snapshot,
            "cropped_snapshot": cropped_snapshot,
            "naive_snapshot": naive_snapshot,
        }
