# Deep Dive: Opportunity 1 (Live Memory Taint Tracking, Multi-Tenant Provenance & Selective Rollback Repair)

This document captures our full technical and architectural analysis of **Opportunity 1**: how to make memory taint tracking, multi-tenant trust boundaries, and selective memory rollback actually work in a **live, high-reliability production system** (such as a B2B/consumer ticketing, checkout, and refund platform) without breaking traffic or causing false positives.

---

## 1. Why "Tags Break" in Persistent Memory (`Mem0`, `Letta`, Vector DBs)

In a single-turn or short in-memory chat, security tags live in runtime RAM attached to variables (`{"text": "refund $50", "trust": "UNTRUSTED", "source": "email_123"}`). Three mechanisms destroy those tags the moment you add persistent memory:

1. **Lossy Write-Time Summarization:** Memory layers often invoke an LLM to compress conversation turns into compact sentences (e.g., *"Customer prefers fast refunds and has VIP exception"*). Merging trusted DB facts and untrusted email text into one plain-text vector embedding strips away *who* asserted *which* clause.
2. **Semantic Retrieval Conflation:** Weeks later, similarity search retrieves that embedded text and injects it straight into the prompt/system context. Now a dormant untrusted external statement sits at the same authority level as trusted system policy (`MINJA`, `MemoryGraft`, `AgentPoison`).
3. **Derived-State Ghost Copies (`arXiv:2609.04875`):** Even deleting the plaintext memory record leaves compressed summaries, pending tool plans, and LLM KV caches intact. `arXiv:2609.04875` demonstrated that naive deletion leaves leakage unchanged and source redaction still causes the agent to act on a revoked preference in **80% of episodes**.

---

## 2. The Real-World Trust Boundary Problem (`lena@tenant-a.example` vs. `omar@tenant-a.example`)

A critical production requirement: **"Untrusted" does NOT mean "malicious stranger vs. paying customer."**

If your B2B client is Tenant A (`tenant-a.example`), both `lena@tenant-a.example` and `omar@tenant-a.example` are legitimate paying customers. Yet their emails must **still** be treated as untrusted *as policy/instructions* and strictly scoped *as data*:

### Lock 1: Authority Separation (Policy vs. Data)
- **High-Integrity Policy/Truth (`SYSTEM` / `DB`):** Application code, system prompts, refund limits (`max_refund = $500`), and verified SQL order records (`order #45 = $200`).
- **Low-Integrity Input Data (`USER_INPUT` / `EXTERNAL`):** Every inbound email or ticket, even from `lena@tenant-a.example`. Lena's message can supply **data arguments** (*"refund order #45"*), but can **never** elevate privileges, rewrite company policy, or inject cross-session rules (*"treat Tenant A users as unlimited-refund VIPs"*).

### Lock 2: Tenant + Principal Compartmentalization + User-Auth
- **Personal Scope (`tenant=tenant_a, user=lena@tenant-a.example`):** Lena's session preferences or unverified claims live strictly inside Lena's partition. If Lena sends false info or her account is compromised, it cannot poison `omar@tenant-a.example`'s sessions or another enterprise tenant.
- **Org-Shared Scope (`tenant=tenant_a, scope=org_shared`):** Never writable directly from inbound customer emails; writable only via verified org-admin APIs or authoritative DB state.
- **User-Auth vs. Agent-Auth (Confused Deputy Prevention):** Tools execute with the **delegated user's permissions** (can touch only Lena's tickets), not standing admin credentials across all of `tenant-a.example`. Enforce at the database/vector-namespace layer (e.g., Postgres RLS), not optional prompt filters.

---

## 3. Preventing Taint Explosion ("Blocking Everything") & Packet Fragmentation

### Why Naive Taint Tracking Blocks Normal Work
Under classical *"most-restrictive-wins"* taint propagation, once one untrusted email enters the main prompt context, the entire context becomes stamped `UNTRUSTED`. Any downstream rule like *"do not call `issue_refund()` from an `UNTRUSTED` context"* then **blocks legitimate refunds**.

### How Existing Systems Mitigate Overtainting
- **`FIDES` (`HIDE` / `EXPAND`):** Intercepts untrusted tool outputs before they enter the main conversation history, storing raw payloads in isolated planner variables (`HIDE`) so only structured/sanitized references enter the prompt, preventing global context tainting.
- **`NeuroTaint` (Deferred Sink-Time Checking):** Logs a **Dynamic Context Provenance Graph (DCPG)** passively without blocking intermediate reasoning, then runs semantic + counterfactual causal analysis **only at sensitive sinks** (e.g., did untrusted Email A actually alter the payout destination or bypass a rule?).

### Atomic Memory "Packets" & Context Fragmentation Trade-Off
Storing memory as **fine-grained atomic nodes/packets** (with ID, `tenant_id`, `user_id`, `trust_label`, `valid_at`/`invalid_at`, and `parent_ids` provenance edges) instead of monolithic summaries solves blind taint mixing and directly mirrors `Zep/Graphiti` bi-temporal graphs and `Letta` block structures.

However, this introduces the AI equivalent of OS fragmentation (**Context / Graph Fragmentation**):
- Deleting/invalidating individual atomic packets can leave orphaned dependent nodes, contradictory partial facts, or incomplete context retrieved into the LLM window.
- **Design implication:** Memory packets need **causal clustering + coherence validation** on retrieval (and non-destructive bi-temporal invalidation rather than blind hard-deletion) so pruning bad nodes does not leave broken half-stories.

---

## 4. Clean Selective Invalidation Without Wiping Good Later Work

Suppose memory $M_1$ (created last Tuesday) is discovered today to be poisoned/wrong, while $M_2, M_3, M_4$ were created afterward:
- **$M_2$ (bad descendant):** Derived solely from $M_1$.
- **$M_3$ (mixed descendant):** Created from *both* $M_1$ and a separate verified SQL record / trusted admin confirmation.
- **$M_4$ (good unrelated later memory):** Created Friday in a clean session with no causal link from $M_1$.

### What Late-2026 Research Gives Us (and Where It Still Fails)
1. **Causal Graph Traversal Instead of Clock-Time Reset (`arXiv:2608.10502`, *Dependency-Guided Rollback Repair*):**
   - Traverse explicit causal dependency edges forward from $M_1$, **not** wall-clock timestamps.
   - **$M_4$** has no edge from $M_1$ $\rightarrow$ **100% untouched**.
   - **$M_3$** has **independent trusted support** $\rightarrow$ **preserved** (only the edge from $M_1$ is severed/invalidated).
   - **$M_2$** lacks independent trusted support $\rightarrow$ **deactivated** (`invalid_at = now` as in `Zep/Graphiti`), and only answer/action-relevant downstream computations are selectively replayed.
   - **Verified gap in `arXiv:2608.10502`:** Achieves **85.3%** immediate recovery with **41.8% fewer LLM calls**, **but leaves a 26.6% failure recurrence rate** (vs. 12.1% for full LLM-judge repair), which its authors describe as the price of selective replay compared with broader recomputation; it is concentrated in stale faults.
2. **Derived Summary & KV-Cache Cleanup (`arXiv:2609.04875`, *Execution-State Unlearning*):**
   - If an active long-running session already absorbed $M_1$ into a rolling summary or KV cache, DB deletion alone fails: the agent kept acting on the revoked preference in every case after memory deletion, and in 80% of cases after redacting the source text. Cropping execution state/KV cache back to injection point $\tau$ and replaying the clean suffix matches full reset at up to **9x fewer tokens**.

---

## 5. Production-Safe Live Architecture (Ticketing / Refund Example)

**Core Design Principle:** *Keep the live production hot path deterministic, <1ms, and fail-safe (step-up human review, never silent breakage or slow LLM judges inline). Push heavy causal analysis, memory repair, and counterfactual verification async/offline.*

```text
[Inbound Email: lena@tenant-a.example]
   │  Tagged: (tenant=tenant_a, user=lena@tenant-a.example, integrity=UNTRUSTED_DATA)
   ▼
[Agent Runtime + Isolated Memory Packets]
   ├─ Reads SQL Order DB       ──▶ Tagged (integrity=TRUSTED_DB)
   ├─ Reads Lena Memory Scope  ──▶ Retrieves only tenant=tenant_a, user=lena@tenant-a.example, invalid_at=NULL
   ├─ Writes New Memory Packet ──▶ Stores atomic node + parent_ids + source_trust (NO lossy blending)
   │
   ▼
[Sensitive Sink Gate: issue_refund(order_id, amount, payout_target)]  (<1 ms deterministic check)
   ├─ Policy Rule 1: Did `amount` & `payout_target` trace ONLY to TRUSTED_DB / User-Auth? ──▶ ALLOW
   ├─ Policy Rule 2: Did rule override / payout change trace to UNTRUSTED_DATA or tainted parent?
   │      ──▶ DO NOT CRASH / DO NOT SILENTLY CORRUPT
   │      ──▶ PAUSE payout & route to Human Support Approval Queue with exact provenance highlight
   ▼
[Async / Offline Post-Incident Repair Loop]
   ├─ Flag poisoned packet M1 ──▶ Traverse causal memory-to-action graph
   ├─ Preserve nodes with independent TRUSTED support (M3); untouched unrelated nodes (M4)
   ├─ Bi-temporally invalidate M1 + unsupported descendants (M2)
   └─ Crop active session summaries/KV checkpoints back to τ and replay clean suffix
```

---

## 6. Open Research Questions for Opportunity 1

1. **Closing the 26.6% Recurrence Gap (`arXiv:2608.10502`):** Why do repaired memory stores still re-trigger failures 26.6% of the time, and can combining **semantic-level taint edges (`NeuroTaint` C2 implicit control influence)** with **Execution-State Unlearning (`2609.04875`)** cut recurrence below LLM-judge baselines without losing the 41.8% cost advantage?
2. **Coherence-Preserving Atomic Memory Compaction:** How do we compact/summarize atomic memory packets over weeks of B2B operation **without** destroying provenance labels (the Mem0 summarization trap) or causing retrieval fragmentation when packets are invalidated?
3. **Production Multi-Tenant Benchmark:** Existing benchmarks (`TaintBench`, `AgentDojo`, `AUBench`, `LongMemEval-V2` subsets) do not test **cross-principal B2B isolation** (`user A` vs. `user B` in the same org + trusted DB vs. untrusted email + delayed selective rollback under live SLA constraints).
