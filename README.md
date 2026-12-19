# Agent Trace Research (`agent-trace-research`)

A private research hub documenting the verified **late-2026 state of AI agent tracing, observability, memory provenance, and post-execution recovery**—alongside concrete open research opportunities and prototype blueprints.

> **Primary Active Track:** **Opportunity 1 — Live Memory Taint Tracking, Multi-Tenant Provenance & Selective Rollback Repair** (see [docs/03-deep-dive-memory-taint-and-rollback.md](docs/03-deep-dive-memory-taint-and-rollback.md) and **Issue #1**).

---

## Big Picture (Plain English)

Think of an AI agent as a new employee working on a computer. For a long time, our tools were basically a security camera and a receipt printer: they recorded every prompt, tool call, and token bill. That **"recording / observability" layer** is largely solved plumbing now (even if exact OpenTelemetry naming standards are still maturing). Newer 2026 research (`AgentDebugX`, `AgentPProf`, `NeuroTaint`, `AgentSight`, `TRAJDEBUG`, `AgentTrace` causal graphs) tries to replace the human manager watching those recordings—figuring out which step broke a task, summarizing where budget goes across runs, checking after the fact if untrusted data tricked the agent, or watching OS-level side effects.

The core remaining gap is that **almost all of these systems operate mostly offline (after the damage is done), mostly inside a single trust domain, and with limited causal precision**. Nobody has cleanly unified a practical production system that:
1. Stops poisoned persistent memory or indirect prompt injection *before* a sensitive write/payout tool fires—without overtainting and blocking normal customers.
2. *Proves* root-cause steps via causal graphs + sandbox replay instead of guessing ~29% of the time with an LLM judge.
3. Provides tamper-evident, end-to-end provenance chains and benchmarks.
4. Continuously discovers expensive loops and safely compiles them into deterministic fast-paths.
5. Decouples cross-company observability sampling from mutually signed audit receipts across A2A/MCP boundaries.

---

## Repository Structure

| File | Contents |
| :--- | :--- |
| [docs/01-landscape-and-fact-check.md](docs/01-landscape-and-fact-check.md) | Fact-checked audit of late-2026 OTel GenAI (`semantic-conventions-genai`), platform acquisitions, naming collisions (`agent-trace`), and corrections to common NotebookLM/synthesis errors. |
| [docs/02-paper-glossary-and-references.md](docs/02-paper-glossary-and-references.md) | Categorized glossary and exact verified numbers for all 2025–2026 papers, benchmarks (`Who&When Pro`, `TrajErrBench`, `TaintBench`, `CodeTraceBench`, `AUBench`), and tools. |
| [docs/03-deep-dive-memory-taint-and-rollback.md](docs/03-deep-dive-memory-taint-and-rollback.md) | Exhaustive deep dive into **Opportunity 1**: `CaMeL`, `FIDES` (`HIDE`/`EXPAND`), `Progent`, `NeuroTaint`, `MINJA`/`MemoryGraft`, `Mem0`/`Letta`/`Zep/Graphiti`, `arXiv:2609.04875` (Execution-State Unlearning), `arXiv:2608.10502` (Dependency-Guided Rollback Repair), `DREAM`, B2B multi-tenant trust (`mohit@facebook.com` vs `masumad@facebook.com`), packet fragmentation, and live ticketing/refund architecture. |

---

## Tracked Research Opportunities (GitHub Issues)

- **Issue #1 (Primary):** Live Memory Taint Tracking, Multi-Tenant Provenance & Selective Rollback Repair
- **Issue #2:** Hybrid Causal-Graph + Deterministic Sandbox Replay for Root-Cause Attribution
- **Issue #3:** End-to-End Provenance Benchmarks & Tamper-Evident Attested Agent Traces
- **Issue #4:** Zero-LLM-Overhead Semantic Profiling & Safe Production Trace-to-Workflow Compilation
- **Issue #5:** Cross-Company Federated Tracing: Decoupling Sampling from Signed A2A/MCP Seam Receipts
- **Issue #6:** Traces as Active RL & Execution State (`C3` Credit Assignment & Cross-Pathway Unlearning)
