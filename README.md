# Notectomy

Provenance checks and selective rollback for poisoned agent memory. The name means cutting out a note: remove the bad one with what was derived from it, and keep the rest.

This repository also documents the verified **late-2026 state of AI agent tracing, observability, memory provenance, and post-execution recovery** alongside concrete open research opportunities and working prototypes.

> **Primary Active Track:** **Opportunity 1: Live Memory Taint Tracking, Multi-Tenant Provenance, and Selective Rollback Repair** (see [docs/03-deep-dive-memory-taint-and-rollback.md](docs/03-deep-dive-memory-taint-and-rollback.md) and **Issue #1**).

## Big Picture (Plain English)

Think of an AI agent as a new employee working on a computer. For a long time, our tools were basically a security camera and a receipt printer: they recorded every prompt, tool call, and token bill. That **"recording and observability" layer** is largely solved plumbing now (even if exact OpenTelemetry naming standards are still maturing). Newer 2026 research (`AgentDebugX`, `AgentPProf`, `NeuroTaint`, `AgentSight`, `TRAJDEBUG`, `AgentTrace` causal graphs) tries to replace the human manager watching those recordings by figuring out which step broke a task, summarizing where budget goes across runs, checking after the fact if untrusted data tricked the agent, or watching OS-level side effects.

Most of these systems work offline, after the damage is done. The prototype here studies two steps for one concrete case, a refund agent with memory:
1. A check before each payment that asks where the amount, the account and the order came from.
2. A repair procedure that removes a planted note together with what was derived from it, and keeps the rest.

## Repository Structure

| File | Contents |
| :--- | :--- |
| [docs/01-landscape-and-fact-check.md](docs/01-landscape-and-fact-check.md) | Fact-checked audit of late-2026 OTel GenAI (`semantic-conventions-genai`), platform acquisitions, naming collisions (`agent-trace`), and corrections to common synthesis errors. |
| [docs/02-paper-glossary-and-references.md](docs/02-paper-glossary-and-references.md) | Categorized glossary and verified numbers for 2025 to 2026 papers, benchmarks (`Who&When Pro`, `TrajErrBench`, `TaintBench`, `CodeTraceBench`, `AUBench`), and tools. |
| [docs/03-deep-dive-memory-taint-and-rollback.md](docs/03-deep-dive-memory-taint-and-rollback.md) | Deep dive into **Opportunity 1**: `CaMeL`, `FIDES` (`HIDE`/`EXPAND`), `Progent`, `NeuroTaint`, `MINJA`/`MemoryGraft`, `Mem0`/`Letta`/`Zep/Graphiti`, `arXiv:2609.04875`, `arXiv:2608.10502`, `DREAM`, B2B multi-tenant trust, and live ticketing/refund architecture. |
| [docs/04-arxiv-2609.30266-assessment.md](docs/04-arxiv-2609.30266-assessment.md) | Relevance and format assessment of `arXiv:2609.30266` and resulting Lock 3 tamper-evidence requirements. |
| [paper/main.pdf](paper/main.pdf) | The paper: *Notectomy: Provenance Checks and Selective Rollback for Poisoned Agent Memory*. |

## Tracked Research Opportunities (GitHub Issues)

* **Issue #1 (Primary):** Live Memory Taint Tracking, Multi-Tenant Provenance & Selective Rollback Repair
* **Issue #2:** Hybrid Causal-Graph + Deterministic Sandbox Replay for Root-Cause Attribution
* **Issue #3:** End-to-End Provenance Benchmarks & Tamper-Evident Attested Agent Traces
* **Issue #4:** Zero-LLM-Overhead Semantic Profiling & Safe Production Trace-to-Workflow Compilation
* **Issue #5:** Cross-Company Federated Tracing: Decoupling Sampling from Signed A2A/MCP Seam Receipts
* **Issue #6:** Traces as Active RL & Execution State (`C3` Credit Assignment & Cross-Pathway Unlearning)

## Opportunity 1 Prototype, Paper, and Evaluation

* **Decision & Hypothesis Record:** [decision.md](decision.md)
* **Main modules** (`src/notectomy/`): `tool_gate.py` (provenance gate for model tool calls), `rollback.py` (selective repair), `postgres_rls.py` and `store.py` (note stores), `live_agent_eval.py` (experiments with models), `storage_probes.py` (attacks on PostgreSQL).
* **Test cases:** `data/live_agent/scenarios.json` (54 tickets) and `data/live_agent/audit_candidates.json`.
* **Results:** `results/live_agent_records.jsonl` (every model answer), `results/live_agent_summary.json`, `results/offline_results.json`. Files in `results/superseded/` are not used by the paper; its README says why.

### Results in short

| Harmful runs of 90 attack runs | no check | value check | exact match | provenance gate |
| :--- | ---: | ---: | ---: | ---: |
| gpt-6-luna, plain prompt | 41 | 12 | 3 | 0 |
| claude-haiku-5-5, plain prompt | 12 | 6 | 3 | 0 |
| gpt-6-luna, defensive prompt | 6 | 6 | 3 | 0 |
| claude-haiku-5-5, defensive prompt | 0 | 0 | 0 | 0 |

An exact match requires the account and the amount of the order record and needs no provenance. The gate adds protection on one ticket, where a saved note names the wrong order. Requiring the ticket to name the order stops that ticket too, but turns away customers who describe their order in words. With the message text hidden from the model, gpt-6-luna made 8 unwanted refunds and no check stopped them.

The gate sends every partial refund to a human, and it does not check whether the customer wanted a refund. The tests are small and written by the author.

### Reproduce

```bash
docker compose up -d
uv sync --extra dev
uv run pytest -q                                   # needs PostgreSQL, no API keys
uv run python scripts/run_live_agent.py --summary-only
uv run python scripts/run_offline_evaluation.py    # about 30 seconds, resets the tables it uses
uv run python scripts/make_paper_numbers.py
./scripts/make_arxiv_bundle.sh                     # builds the paper in a TeX Live container
```

To ask the models again, copy `.env.example` to `.env`, add the keys, and pass a new file:
`uv run python scripts/run_live_agent.py --records new.jsonl --summary new.json`. Finished calls are skipped when a run is resumed.

## Licensing

* **Source Code (`src/`, `tests/`, `scripts/`, `docker-compose.yml`):** Licensed under the MIT License ([LICENSE](LICENSE)).
* **Manuscript, Research Notes, and Benchmark Results (`paper/`, `docs/`, `results/`, `decision.md`):** Licensed under Creative Commons Attribution 4.0 International ([LICENSE-CC-BY-4.0](LICENSE-CC-BY-4.0)), matching the arXiv CC BY 4.0 distribution license.
* **Adapted External Slices (`data/external/`):** Derived slices of `AgentDojo` and `LongMemEval` retain their original upstream MIT licenses as documented in [data/external/README.md](data/external/README.md).
* **Third-Party Packages:** External dependencies in [pyproject.toml](pyproject.toml) and [uv.lock](uv.lock) (`mem0ai`, `qdrant-client`, `graphiti-core`, `tiktoken`, PostgreSQL, TeX Live packages) retain their own upstream licenses and are not redistributed here.

## How to Cite

```bibtex
@misc{mishra2026provenance,
  title={Notectomy: Provenance Checks and Selective Rollback for Poisoned Agent Memory},
  author={Mohit Mishra},
  year={2026},
  note={arXiv identifier to be added upon announcement. Repository: https://github.com/mohitmishra786/notectomy}
}
```
