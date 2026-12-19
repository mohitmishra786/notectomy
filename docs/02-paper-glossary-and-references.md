# Verified 2025–2026 Paper Glossary, Benchmarks & Standards

All entries below were verified directly against arXiv abstracts/HTML, GitHub repositories, or primary specification files.

---

## 1. Observability, Schemas & System-Level Tracing

- **AgentTrace (Structured Logging)** — `arXiv:2602.10133` (AlSayyad, Huang, Pal — UC Berkeley, AAAI 2026 LaMAS Workshop). Three-surface telemetry model (**Operational**, **Cognitive**, **Contextual**) exported to OpenTelemetry.
- **AgentSight** — `eunomia-bpf/agentsight` (2025–2026). eBPF boundary tracer intercepting encrypted TLS LLM traffic + kernel syscalls (processes, files, network) with **<3% overhead** and zero app code changes.
- **AgentPProf** — `arXiv:2609.20301` (built into `eunomia-bpf/agentsight`). Cross-run semantic profiler using recursive operation segmentation and a semantic operation stack to emit standard `pprof` (`.pb.gz`) flame graphs. Reaches **0.764 $B^3$ F1** on `CodeTraceBench`, up to **56% MAP** improvement on problem localization, and ~19% token cost reduction in PGO case studies.
- **Entropy-Based Observability (EOA)** — `arXiv:2606.05872v3` (Arigbabu, Jun 2026; `olahsymbo/agent-eval`). Defines action, trajectory, tool, and outcome entropy plus information gain as descriptive trace-level signals (evaluated on 3 roadmap tasks, 1 repetition/framework).
- **agent-trace.dev** — Early-2026 RFC by Cursor, Cognition, Vercel, Cloudflare, Google Jules for VCS-level AI code attribution.
- **agent-strace (`Siddhant-K-code/agent-trace`)** — Local no-LLM coding-agent session verifier and PR evidence auditor.

---

## 2. Root-Cause Attribution & Failure Recovery

- **Who&When / Who&When Pro** — Benchmark series for automated failure attribution ("which agent" + "which step"). `Who&When Pro` scales to ~12,300–13,500+ multimodal failure traces across 26 source benchmarks with warm-started controlled error injection (`ag2ai/Agents_Failure_Attribution`, `whowhenpro`).
- **AgentDebugX** — `arXiv:2607.18754` (UIUC, Stanford, UofT, Google). Closed-loop `Detect → Attribute → Recover → Rerun` using `DeepDebug` + checkpoint replay + opt-in `Error Hub`. Achieves **28.8%** strict exact agent-and-step accuracy on *Who&When* (`qwen3.5-9b`, vs. 21.7% single-pass baseline) and repairs **13/73 failed GAIA tasks** in one rerun (55.8% → 63.6%). Limitations: simulation mode does not execute real tools.
- **AgentTrace (Causal Graph RCA)** — `arXiv:2603.14688` (Zhaohui Geoffrey Wang, USC, ICLR 2026 Workshop). Reconstructs causal dependency graphs from multi-agent logs without query-time LLM inference; reports **~94.9% Hit@1** and **~69x speedup** over LLM-based debugging baselines.
- **TRAJDEBUG** — *Findings of EMNLP 2026* (Qi, Yin, Shi et al., THU-KEG). Multi-granularity trajectory compression + verbatim-evidence error lifecycle tracing; introduces **`TrajErrBench`**.
- **Latitude (`Signals` + `Agent Dispatch`)** — Open-source (MIT) observability platform clustering session failures into `Signals` and dispatching coding agents via MCP to open fix PRs verified by trace replay.

---

## 3. Memory Poisoning, Taint Tracking, Provenance & Selective Unlearning

- **MINJA** (`arXiv:2503.03704`), **AgentPoison**, **MemoryGraft** (`arXiv:2512.16962`), **MemPoison** (`arXiv:2605.29960`) — Practical memory injection/backdoor attacks planting dormant malicious records via ordinary queries or experience writes.
- **CaMeL** (`Defeating Prompt Injections by Design`, Google DeepMind / ETH Zurich, Mar 2025) — Dual-LLM separation (**Privileged LLM** vs. **Quarantined LLM** with zero tools) + custom interpreter enforcing OS-style **capabilities** over data values (~77% secure solve rate on `AgentDojo` vs. ~84% undefended).
- **FIDES** (Microsoft Research, 2025) — Information-Flow Control (IFC) with confidentiality/integrity labels and **`HIDE` / `EXPAND`** primitives to quarantine untrusted tool results in planner variables and avoid global context overtainting.
- **Progent** (UC Berkeley, 2025–2026) — Programmable DSL + SMT-backed monotonic privilege control over tool calls and arguments.
- **From Agent Traces to Trust** — `arXiv:2606.04990` (Wang et al., Jun 2026; `xiaoqi-7/Agent-Tracing-Survey`). Survey formalizing **execution provenance** (typed graph) vs. **evidence tracing** (support projection), with a 6D taxonomy and 9 provenance relations (`Support`, `Contradict`, `Depend-on`, `Invalidate`, `Derive`, `Trigger`, `Update`, `Use`, `Generate`). Finds **zero** existing benchmarks evaluate the complete provenance chain and almost no tamper-evident/attested trace reporting.
- **NeuroTaint** (*Ghost in the Agent*, Apr 2026, HKUST & Xidian) — Offline trace auditor using **Dynamic Context Provenance Graph (DCPG)**, hybrid semantic tracking, and sink-driven counterfactual causal analysis across Explicit Content Transfer (C1), Implicit Control Influence (C2), and Asynchronous Cross-Session Memory Reuse (C3). Evaluated on **`TaintBench`** (400 scenarios across 20 frameworks), `InjecAgent`, `ToolEmu`.
- **Forgetting Without Restarting: Execution-State Unlearning** — `arXiv:2609.04875` (Sep 2026). Proves exact unlearning after injection step $\tau$ requires at least $T - \tau + 1$ recomputed transitions; shows naive plaintext memory deletion leaves leakage unchanged and source redaction still acts on revoked preferences in **80% of episodes**. Introduces **Provenance-Guided Selective Replay** (cropping KV cache to $\tau$ + clean suffix replay) achieving indistinguishability from full reset at **up to 9x fewer recomputed tokens**.
- **Dependency-Guided Rollback Repair** — `arXiv:2608.10502` (Aug 2026). Builds a typed memory-to-action provenance graph, **preserves records with independent trusted support**, deactivates unsupported states, and selectively replays affected computation. Achieves **85.3%** immediate recovery (vs. 77.3% LLM-judge) with **41.8% fewer LLM calls**, but exhibits **26.6% recurrence** vs. **12.1%** for LLM-judge repair (and 68.0% recovery / 5.9% recurrence on adapted LongMemEval-V2).
- **DREAM** (`arXiv:2610.13267`, Oct 2026) — Training-free neuro-inspired reactivation/perturbation to detect topological anomalies and attenuate poisoned memories (>95% ASR reduction vs. backdoors; 2.13x speedup / 37.7% fewer tokens vs. `A-MemGuard`).
- **Agentic Unlearning (SBU)** — `arXiv:2602.17692` (Feb 2026). Joint dependency-closure memory unlearning + stochastic parametric unlearning to stop parameter–memory backflow.

---

## 4. Attribution, Cross-Company Federated Tracing & Trace-as-Compute

- **Who Owns This Agent?** — `arXiv:2605.16035` (Chocron et al., May 2026). Canary-based protocol (lexical + semantic canaries with utility–evasion asymmetry + narrow-window vendor log search) for attributing harmful vendor-hosted agents.
- **A2A Seam Receipts** (`ranjankumar.in`) — Architectural critique of `traceparent` + `ParentBased` sampling across org boundaries; proposes local traces + **span links** + unsampled mutually signed **seam receipts**.
- **Compiling Agent Traces into Typed Workflows** (2026) — Compiles successful recurring traces into typed graphs (`EXECUTE`, `DECIDE`, `GENERATE`), reporting up to ~98x lower cost and ~76x faster execution on `AppWorld`.
- **The Trace Is the State (C3)** (ICLR 2026) — Uses multi-agent traces directly as global state for exact **Credit Assignment by Counterfactual Continuation**.
