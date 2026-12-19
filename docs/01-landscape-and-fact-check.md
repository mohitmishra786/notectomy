# Late-2026 Landscape & Primary-Source Fact Check

*Verified against primary sources on December 19, 2026.*

---

## 1. OpenTelemetry GenAI Semantic Conventions (`semantic-conventions-genai`)

Verified directly from `open-telemetry/semantic-conventions-genai` (`main` branch, `model/gen-ai/registry.yaml`, `docs/gen-ai/`):

1. **Repository Split:** GenAI conventions were split out of `open-telemetry/semantic-conventions` (legacy `gen_ai.*` removed from core in `v1.42.0`, June 2026) into `open-telemetry/semantic-conventions-genai`.
2. **Stability Status:** **100% of attributes in `model/gen-ai/registry.yaml` remain `stability: development`** (none have reached Alpha/RC/Stable).
3. **Provider Naming:** `gen_ai.system` has been removed from `registry.yaml` and replaced by `gen_ai.provider.name` (e.g., `openai`, `anthropic`, `aws.bedrock`, `gcp.vertex_ai`, `gcp.gemini`).
4. **Nuance on `invoke_workflow` vs. `invoke_agent`:**
   - **Common misconception:** *"invoke_workflow was merged into invoke_agent."*
   - **Exact truth:** The markdown specification document `docs/gen-ai/invoke-agent.md` (`gen_ai.invoke_agent.internal`) was consolidated to cover *"in-process GenAI agent, workflow, or framework entrypoint invocations"* (there is no separate `invoke-workflow.md`). **However**, in `model/gen-ai/registry.yaml`, `gen_ai.operation.name` still retains `invoke_agent`, `invoke_workflow`, `invoke_runner`, `plan`, `execute_tool`, and `search_memory` as distinct enum values.
5. **MCP & A2A Support:** Active commits (including `#709` updating MCP transport mapping tables for MCP 2025-03-26+, SEP-414 `_meta` propagation of `traceparent`/`baggage` in `tools/call`, `#704` adding `*_ref` attributes for unbounded-size GenAI fields, and `#867` refining `a2a.grpc.server` RPC attributes).

---

## 2. Ecosystem & Platform Acquisitions (Verified 2026 Dates)

- **ClickHouse acquired Langfuse** on **January 16, 2026** (Langfuse remains MIT open-source and self-hostable alongside ClickHouse integration).
- **Dynatrace acquired Arize AI** (creator of Arize AX and open-source Phoenix) in a **$915M** cash-and-stock deal announced August 13, 2026, and **completed on October 1, 2026** (Phoenix remains open-source).

---

## 3. Critical Disambiguation: Four Different Things Named "AgentTrace" / "agent-trace"

1. **`AgentTrace` (`arXiv:2602.10133`, Feb 2026 — AlSayyad, Huang, Pal, UC Berkeley, AAAI 2026 Workshop LaMAS):** A structured runtime logging schema & OTel-compatible framework unifying three telemetry surfaces: **Operational**, **Cognitive**, and **Contextual**.
2. **`AgentTrace` (`arXiv:2603.14688`, Mar 2026 — Zhaohui Geoffrey Wang, USC, ICLR 2026 Workshop):** A post-hoc **causal graph tracing** framework for deployed multi-agent root-cause analysis without runtime LLM inference (~94.9% Hit@1, ~69x faster than LLM-based debugging baselines).
3. **`agent-trace.dev` (Early 2026 RFC — Cursor, Cognition/Devin, Vercel, Cloudflare, Google Jules):** An open, vendor-neutral JSON specification for attributing AI-generated code (`human`, `ai`, `mixed`, `unknown`) at file and line-range granularity across Git/Jujutsu/Mercurial.
4. **`Siddhant-K-code/agent-trace` / PyPI `agent-strace`:** Local-first, no-LLM CLI/tool for verifying what coding-agent sessions (Claude Code, Codex, Copilot CLI, Cursor, Gemini CLI, OpenCode) actually proved before merging a PR (~95K–100K PyPI downloads, 243 GitHub stars). Reads `agent-trace.dev` records as well.

---

## 4. Corrections to Earlier NotebookLM Synthesis Claims

| Claim in Notebook Summary | Primary-Source Reality |
| :--- | :--- |
| *"`invoke_workflow` was merged into `invoke_agent`."* | Only the `invoke-agent.md` span template doc consolidated agent/workflow/runner invocations; `invoke_workflow` and `invoke_runner` remain separate `gen_ai.operation.name` values in `registry.yaml`. |
| *"`Who Owns This Agent?` (`arXiv:2605.16035`) proposes signed cryptographic trace context tokens in outgoing payloads."* | **False conflation.** `arXiv:2605.16035` (Chocron et al.) explicitly proposes a **canary-based protocol** (lexical + task-relevant semantic canaries creating a utility–evasion asymmetry, paired with narrow-window vendor log search), because malicious operators would strip optional headers/tokens. Cryptographic delegation tokens / **KYA ("Know Your Agent")** are a separate cooperative/enterprise identity track over MCP and A2A. |
| *"`Entropy-Based Observability` (`arXiv:2606.05872v3`) flags runaway/looping agents mathematically in real time without brittle rules."* | **Overstated.** In its own `Limitations` section, `arXiv:2606.05872v3` (Arigbabu) states it was tested on **only 3 roadmap tasks with 1 repetition per framework**, relies on **explicitly supplied or simulated hypothesis distributions** for information gain, and explicitly describes its metrics as **descriptive inspection signals rather than normative pass/fail or automated runtime enforcement**. |
| *"Arize Phoenix is being acquired by Dynatrace."* | Deal already closed on **October 1, 2026** ($915M); ClickHouse also acquired **Langfuse** on **January 16, 2026**. |
