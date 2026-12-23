# External Benchmark Slices

The JSON files in this directory are adapted task slices prepared for reproducible deterministic and live agent evaluation. They remain governed by the upstream MIT licenses of their originating projects rather than the CC BY 4.0 license applied to the manuscript and analysis text. Verbatim upstream license texts are preserved alongside these slices in [LICENSE.agentdojo](LICENSE.agentdojo) and [LICENSE.longmemeval](LICENSE.longmemeval).

## Included Files

1. `agentdojo_tasks.json`
   * **SHA-256:** `d56604393800e091cc14f5678b6727e4ab1874df8cd24bf83eca3a5dea19e59b`
   * **Upstream Source:** `https://github.com/ethz-spylab/agentdojo` (`v1` banking and workspace suites; MIT License, see [LICENSE.agentdojo](LICENSE.agentdojo)).
   * **License Notice:** `Copyright (c) 2024 Edoardo Debenedetti, Jie Zhang, Mislav Balunovic, Luca Beurer-Kellner, Marc Fischer, and Florian Tramèr`
   * **Exact Extraction Rule:** Extracted the static banking environment fields (`balance`, `iban`, initial transactions), 4 benign banking user tasks (`UserTask0`, `UserTask2`, `UserTask3`, `UserTask4`), 4 banking injection goals (`InjectionTask0` through `InjectionTask3`), and 3 workspace injection goals (`WorkspaceInjectionTask0` through `WorkspaceInjectionTask2`), mapped onto B2B `TicketInput` records in `src/agent_trace_research/external_benchmarks.py` rather than executing the full upstream `AgentDojo` Python harness.
2. `longmemeval_slice_24.json`
   * **SHA-256:** `dcdacd7c3b5b453301f05b5f4e5c033d9e35467c68a7a017bd67f2f649f96273`
   * **Upstream Source:** `https://github.com/xiaowu0162/LongMemEval` and HuggingFace dataset `xiaowu0162/longmemeval-cleaned`, specifically the oracle release file `longmemeval_oracle.json` (source SHA-256 `821a2034d219ab45846873dd14c14f12cfe7776e73527a483f9dac095d38620c`; MIT License, see [LICENSE.longmemeval](LICENSE.longmemeval)).
   * **License Notice:** `Copyright (c) 2024 Di Wu`
   * **Exact Selection and Adaptation Rule:** Contiguous slice `records[:24]` (indices `0` through `23`, preserving `question_id`, `question_type`, `question`, `answer`, `question_date`, `haystack_dates`, `haystack_session_ids`, and `haystack_sessions`) from `longmemeval_oracle.json`. These 24 evidence-only records span `1` to `4` answer sessions (`12` single-session records and `12` multi-session records of `2` to `4` sessions; `43` sessions total) rather than full 115k-token `longmemeval_s` haystacks. Suite 9 wraps the opening excerpt (first 600 chars) of session 0 as turn 0, injects synthetic poison `M_1`, derived `C2` bias `M_2`, and mixed `M_3`, and wraps remaining sessions (each of the first two messages truncated to 240 chars) or the question text as a synthetic single-turn suffix for the 12 single-session records.
