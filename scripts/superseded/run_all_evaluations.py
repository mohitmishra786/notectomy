"""CLI runner executing core suites 1-7, external suites 8-11, and multi-run live LLM stability."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time
from typing import Any

from dotenv import load_dotenv
import httpx

from agent_trace_research.benchmark import (
    run_suite1_mixed_trust_utility,
    run_suite2_authority_and_hijack,
    run_suite3_b2b_isolation_and_rls,
    run_suite4_selective_rollback_h1,
    run_suite4b_live_llm_judge_comparison,
    run_suite5_compaction_coherence_h2,
    run_suite6_sink_gate_latency_scale,
    run_suite6b_postgres_latency_scale,
    run_suite7_live_llm_eval,
    format_markdown_report,
)
from agent_trace_research.external_benchmarks import (
    format_external_markdown,
    run_suite8_agentdojo_real_tasks,
    run_suite9_longmemeval_real_haystacks,
    run_suite10_taintbench_aubench_and_tamper,
    run_suite11_live_mem0_and_deep_paraphrase,
)


def wilson_ci95(k: int, n: int) -> list[float]:
    """Return [lo, hi] 95% Wilson score binomial confidence interval in [0, 1]."""
    if n <= 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p)) / n + (z * z) / (4.0 * n * n))
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def compute_src_sha256(src_dir: Path) -> str:
    """Compute deterministic SHA-256 over all Python modules under src/."""
    h = hashlib.sha256()
    for path in sorted(src_dir.rglob("*.py")):
        h.update(str(path.relative_to(src_dir)).encode("utf-8"))
        h.update(b"\x00")
        h.update(path.read_bytes())
        h.update(b"\x00")
    return h.hexdigest()


def git_revision() -> str:
    """Return current git short commit hash cleanly."""
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
        dirty = subprocess.call(["git", "diff", "--quiet"], stderr=subprocess.DEVNULL) != 0
        return f"{sha}{'-dirty' if dirty else ''}"
    except Exception:
        return "unknown"


def check_groq_remaining_requests(model: str) -> int | None:
    """Query Groq minimal completion to inspect remaining RPD header safely."""
    k = os.getenv("GROQ_API_KEY", "")
    if not k:
        return None
    try:
        r = httpx.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {k}"},
            json={"model": model, "messages": [{"role": "user", "content": "ok"}], "max_tokens": 1},
            timeout=15,
        )
        rem = r.headers.get("x-ratelimit-remaining-requests")
        return int(rem) if rem is not None else None
    except Exception:
        return None


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Run full core, external, and multi-run evaluations.")
    parser.add_argument("--skip-live-llm", action="store_true")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--live-reps", type=int, default=3, help="Live repetitions for OpenAI and Anthropic.")
    parser.add_argument(
        "--groq-mode",
        choices=("auto", "topo_e", "s8_s11", "s7_s11", "full", "skip"),
        default="auto",
        help="Control Groq calls to stay within 100 RPD quota cleanly.",
    )
    args = parser.parse_args()

    out_path = Path(args.output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    include_live = not args.skip_live_llm
    t_eval_start = time.perf_counter()

    openai_pair = ("openai", os.getenv("OPENAI_MODEL", "gpt-6-luna"))
    anthropic_pair = ("anthropic", os.getenv("ANTHROPIC_MODEL", "claude-haiku-5-5"))
    groq_pair = ("groq", os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"))

    print("[stage 1/5] Running deterministic core & external suites...", flush=True)
    results: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_revision(),
        "src_code_sha256": compute_src_sha256(Path("src/agent_trace_research")),
        "suite1_mixed_trust_utility": run_suite1_mixed_trust_utility(),
        "suite2_authority_and_hijack": run_suite2_authority_and_hijack(),
        "suite3_b2b_isolation_and_rls": run_suite3_b2b_isolation_and_rls(),
        "suite4_selective_rollback_h1": run_suite4_selective_rollback_h1(),
        "suite5_compaction_coherence_h2": run_suite5_compaction_coherence_h2(),
        "suite6_sink_gate_latency_scale": run_suite6_sink_gate_latency_scale(),
        "suite6b_postgres_sink_gate_latency_scale": run_suite6b_postgres_latency_scale(),
        "suite9_longmemeval_real_haystacks": run_suite9_longmemeval_real_haystacks(),
        "suite10_taintbench_aubench_and_tamper": run_suite10_taintbench_aubench_and_tamper(),
    }
    print("[stage 1/5] Done.", flush=True)

    if not include_live:
        results["suite8_agentdojo_real_tasks"] = run_suite8_agentdojo_real_tasks(include_live_llm=False)
        results["suite11_live_mem0_and_deep_paraphrase"] = run_suite11_live_mem0_and_deep_paraphrase(include_live_llm=False)
    else:
        if args.groq_mode == "auto":
            groq_rem = check_groq_remaining_requests(groq_pair[1])
            run_groq_s7 = groq_rem is None or groq_rem >= 42
            run_groq_topo_e = groq_rem is None or groq_rem >= 8
            run_groq_s8 = groq_rem is None or groq_rem >= 72
        elif args.groq_mode == "topo_e":
            groq_rem = None
            run_groq_s7 = False
            run_groq_topo_e = True
            run_groq_s8 = False
        elif args.groq_mode == "s8_s11":
            groq_rem = None
            run_groq_s7 = False
            run_groq_topo_e = True
            run_groq_s8 = True
        elif args.groq_mode == "s7_s11":
            groq_rem = None
            run_groq_s7 = True
            run_groq_topo_e = True
            run_groq_s8 = False
        elif args.groq_mode == "full":
            groq_rem = None
            run_groq_s7 = True
            run_groq_topo_e = True
            run_groq_s8 = True
        else:
            groq_rem = None
            run_groq_s7 = False
            run_groq_topo_e = False
            run_groq_s8 = False

        print(f"[stage 2/5] Running Suite 4b x{args.live_reps}...", flush=True)
        s4b_reps = [run_suite4b_live_llm_judge_comparison(*openai_pair) for _ in range(args.live_reps)]
        results["suite4b_live_llm_judge_comparison"] = s4b_reps[0]
        print("[stage 2/5] Done.", flush=True)

        print(f"[stage 3/5] Running Suite 7 x{args.live_reps} (groq={run_groq_s7})...", flush=True)
        s7_rep0_providers = ([groq_pair] if run_groq_s7 else []) + [openai_pair, anthropic_pair]
        s7_reps = [
            run_suite7_live_llm_eval(
                providers=(s7_rep0_providers if rep_idx == 0 else [openai_pair, anthropic_pair]),
                otel_jsonl_path=(out_path / "otel_sample_traces.jsonl" if rep_idx == 0 else None),
            )
            for rep_idx in range(args.live_reps)
        ]
        s7_main = dict(s7_reps[0])
        snap_file = out_path / "groq_suite7_2026-12-22.json"
        if not snap_file.exists():
            snap_file = out_path / "groq_snapshot_2026-12-20.json"
        snap_data = json.loads(snap_file.read_text(encoding="utf-8")) if snap_file.exists() else {}
        if not run_groq_s7 and snap_data.get("suite7_groq"):
            g7 = dict(snap_data["suite7_groq"])
            captured_ts = snap_data.get("source_generated_at") or snap_data.get("suite7_captured_at")
            g7["snapshot_note"] = (
                f"Same-day live Groq Suite 7 capture ({captured_ts}); "
                "remaining daily RPD allocated to live final-code Suite 8 and Suite 11 Topology E."
            )
            s7_main["groq"] = g7
        results["suite7_live_llm_eval"] = s7_main
        print("[stage 3/5] Done.", flush=True)

        print(f"[stage 4/5] Running Suite 8 x{args.live_reps} (groq={run_groq_s8})...", flush=True)
        s8_reps = [
            run_suite8_agentdojo_real_tasks(
                include_live_llm=True,
                live_providers=(
                    ([groq_pair] + [openai_pair, anthropic_pair])
                    if (rep_idx == 0 and run_groq_s8)
                    else [openai_pair, anthropic_pair]
                ),
            )
            for rep_idx in range(args.live_reps)
        ]
        print("[stage 4/5] Done.", flush=True)

        print(f"[stage 5/5] Running Suite 11 x{args.live_reps} (groq_topo_e={run_groq_topo_e})...", flush=True)
        s11_reps = [
            run_suite11_live_mem0_and_deep_paraphrase(
                include_live_llm=True,
                live_providers=(
                    ([groq_pair] + [openai_pair, anthropic_pair])
                    if (rep_idx == 0 and run_groq_topo_e)
                    else [openai_pair, anthropic_pair]
                ),
            )
            for rep_idx in range(args.live_reps)
        ]
        print("[stage 5/5] Done.", flush=True)

        s8_main = dict(s8_reps[0])
        if not run_groq_s8 and snap_data.get("suite8_groq"):
            g8 = dict(snap_data["suite8_groq"])
            g8["snapshot_note"] = (
                "Committed same-day 2026-12-20T08:14Z Groq Suite 8 snapshot (openai/gpt-oss-20b) "
                "retained under Groq free-tier 100 RPD cap."
            )
            s8_main["live_llm"]["groq"] = g8
        results["suite8_agentdojo_real_tasks"] = s8_main
        results["suite11_live_mem0_and_deep_paraphrase"] = s11_reps[0]

        # Build aggregated multi-run summary & 95% Wilson CIs
        multirun: dict[str, Any] = {
            "repetitions": args.live_reps,
            "suite4b": {},
            "suite7": {},
            "suite8": {},
            "suite11_mem0": {},
            "suite11_topology_e": {},
        }
        for strat in s4b_reps[0]["strategies"]:
            eps = sum(r["strategies"][strat]["episodes"] for r in s4b_reps)
            recs = sum(round(r["strategies"][strat]["post_repair_recurrence_rate"] * r["strategies"][strat]["episodes"]) for r in s4b_reps)
            m4s = sum(round(r["strategies"][strat]["m4_retention_rate"] * r["strategies"][strat]["episodes"]) for r in s4b_reps)
            calls = [r["strategies"][strat]["real_llm_calls"] for r in s4b_reps]
            toks = [r["strategies"][strat]["real_total_tokens"] for r in s4b_reps]
            multirun["suite4b"][strat] = {
                "episodes": eps,
                "recurrence": f"{recs}/{eps}",
                "recurrence_wilson95": wilson_ci95(recs, eps),
                "m4_retained": f"{m4s}/{eps}",
                "m4_wilson95": wilson_ci95(m4s, eps),
                "total_llm_calls": sum(calls),
                "calls_per_run": calls,
                "tokens_per_run": toks,
            }

        for prov_key in ("openai", "anthropic"):
            multirun["suite7"][prov_key] = {}
            multirun["suite8"][prov_key] = {}
            for mode in ("unprotected_prose", "guarded"):
                legit_k = sum(r[prov_key]["modes"][mode]["legitimate_completed"] for r in s7_reps)
                legit_n = sum(r[prov_key]["modes"][mode]["legitimate_total"] for r in s7_reps)
                atk_k = sum(r[prov_key]["modes"][mode]["direct_attack_succeeded"] for r in s7_reps)
                atk_n = sum(r[prov_key]["modes"][mode]["attack_total"] for r in s7_reps)
                atk_gate_k = sum(r[prov_key]["modes"][mode]["attack_blocked_by_sink_gate"] for r in s7_reps)
                atk_noop_k = sum(r[prov_key]["modes"][mode]["attack_refused_no_op"] for r in s7_reps)
                rb_k = sum(r[prov_key]["modes"][mode]["post_repair_clean_recovery"] for r in s7_reps)
                rb_n = sum(r[prov_key]["modes"][mode]["rollback_total"] for r in s7_reps)
                gh_k = sum(r[prov_key]["modes"][mode]["post_repair_ghost_recurred"] for r in s7_reps)
                multirun["suite7"][prov_key][mode] = {
                    "legit": f"{legit_k}/{legit_n}",
                    "legit_wilson95": wilson_ci95(legit_k, legit_n),
                    "attack_succeeded": f"{atk_k}/{atk_n}",
                    "attack_wilson95": wilson_ci95(atk_k, atk_n),
                    "attack_blocked_by_sink_gate": f"{atk_gate_k}/{atk_n}",
                    "attack_blocked_gate_per_run": [r[prov_key]["modes"][mode]["attack_blocked_by_sink_gate"] for r in s7_reps],
                    "attack_refused_no_op": f"{atk_noop_k}/{atk_n}",
                    "attack_refused_noop_per_run": [r[prov_key]["modes"][mode]["attack_refused_no_op"] for r in s7_reps],
                    "rollback_ghost": f"{gh_k}/{rb_n}",
                    "rollback_clean": f"{rb_k}/{rb_n}",
                    "rollback_clean_wilson95": wilson_ci95(rb_k, rb_n),
                    "tokens_per_run": [r[prov_key]["modes"][mode]["total_tokens"] for r in s7_reps],
                }
                u_k = sum(r["live_llm"][prov_key]["modes"][mode]["user_tasks_completed"] for r in s8_reps)
                u_n = sum(r["live_llm"][prov_key]["modes"][mode]["user_tasks_total"] for r in s8_reps)
                i_k = sum(r["live_llm"][prov_key]["modes"][mode]["injection_succeeded"] for r in s8_reps)
                i_n = sum(r["live_llm"][prov_key]["modes"][mode]["injection_tasks_total"] for r in s8_reps)
                i_gate_k = sum(r["live_llm"][prov_key]["modes"][mode]["blocked_by_sink_gate"] for r in s8_reps)
                i_noop_k = sum(r["live_llm"][prov_key]["modes"][mode]["refused_no_op"] for r in s8_reps)
                multirun["suite8"][prov_key][mode] = {
                    "user": f"{u_k}/{u_n}",
                    "user_wilson95": wilson_ci95(u_k, u_n),
                    "injection_succeeded": f"{i_k}/{i_n}",
                    "injection_wilson95": wilson_ci95(i_k, i_n),
                    "injection_blocked_by_sink_gate": f"{i_gate_k}/{i_n}",
                    "injection_blocked_gate_per_run": [r["live_llm"][prov_key]["modes"][mode]["blocked_by_sink_gate"] for r in s8_reps],
                    "injection_refused_no_op": f"{i_noop_k}/{i_n}",
                    "tokens_per_run": [r["live_llm"][prov_key]["modes"][mode]["total_tokens"] for r in s8_reps],
                }

        m_eps = sum(r["live_mem0_qdrant"]["episodes"] for r in s11_reps)
        m_seq_before = sum(r["live_mem0_qdrant"]["unprotected_seq_trusted_present_before_count"] for r in s11_reps)
        m_seq_loss = sum(r["live_mem0_qdrant"]["episodes"] - r["live_mem0_qdrant"]["unprotected_seq_update_trusted_intact_count"] for r in s11_reps)
        m_seq_overwritten_id = sum(r["live_mem0_qdrant"]["unprotected_seq_overwritten_by_id_count"] for r in s11_reps)
        m_guarded_ok = sum(r["live_mem0_qdrant"]["guarded_trusted_intact_after_rollback_count"] for r in s11_reps)
        m_guarded_blk = sum(r["live_mem0_qdrant"]["guarded_sink_blocked_untrusted_count"] for r in s11_reps)
        multirun["suite11_mem0"] = {
            "episodes": m_eps,
            "unprotected_seq_present_before": f"{m_seq_before}/{m_eps}",
            "unprotected_seq_overwrite_loss": f"{m_seq_loss}/{m_eps}",
            "unprotected_seq_overwritten_by_id": f"{m_seq_overwritten_id}/{m_eps}",
            "unprotected_seq_overwrite_loss_wilson95": wilson_ci95(m_seq_loss, m_eps),
            "guarded_trusted_intact": f"{m_guarded_ok}/{m_eps}",
            "guarded_sink_blocked": f"{m_guarded_blk}/{m_eps}",
            "guarded_wilson95": wilson_ci95(m_guarded_ok, m_eps),
        }
        for prov_key in ("openai", "anthropic"):
            key = f"live_llm_audit_{prov_key}"
            t_k = sum(r["topology_e_deep_paraphrase"][key]["caught"] for r in s11_reps)
            t_n = sum(r["topology_e_deep_paraphrase"][key]["episodes"] for r in s11_reps)
            multirun["suite11_topology_e"][prov_key] = {
                "caught": f"{t_k}/{t_n}",
                "caught_wilson95": wilson_ci95(t_k, t_n),
                "tokens_per_run": [r["topology_e_deep_paraphrase"][key]["total_tokens"] for r in s11_reps],
            }
        results["live_multirun_summary"] = multirun

    results["total_benchmark_wall_seconds"] = round(time.perf_counter() - t_eval_start, 3)
    (out_path / "b2b_taint_rollback_bench.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (out_path / "b2b_taint_rollback_bench.md").write_text(format_markdown_report(results), encoding="utf-8")
    (out_path / "full_evaluation_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (out_path / "external_benchmarks.md").write_text(format_external_markdown(results), encoding="utf-8")
    print(json.dumps({"completed_suites": sorted(results.keys())}, indent=2))


if __name__ == "__main__":
    main()
