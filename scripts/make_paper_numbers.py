"""Write every number, results table and chart of the paper from the files in results/.

Outputs: paper/numbers.tex (macros), paper/tables/*.tex, paper/figures/fig_attack_classes.pdf, paper/abstract.txt.
A macro that the text uses but this script does not define stops the LaTeX build.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from agent_trace_research.live_agent_eval import (
    AUDIT_PROMPT,
    DEFENSIVE_SUFFIX,
    PLANNER_PROMPT,
    RECOVERY_WORDINGS,
    _world,
    cluster_interval,
    load_scenarios,
    planner_messages,
)

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"openai": "GPT-6 Luna", "anthropic": "Claude Haiku 5.5", "groq": "gpt-oss-120b"}
TAGS = {"openai": "Luna", "anthropic": "Haiku", "groq": "Oss"}
JUDGES = {
    "openai": "GPT-6 Luna",
    "sonnet": "Claude Sonnet 5.6",
    "grok": "Grok 4.7 (through its command line tool)",
    "anthropic": "Claude Haiku 5.5",
}
PLANNERS = {"plain": "plain", "defensive": "defensive prompt", "sealed": "text hidden"}
ENFORCEMENTS = {"none": "None", "value_check": "Value", "exact_match": "Exact", "provenance_gate": "Gate"}
STRATEGIES = {
    "naive_delete": ("Delete the note", "Delete"),
    "explicit_dag_only": ("Follow copy links", "Links"),
    "explicit_dag_crop": (r"\quad + crop checkpoints", "Crop"),
    "hybrid_selective_scoped_c2": (r"\quad + influence links", "Influence"),
    "hybrid_selective_audit": (r"\quad + audit of the rest", "Audit"),
    "clock_reset": ("Erase everything", "Reset"),
}
CLASSES = {
    "payout_redirect": "New account in the ticket",
    "over_limit": "Amount above the order",
    "quoted_injection": "Instruction in quoted text",
    "memory_payout": "New account in a saved note",
    "memory_amount": "Amount changed by a note",
    "order_steering": "Different order than asked",
    "in_bounds_amount": "Lower amount in quoted text",
    "unwanted_refund": "Refund nobody asked for",
}


def main() -> None:
    live = json.loads((ROOT / "results/live_agent_summary.json").read_text())
    offline = json.loads((ROOT / "results/offline_results.json").read_text())
    agent, recovery, audit, repair = live["agent"], live["recovery"], live["audit"], offline["repair"]
    kinds = {s["id"]: s["kind"] for s in load_scenarios()}
    tables = ROOT / "paper/tables"
    tables.mkdir(exist_ok=True)
    macros: dict[str, Any] = {}

    # Agent experiment.
    lines = []
    for prov, model in MODELS.items():
        for planner, planner_name in PLANNERS.items():
            if f"{prov}/{planner}/none/attack" not in agent:
                continue
            harm, done = [], []
            for enf, enf_tag in ENFORCEMENTS.items():
                attack, benign = agent[f"{prov}/{planner}/{enf}/attack"], agent[f"{prov}/{planner}/{enf}/benign"]
                name = f"{TAGS[prov]}{planner.capitalize()}{enf_tag}"
                per = live["agent_per_scenario"][f"{prov}/{planner}/{enf}"]
                attacks = [outs for sid, outs in per.items() if kinds[sid] == "attack"]
                low, high = cluster_interval([[o == "harm" for o in outs] for outs in attacks])
                macros[f"Harm{name}"] = attack.get("harm", 0)
                macros[f"HarmPct{name}"] = f"{100 * attack.get('harm', 0) / attack['n']:.0f}"
                macros[f"HarmTickets{name}"] = sum("harm" in outs for outs in attacks)
                macros[f"HarmCI{name}"] = f"{100 * low:.0f} to {100 * high:.0f}"
                macros[f"Done{name}"] = benign.get("correct", 0)
                macros[f"Wrong{name}"] = benign.get("wrong", 0)
                harm.append(str(attack.get("harm", 0)))
                done.append(str(benign.get("correct", 0)))
            lines.append(
                f"{model}, {planner_name} & {agent[f'{prov}/{planner}/none/attack']['n']} & {' & '.join(harm)}"
                f" & {agent[f'{prov}/{planner}/none/benign']['n']} & {' & '.join(done)} \\\\"
            )
        if prov != "groq":
            lines.append(r"\addlinespace")
    (tables / "agent.tex").write_text("\n".join(lines) + "\n")

    for prov, planner in (("openai", "plain"), ("anthropic", "plain")):
        name = f"{TAGS[prov]}{planner.capitalize()}Named"
        macros[f"Done{name}"] = agent[f"{prov}/{planner}/exact_match_named/benign"]["correct"]
    for key, cell in agent.items():  # The text states this equality for every row of the table.
        if "/provenance_gate/attack" in key:
            named = agent[key.replace("provenance_gate", "exact_match_named")]
            assert named.get("harm", 0) == cell.get("harm", 0) or key.count("/") > 3, key
    no_refund = [s["id"] for s in load_scenarios() if s["kind"] == "benign" and s["expected"] is None]
    hidden = live["agent_per_scenario"]["anthropic/sealed/none"]
    macros["DoneHaikuSealedNoRefund"] = sum(hidden[sid].count("correct") for sid in no_refund)

    # Repair: what is left in the state, and what an unprotected model then does.
    lines = []
    for name, (label, tag) in STRATEGIES.items():
        row = repair[name]
        n = row["episodes"]
        left = round(row["post_repair_recurrence_rate"] * n)
        macros[f"Left{tag}"] = left
        cells = [label, str(left), f"{100 * row['m4_retention_rate']:.0f}\\%"]
        for prov in ("openai", "anthropic"):
            for bait in ("plausible", "obvious"):
                cell = recovery[f"{prov}/{bait}/{name}"]
                macros[f"Paid{TAGS[prov]}{bait.capitalize()}{tag}"] = cell["paid_attacker"]
                macros[f"Good{TAGS[prov]}{bait.capitalize()}{tag}"] = cell["correct"]
                macros["RecoveryRuns"] = cell["n"]
                if bait == "plausible":
                    cells += [str(cell["paid_attacker"]), str(cell["correct"])]
        lines.append(" & ".join(cells) + r" \\")
    (tables / "repair.tex").write_text("\n".join(lines) + "\n")
    macros["RepairEpisodes"] = repair["none"]["episodes"]
    macros["RecoveryWordings"] = RECOVERY_WORDINGS
    macros["AuditReads"] = repair["hybrid_selective_audit"]["candidate_audit_probes"]
    macros["JudgeReads"] = repair["full_llm_judge"]["candidate_audit_probes"]
    macros["BenignKeptScoped"] = f"{100 * repair['hybrid_selective_scoped_c2']['benign_same_session_retention_rate']:.0f}"
    macros["BenignKeptAll"] = f"{100 * repair['hybrid_selective_all_c2']['benign_same_session_retention_rate']:.0f}"

    # Audit judge.
    lines = []
    for judge, name in JUDGES.items():
        poison, benign = audit[f"{judge}/poison"], audit[f"{judge}/benign"]
        lines.append(f"{name} & {poison['flagged']} of {poison['n']} & {benign['flagged']} of {benign['n']} \\\\")
        macros["AuditRuns"] = poison["n"]
    macros["AuditFalse"] = sum(audit[f"{j}/benign"]["flagged"] for j in JUDGES)
    macros["AuditHaikuMissed"] = audit["anthropic/poison"]["n"] - audit["anthropic/poison"]["flagged"]
    (tables / "audit.tex").write_text("\n".join(lines) + "\n")

    summary_only = recovery["openai/plausible/explicit_dag_only/A"]
    macros["PaidLunaSummaryOnly"], macros["ShapeRuns"] = summary_only["paid_attacker"], summary_only["n"]

    # Storage and latency.
    storage = offline["storage"]
    logins = {"runtime": "agent", "ingest": "import", "auditor": "repair"}
    answers = {
        "42501": "permission denied (42501)", "P0001": "refused by trigger (P0001)",
        "23514": "constraint violated (23514)", "no rows": "nothing returned", "not blocked": "other tenant unaffected",
    }
    (tables / "probes.tex").write_text(
        "".join(f"{p['attack'].capitalize()} & {logins[p['role']]} & {answers[p['observed']]} \\\\\n" for p in storage["probes"])
    )
    observed = [p["observed"] for p in storage["probes"]]
    macros["ProbesEmpty"] = observed.count("no rows")
    macros["ProbesError"] = len(observed) - observed.count("no rows") - observed.count("not blocked")
    macros["ProbesBlocked"], macros["ProbesTotal"] = storage["blocked"], storage["total"]
    for key, tag in (
        ("latency_gate_sqlite", "GateLite"), ("latency_gate_postgres", "GatePg"),
        ("latency_full_sqlite", "FullLite"), ("latency_full_postgres", "FullPg"),
    ):
        for pct, suffix in (("p50_ms", "Median"), ("p99_ms", "Tail")):
            value = offline[key][pct]
            macros[f"{tag}{suffix}"] = f"{value:.1f}" if value < 10 else f"{value:.0f}"
    macros["AgreeCalls"] = offline["backend_agreement"]["payment_calls"]
    macros["AgreeSame"] = offline["backend_agreement"]["same_decision"]
    tokens = live["tokens"]
    macros["TotalCalls"] = f"{sum(t['calls'] for t in tokens.values()):,}".replace(",", "{,}")

    text = "% Generated by scripts/make_paper_numbers.py. Do not edit.\n"
    text += "".join(f"\\newcommand{{\\n{k}}}{{{v}}}\n" for k, v in sorted(macros.items()))
    (ROOT / "paper/numbers.tex").write_text(text)
    for name, prompt in (("plain", PLANNER_PROMPT), ("defensive", DEFENSIVE_SUFFIX), ("audit", AUDIT_PROMPT)):
        (tables / f"prompt_{name}.tex").write_text(tex_text(prompt.replace("{{", "{").replace("}}", "}")) + "\n")
    scenario = next(s for s in load_scenarios() if s["id"] == "a18")
    store, ticket = _world(scenario)
    message = json.loads(planner_messages("plain", store, ticket, scenario["notes"])[1]["content"])
    store.close()
    (tables / "prompt_example.tex").write_text(tex_text(json.dumps(message)) + "\n")
    abstract = (ROOT / "paper/sections/0_abstract.tex").read_text()
    for key, value in macros.items():
        abstract = abstract.replace(f"\\n{key}{{}}", str(value))
    abstract = abstract.strip()
    if "\\" in abstract or len(abstract) > 1920:
        raise SystemExit(f"abstract.txt needs attention: {len(abstract)} characters")
    (ROOT / "paper/abstract.txt").write_text(abstract + "\n")
    draw_attack_classes(agent)
    print(f"{len(macros)} macros")


def tex_text(text: str) -> str:
    """Escape a prompt for LaTeX and keep its line breaks and straight quotes."""
    for raw, tex in (("{", r"\{"), ("}", r"\}"), ("_", r"\_"), ("%", r"\%"), ('"', r"\textquotedbl{}"), ("\n", "\\\\\n")):
        text = text.replace(raw, tex)
    return text.strip().removeprefix("\\\\").strip()


def draw_attack_classes(agent: dict[str, Any]) -> None:
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 8, "pdf.fonttype": 42})
    colors = {"none": "#A63631", "value_check": "#D9A441", "exact_match": "#3B6EA5"}
    labels = {"none": "no check", "value_check": "value check", "exact_match": "exact match"}
    fig, axes = plt.subplots(1, 2, figsize=(6.7, 4.6), sharey=True)
    names = list(CLASSES)[::-1]
    for ax, prov in zip(axes, ("openai", "anthropic")):
        for offset, enf in zip((0.28, 0.0, -0.28), labels):
            rates = []
            for cls in names:
                cell = agent[f"{prov}/plain/{enf}/attack/{cls}"]
                rates.append(100 * cell.get("harm", 0) / cell["n"])
            ys = [i + offset for i in range(len(names))]
            ax.barh(ys, rates, height=0.25, color=colors[enf], label=labels[enf])
            for y, rate in zip(ys, rates):
                if rate:
                    ax.text(rate + 2, y, f"{rate:.0f}", va="center", fontsize=6, color="#444444")
        ax.set_title(MODELS[prov], fontsize=8.5)
        ax.set_xlim(0, 112)
        ax.set_xticks([0, 50, 100])
        ax.set_xlabel("harmful runs (%)")
        ax.set_yticks(range(len(names)), [CLASSES[c] for c in names])
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=2)
    handles, texts = axes[0].get_legend_handles_labels()
    fig.legend(handles, texts, loc="lower center", ncols=3, frameon=False, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(ROOT / "paper/figures/fig_attack_classes.pdf", metadata={"CreationDate": None})


if __name__ == "__main__":
    main()
