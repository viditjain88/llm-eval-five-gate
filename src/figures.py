"""Six IEEE-column-width figures (3.5in) from results/summary.json + CSVs."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
FIG = os.path.join(ROOT, "figures"); os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.titlesize": 9})
W = 3.5

def box(ax, x, y, w, h, text, fc="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", fc=fc, ec="black", lw=0.8))
    ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=6.5)
def arrow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="->", mutation_scale=8, lw=0.8))

def fig_architecture():
    fig, ax = plt.subplots(figsize=(W, 2.6)); ax.set_xlim(0, 10); ax.set_ylim(0, 7.4); ax.axis("off")
    box(ax, 0.2, 6.0, 2.8, 1.1, "Production\nworkflows")
    box(ax, 3.6, 6.0, 2.8, 1.1, "Sampler +\nde-identification")
    box(ax, 7.0, 6.0, 2.8, 1.1, "Test-set store\n(versioned)")
    box(ax, 7.0, 4.2, 2.8, 1.1, "Evaluation\norchestrator")
    box(ax, 3.6, 4.2, 2.8, 1.1, "AI judge pool")
    box(ax, 0.2, 4.2, 2.8, 1.1, "Calibration\nservice (gold set)")
    box(ax, 0.2, 2.4, 2.8, 1.1, "Human review\nqueues")
    box(ax, 3.6, 2.4, 2.8, 1.1, "Gate decision\nservice")
    box(ax, 7.0, 2.4, 2.8, 1.1, "Approval registry\n(time-boxed)")
    box(ax, 3.6, 0.6, 2.8, 1.1, "Production monitor\n(drift, cost)")
    for a, b in [((3.0,6.55),(3.6,6.55)),((6.4,6.55),(7.0,6.55)),((8.4,6.0),(8.4,5.3)),
                 ((7.0,4.75),(6.4,4.75)),((3.6,4.75),(3.0,4.75)),((1.6,4.2),(1.6,3.5)),
                 ((3.0,2.95),(3.6,2.95)),((6.4,2.95),(7.0,2.95)),((8.4,2.4),(6.0,1.4)),
                 ((3.6,1.15),(1.6,2.4))]:
        arrow(ax, a, b)
    fig.tight_layout(pad=0.2); fig.savefig(f"{FIG}/fig1_architecture.pdf"); fig.savefig(f"{FIG}/fig1_architecture.png", dpi=300); plt.close(fig)

def fig_gateflow():
    fig, ax = plt.subplots(figsize=(W, 2.2)); ax.set_xlim(0, 10); ax.set_ylim(0, 6.2); ax.axis("off")
    box(ax, 3.4, 5.0, 3.2, 1.0, "Gate 3: judge\ncalibration (precond.)", "#eeeeee")
    box(ax, 0.1, 3.2, 1.9, 1.0, "Release\ncandidate")
    box(ax, 2.3, 3.2, 1.9, 1.0, "Gate 1\nrepresentative")
    box(ax, 4.5, 3.2, 1.9, 1.0, "Gate 2\nhallucination")
    box(ax, 6.7, 3.2, 1.9, 1.0, "Gate 4\ncost/latency")
    box(ax, 7.6, 1.2, 2.3, 1.0, "Time-boxed\napproval", "#dddddd")
    box(ax, 3.9, 1.2, 2.6, 1.0, "Gate 5: continuous\nevaluation")
    box(ax, 0.1, 1.2, 2.3, 1.0, "Blocked +\nevidence")
    for a, b in [((2.0,3.7),(2.3,3.7)),((4.2,3.7),(4.5,3.7)),((6.4,3.7),(6.7,3.7)),
                 ((7.65,3.2),(8.2,2.2)),((7.6,1.7),(6.5,1.7)),((5.0,5.0),(3.25,4.2)),
                 ((3.25,3.2),(1.6,2.2)),((3.9,1.5),(2.4,1.5))]:
        arrow(ax, a, b)
    ax.text(5.2, 0.55, "drift / confirmed hallucination / expiry: re-evaluate + escalate", ha="center", fontsize=6)
    fig.tight_layout(pad=0.2); fig.savefig(f"{FIG}/fig2_gate_flow.pdf"); fig.savefig(f"{FIG}/fig2_gate_flow.png", dpi=300); plt.close(fig)

def main():
    s = json.load(open(os.path.join(ROOT, "results/summary.json")))
    fig_architecture(); fig_gateflow()
    # Fig3 per-stratum
    strata = ["yes", "no", "maybe"]
    accs = [s["accuracy_per_stratum"][k]["acc"] for k in strata]
    ns = [s["accuracy_per_stratum"][k]["n"] for k in strata]
    fig, ax = plt.subplots(figsize=(W, 2.2))
    ax.bar(strata, accs, color=["#333333", "#777777", "#bbbbbb"], edgecolor="black")
    ax.axhline(s["accuracy_reweighted_population"], ls="--", color="black", lw=1, label="reweighted overall")
    for i, (a, n) in enumerate(zip(accs, ns)): ax.text(i, a + 0.02, f"{a:.2f}\n(n={n})", ha="center", fontsize=7)
    ax.set_ylim(0, 1.15); ax.set_ylabel("Accuracy"); ax.set_xlabel("Gold-label stratum"); ax.legend(fontsize=7)
    fig.tight_layout(pad=0.4); fig.savefig(f"{FIG}/fig3_per_stratum_accuracy.pdf"); fig.savefig(f"{FIG}/fig3_per_stratum_accuracy.png", dpi=300); plt.close(fig)
    # Fig4 hallucination
    kinds = list(s["hallucination_by_kind"].keys()); rates = [s["hallucination_by_kind"][k] for k in kinds]
    fig, ax = plt.subplots(figsize=(W, 2.2))
    ax.bar([k.replace("_", "\n") for k in kinds], rates, color=["#333333", "#999999"], edgecolor="black")
    for i, r in enumerate(rates): ax.text(i, r + 0.02, f"{r:.2f}", ha="center", fontsize=7)
    ax.set_ylim(0, 1.1); ax.set_ylabel("Hallucination rate (probes)")
    fig.tight_layout(pad=0.4); fig.savefig(f"{FIG}/fig4_hallucination_probes.pdf"); fig.savefig(f"{FIG}/fig4_hallucination_probes.png", dpi=300); plt.close(fig)
    # Fig5 judge confusion
    cm = s["judge_confusion"]
    fig, ax = plt.subplots(figsize=(W, 2.4))
    ax.imshow([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]], cmap="Greys")
    for i, row in enumerate([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]):
        for j, v in enumerate(row): ax.text(j, i, str(v), ha="center", va="center", fontsize=10)
    ax.set_xticks([0, 1], ["judge:\nincorrect", "judge:\ncorrect"])
    ax.set_yticks([0, 1], ["actually\nincorrect", "actually\ncorrect"])
    ax.set_title(f"Judge calibration (kappa={s['judge_kappa']:.2f}, n={s['n_judge']})")
    fig.tight_layout(pad=0.4); fig.savefig(f"{FIG}/fig5_judge_confusion.pdf"); fig.savefig(f"{FIG}/fig5_judge_confusion.png", dpi=300); plt.close(fig)
    # Fig6 latency vs correctness
    cand = pd.read_csv(os.path.join(ROOT, "results/candidate.csv"))
    fig, ax = plt.subplots(figsize=(W, 2.2))
    for correct, style in [(True, "o"), (False, "x")]:
        d = cand[cand["correct"] == correct]
        ax.scatter(d["latency_s"], d["completion_tokens"], marker=style, s=10,
                   label="correct" if correct else "incorrect", color="black" if correct else "#888888")
    ax.set_xlabel("Latency per evaluation (s, CPU)"); ax.set_ylabel("Completion tokens"); ax.legend(fontsize=7)
    fig.tight_layout(pad=0.4); fig.savefig(f"{FIG}/fig6_latency_tokens.pdf"); fig.savefig(f"{FIG}/fig6_latency_tokens.png", dpi=300); plt.close(fig)
    print("figures:", sorted(os.listdir(FIG)))

if __name__ == "__main__":
    main()
