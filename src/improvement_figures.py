"""Fig 7: before/after per gate (grouped bars) from improvement_summary.json."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
FIG = os.path.join(ROOT, "figures")
plt.rcParams.update({"font.size": 8, "font.family": "serif"})

def main():
    s = json.load(open(os.path.join(ROOT, "results/improvement_summary.json")))
    g1, g2, g4, g5 = s["gate1"], s["gate2"], s["gate4"], s["gate5"]
    # panels: (title, before, after, ylabel) rates in %
    panels = [
        ("G1 accuracy\n(n=240)", g1["paired_accuracy"]["before_rate"]*100,
         g1["paired_accuracy"]["after_rate"]*100),
        ("G2 fabrication\n(probes n=100)", g2["fabrication_rate_before"]*100,
         g2["fabrication_rate_after"]*100),
        ("G2 normal acc.\n(n=100)", g2["normal_paired_accuracy"]["before_rate"]*100,
         g2["normal_paired_accuracy"]["after_rate"]*100),
        ("G4 accuracy\n(400ch, n=100)", g4["paired_accuracy"]["before_rate"]*100,
         g4["paired_accuracy"]["after_rate"]*100),
        ("G4 latency (s)\n(n=100)", g4["mean_latency_before_s"], g4["mean_latency_after_s"]),
        ("G5 estimate err\n(pp, sim.)", abs(g5["stale_error_pp"]),
         abs(g5["refreshed_error_pp_median"])),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(7.16, 2.35))  # full text width, figure*
    for ax, (title, b, a) in zip(axes.flat, panels):
        ax.bar([0, 1], [b, a], color=["#bbbbbb", "#333333"], edgecolor="black", width=0.62)
        for i, v in enumerate([b, a]):
            ax.text(i, v + max(b, a)*0.03 + 0.4, f"{v:.1f}", ha="center", fontsize=7)
        ax.set_xticks([0, 1], ["before", "after"], fontsize=7)
        ax.set_title(title, fontsize=7.5)
        ax.set_ylim(0, max(b, a)*1.22 + 2)
        ax.tick_params(labelsize=7)
    fig.tight_layout(pad=0.6, w_pad=1.2, h_pad=1.4)
    fig.savefig(f"{FIG}/fig7_improvement_before_after.pdf")
    fig.savefig(f"{FIG}/fig7_improvement_before_after.png", dpi=300)
    print("fig7 written")

if __name__ == "__main__":
    main()
