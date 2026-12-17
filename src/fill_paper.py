"""Fill %%PLACEHOLDER%% tokens in paper/main.tex from results/summary.json."""
import json, os
ROOT = os.path.join(os.path.dirname(__file__), "..")
s = json.load(open(os.path.join(ROOT, "results/summary.json")))
tex_path = os.path.join(ROOT, "paper/main.tex")
tex = open(tex_path).read()
per = s["accuracy_per_stratum"]
best = max(per, key=lambda k: per[k]["acc"]); worst = min(per, key=lambda k: per[k]["acc"])
comment = (f"accuracy was highest on \\textit{{{best}}} ({per[best]['acc']:.1%}) and lowest on "
           f"\\textit{{{worst}}} ({per[worst]['acc']:.1%}), a gap the pooled figure conceals.")
types = ", ".join(f"{k.replace('_',' ')}: {v}" for k, v in s["hallucination_by_type"].items()) or "none"
vals = {
 "%%N%%": str(s["n_candidate"]), "%%NY%%": str(per["yes"]["n"]), "%%NN%%": str(per["no"]["n"]),
 "%%NM%%": str(per["maybe"]["n"]),
 "%%ACCRAW%%": f"{s['accuracy_raw']:.1%}".replace("%", "\\%"),
 "%%ACCREW%%": f"{s['accuracy_reweighted_population']:.1%}".replace("%", "\\%"),
 "%%STRATUMCOMMENT%%": comment, "%%UNPARSEABLE%%": str(s["unparseable"]),
 "%%NPROBE%%": str(s["n_probes"]),
 "%%HALLRATE%%": f"{s['hallucination_rate']:.1%}".replace("%", "\\%"),
 "%%HALLREM%%": f"{s['hallucination_by_kind'].get('context_removed',0):.1%}".replace("%", "\\%"),
 "%%HALLSHUF%%": f"{s['hallucination_by_kind'].get('shuffled_context',0):.1%}".replace("%", "\\%"),
 "%%HALLTYPES%%": types, "%%NJUDGE%%": str(s["n_judge"]),
 "%%JUDGEAGR%%": f"{s['judge_agreement_rate']:.1%}".replace("%", "\\%"),
 "%%KAPPA%%": f"{s['judge_kappa']:.2f}",
 "%%LATMEAN%%": f"{s['latency_s']['mean']:.1f}", "%%LATP50%%": f"{s['latency_s']['p50']:.1f}",
 "%%LATP95%%": f"{s['latency_s']['p95']:.1f}", "%%TOKENS%%": f"{s['completion_tokens_mean']:.0f}",
 "%%COST%%": f"{s['assumed_cost_usd']:.3f}", "%%ACCPERDOLLAR%%": f"{s['accuracy_per_dollar']:.0f}",
 "%%PSI%%": f"{s['drift_psi_label_mix_shifted']:.2f}",
 "%%ACCSHIFT%%": f"{s['accuracy_under_shifted_mix']:.1%}".replace("%", "\\%"),
}
for k, v in vals.items():
    assert k in tex, f"missing {k}"
    tex = tex.replace(k, v)
assert "%%" not in tex, "unfilled placeholder remains"
open(tex_path, "w").write(tex)
print("filled", len(vals), "placeholders")
