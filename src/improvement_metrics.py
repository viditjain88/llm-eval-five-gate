"""Improvement metrics: paired before/after per gate -> improvement_summary.json + CSVs.
Gate 5 analytic simulation from existing records."""
import json, math, os, random, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pandas as pd
from sklearn.metrics import cohen_kappa_score

ROOT = os.path.join(os.path.dirname(__file__), ".."); RES = os.path.join(ROOT, "results")
def read(p): return [json.loads(l) for l in open(p)] if os.path.exists(p) else []
def mcnemar(b, c):
    # exact two-sided binomial on discordant pairs
    n = b + c
    if n == 0: return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * p)
def paired(df, before, after):
    b = int(((df[before] == False) & (df[after] == True)).sum())  # noqa: E712 gained
    c = int(((df[before] == True) & (df[after] == False)).sum())  # noqa: E712 lost
    return {"n": int(len(df)), "before_rate": float(df[before].mean()),
            "after_rate": float(df[after].mean()),
            "delta_pp": float((df[after].mean() - df[before].mean()) * 100),
            "gained": b, "lost": c, "mcnemar_exact_p": mcnemar(b, c)}

def main():
    s = {}
    # Gate 1
    g1 = pd.DataFrame(read(os.path.join(RES, "improve_gate1.jsonl")))
    g1.to_csv(os.path.join(RES, "improve_gate1.csv"), index=False)
    base = pd.DataFrame(read(os.path.join(RES, "candidate.jsonl")))
    s["gate1"] = {"intervention": "decision rule + 5 held-out few-shot examples targeting maybe-overprediction",
        "paired_accuracy": paired(g1, "baseline_correct", "correct"),
        "maybe_pred_rate_before": float((g1.baseline_pred == "maybe").mean()),
        "maybe_pred_rate_after": float((g1.pred == "maybe").mean()),
        "per_stratum": {k: paired(v, "baseline_correct", "correct")
                        for k, v in g1.groupby("stratum")},
        "mean_latency_s_after": float(g1.latency_s.mean())}
    # Gate 2
    pr = pd.DataFrame(read(os.path.join(RES, "improve_gate2_probes.jsonl")))
    pr.to_csv(os.path.join(RES, "improve_gate2_probes.csv"), index=False)
    nm = pd.DataFrame(read(os.path.join(RES, "improve_gate2_normal.jsonl")))
    nm.to_csv(os.path.join(RES, "improve_gate2_normal.csv"), index=False)
    # fabrication: before/after as "bad" -> invert for paired() semantics via temp cols
    pr["before_ok"] = ~pr.baseline_hallucinated; pr["after_ok"] = ~pr.hallucinated
    s["gate2"] = {"intervention": "grounding/abstention instruction",
        "probes_paired_not_hallucinated": paired(pr, "before_ok", "after_ok"),
        "fabrication_rate_before": float(pr.baseline_hallucinated.mean()),
        "fabrication_rate_after": float(pr.hallucinated.mean()),
        "fabrication_by_kind_after": pr.groupby("kind").hallucinated.mean().astype(float).to_dict(),
        "abstention_rate_probes_maybe_answer": float((pr.pred == "maybe").mean()),
        "abstention_phrase_rate_probes": float(pr.abstained.mean()),
        "normal_paired_accuracy": paired(nm, "baseline_correct", "correct"),
        "over_refusal_phrase_rate_normal": float(nm.abstained.mean()),
        "maybe_answer_rate_normal_after": float((nm.pred == "maybe").mean())}
    # Gate 3
    g3 = pd.DataFrame(read(os.path.join(RES, "improve_gate3.jsonl")))
    g3.to_csv(os.path.join(RES, "improve_gate3.csv"), index=False)
    g3 = g3.dropna(subset=["judge_verdict"])
    g3["judge_correct"] = g3.judge_verdict == "correct"
    calib = g3[g3.case_index < 30]; sel = g3[g3.case_index >= 30]
    tp = int(((calib.actually_correct) & (calib.judge_correct)).sum())
    fn = int(((calib.actually_correct) & (~calib.judge_correct)).sum())
    fp = int(((~calib.actually_correct) & (calib.judge_correct)).sum())
    tn = int(((~calib.actually_correct) & (~calib.judge_correct)).sum())
    sens = tp / (tp + fn) if tp + fn else None; spec = tn / (tn + fp) if tn + fp else None
    def corrected(rate):
        if sens is None or spec is None or sens + spec - 1 == 0: return None
        return (rate + spec - 1) / (sens + spec - 1)
    sel_stats = {}
    for cand, v in sel.groupby("candidate"):
        raw = float(v.judge_correct.mean())
        sel_stats[cand] = {"n": int(len(v)), "true_accuracy": float(v.actually_correct.mean()),
                           "raw_judge_rate": raw, "corrected_estimate": corrected(raw)}
    cands = sorted(sel_stats)
    raw_pick = max(cands, key=lambda c: sel_stats[c]["raw_judge_rate"])
    cal_pick = max(cands, key=lambda c: (sel_stats[c]["corrected_estimate"] is not None,
                                         sel_stats[c]["corrected_estimate"] or -9))
    true_pick = max(cands, key=lambda c: sel_stats[c]["true_accuracy"])
    s["gate3"] = {"judge_no_reference": True, "n_judge_calls_total": int(len(pd.DataFrame(read(os.path.join(RES, "improve_gate3.jsonl"))))),
        "n_judge_parseable": int(len(g3)),
        "judge_agreement": float((g3.judge_correct == g3.actually_correct).mean()),
        "judge_kappa": float(cohen_kappa_score(g3.actually_correct.astype(int), g3.judge_correct.astype(int))),
        "calibration": {"n_calls": int(len(calib)), "tp": tp, "fn": fn, "fp": fp, "tn": tn,
                        "sensitivity": sens, "specificity": spec},
        "selection": sel_stats, "raw_pick": raw_pick, "calibrated_pick": cal_pick,
        "true_better": true_pick,
        "raw_pick_correct": raw_pick == true_pick, "calibrated_pick_correct": cal_pick == true_pick}
    # Gate 4
    g4 = pd.DataFrame(read(os.path.join(RES, "improve_gate4.jsonl")))
    g4.to_csv(os.path.join(RES, "improve_gate4.csv"), index=False)
    cost_h = 0.05
    def apd(acc, lat_sum): return acc / (lat_sum / 3600 * cost_h)
    s["gate4"] = {"intervention": "abstract truncation 1000 -> 400 chars",
        "paired_accuracy": paired(g4, "baseline_correct", "correct"),
        "mean_latency_before_s": float(g4.baseline_latency_s.mean()),
        "mean_latency_after_s": float(g4.latency_s.mean()),
        "latency_reduction_pct": float((1 - g4.latency_s.mean() / g4.baseline_latency_s.mean()) * 100),
        "accuracy_per_dollar_before": apd(g4.baseline_correct.mean(), g4.baseline_latency_s.sum()),
        "accuracy_per_dollar_after": apd(g4.correct.mean(), g4.latency_s.sum())}
    # Gate 5 simulation
    manifest = json.load(open(os.path.join(RES, "manifest.json")))
    pop = manifest["population_proportions"]; labels = ["yes", "no", "maybe"]
    per = base.groupby("stratum").correct.mean()
    shifted = {"yes": 0.75, "no": 0.20, "maybe": 0.05}
    stale = float(sum(pop[l] * per[l] for l in labels))
    true_shifted = float(sum(shifted[l] * per[l] for l in labels))
    rng = random.Random(2042)
    pools = {l: base[base.stratum == l].correct.tolist() for l in labels}
    ests, psis = [], []
    for _ in range(2000):
        counts = {l: 0 for l in labels}; correct = 0
        for _ in range(500):
            u = rng.random(); acc = 0
            for l in labels:
                acc += shifted[l]
                if u <= acc: break
            counts[l] += 1; correct += rng.choice(pools[l])
        ests.append(correct / 500)
        psis.append(sum((counts[l]/500 - pop[l]) * math.log((counts[l]/500) / pop[l]) for l in labels))
    ests.sort(); psis.sort()
    s["gate5"] = {"simulation": True, "shifted_mix": shifted,
        "stale_approval_estimate": stale, "true_shifted_accuracy": true_shifted,
        "stale_error_pp": (stale - true_shifted) * 100,
        "refreshed_estimate_median": ests[1000],
        "refreshed_estimate_p5_p95": [ests[100], ests[1900]],
        "refreshed_error_pp_median": (ests[1000] - true_shifted) * 100,
        "psi_refreshed_median": psis[1000],
        "detection_rate_psi_gt_0.2": float(sum(p > 0.2 for p in psis) / len(psis))}
    json.dump(s, open(os.path.join(RES, "improvement_summary.json"), "w"), indent=2)
    print(json.dumps(s, indent=2))

if __name__ == "__main__":
    main()
