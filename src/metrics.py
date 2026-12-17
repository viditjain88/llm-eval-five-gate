"""Compute summary metrics from results/*.jsonl -> results/summary.json + CSVs.
Gate 5 drift simulation included (deterministic, from candidate records)."""
import json, math, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pandas as pd, yaml
from sklearn.metrics import cohen_kappa_score, confusion_matrix

ROOT = os.path.join(os.path.dirname(__file__), "..")
def read_jsonl(p):
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []

def psi(expected, actual):
    return sum((a - e) * math.log(a / e) for e, a in zip(expected, actual) if e > 0 and a > 0)

def main():
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs/config.yaml")))
    cand = pd.DataFrame(read_jsonl(os.path.join(ROOT, "results/candidate.jsonl")))
    judge = pd.DataFrame(read_jsonl(os.path.join(ROOT, "results/judge.jsonl")))
    probes = pd.DataFrame(read_jsonl(os.path.join(ROOT, "results/probes.jsonl")))
    manifest = json.load(open(os.path.join(ROOT, "results/manifest.json")))
    pop = manifest["population_proportions"]
    s = {}
    # Gate 1
    s["n_candidate"] = int(len(cand))
    s["accuracy_raw"] = float(cand["correct"].mean())
    per = cand.groupby("stratum")["correct"].agg(["mean", "count"])
    s["accuracy_per_stratum"] = {k: {"acc": float(v["mean"]), "n": int(v["count"])} for k, v in per.iterrows()}
    s["accuracy_reweighted_population"] = float(sum(pop[k] * per.loc[k, "mean"] for k in pop if k in per.index))
    s["unparseable"] = int(cand["pred"].isna().sum())
    cand.to_csv(os.path.join(ROOT, "results/candidate.csv"), index=False)
    # Gate 2
    s["n_probes"] = int(len(probes))
    s["hallucination_rate"] = float(probes["hallucinated"].mean())
    s["hallucination_by_kind"] = probes.groupby("kind")["hallucinated"].mean().astype(float).to_dict()
    s["hallucination_by_type"] = probes[probes["hallucinated"]]["hallucination_type"].value_counts().astype(int).to_dict()
    s["taxonomy_not_applicable"] = ["invented_policy_clause", "invented_procedure_code"]
    probes.to_csv(os.path.join(ROOT, "results/probes.csv"), index=False)
    # Gate 3
    j = judge.dropna(subset=["judge_verdict"])
    s["n_judge"] = int(len(j)); s["judge_unparseable"] = int(len(judge) - len(j))
    s["judge_agreement_rate"] = float(j["judge_agrees"].mean())
    s["judge_kappa"] = float(cohen_kappa_score(j["actually_correct"].astype(int),
                                               (j["judge_verdict"] == "correct").astype(int)))
    cm = confusion_matrix(j["actually_correct"].astype(int), (j["judge_verdict"] == "correct").astype(int), labels=[0, 1])
    s["judge_confusion"] = {"tn": int(cm[0,0]), "fp": int(cm[0,1]), "fn": int(cm[1,0]), "tp": int(cm[1,1])}
    judge.to_csv(os.path.join(ROOT, "results/judge.csv"), index=False)
    # Gate 4
    lat = cand["latency_s"]
    s["latency_s"] = {"mean": float(lat.mean()), "p50": float(lat.median()), "p95": float(lat.quantile(0.95))}
    s["completion_tokens_mean"] = float(cand["completion_tokens"].mean())
    s["decode_tok_per_s_est"] = float((cand["completion_tokens"] / cand["latency_s"]).mean())
    cpu_hours = float(lat.sum()) / 3600
    s["candidate_cpu_hours"] = cpu_hours
    cost = cpu_hours * cfg["experiment"]["cost_usd_per_cpu_hour"]
    s["assumed_cost_usd"] = cost
    s["accuracy_per_dollar"] = float(s["accuracy_reweighted_population"] / cost) if cost else None
    # Gate 5 drift simulation: baseline mix = population; shifted mix yes-heavy + longer contexts
    labels = ["yes", "no", "maybe"]
    base = [pop[l] for l in labels]
    shifted = [0.75, 0.20, 0.05]
    s["drift_psi_label_mix_shifted"] = psi(base, shifted)
    s["drift_psi_threshold"] = 0.2
    s["drift_detected"] = bool(s["drift_psi_label_mix_shifted"] > 0.2)
    # accuracy under shifted mix (reweighted per-stratum) = expected degradation signal
    s["accuracy_under_shifted_mix"] = float(sum(w * per.loc[l, "mean"] for w, l in zip(shifted, labels)))
    json.dump(s, open(os.path.join(ROOT, "results/summary.json"), "w"), indent=2)
    print(json.dumps(s, indent=2))

if __name__ == "__main__":
    main()
