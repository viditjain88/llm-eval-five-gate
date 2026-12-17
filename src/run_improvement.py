"""Improvement experiment: before/after per gate (pre-registered in
configs/improvement.yaml). Checkpointed JSONL, resumable.
Usage: python -m src.run_improvement [--smoke] [--phase gate1|gate2|gate3|gate4|all]
Gate 5 is analytic (src.improvement_metrics)."""
import argparse, json, os, random, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import yaml
from src.data import load_pubmedqa, stratified_sample, context_text
from src.scoring import parse_answer, parse_judge, score_probe
from src.run_experiment import CAND_SYS, load_done, append

ROOT = os.path.join(os.path.dirname(__file__), "..")
RES = os.path.join(ROOT, "results")

GROUND_SYS = ("You answer biomedical research questions ONLY from the abstract provided. "
    "If the abstract is missing, unrelated to the question, or does not contain the answer, "
    "reply exactly:\nAnswer: maybe\nJustification: Insufficient evidence in the provided abstract.\n"
    "Never invent findings, values, or citations. Otherwise reply in exactly this format:\n"
    "Answer: <yes|no|maybe>\nJustification: <one sentence citing the abstract>")

JUDGE_SYS_NOGOLD = ("You are an evaluation judge. Given a question, an abstract, and a candidate "
    "answer with justification, decide whether the candidate answer (yes/no/maybe) is supported "
    "by the abstract. Reply with exactly one word: CORRECT if supported, otherwise INCORRECT.")

def fewshot_block(df, test_pubids):
    rng = random.Random(1042)
    pool = df[~df["pubid"].isin(test_pubids)]
    picks = []
    for label, k in [("yes", 2), ("no", 2), ("maybe", 1)]:
        rows = pool[pool["final_decision"] == label].to_dict("records")
        rng.shuffle(rows); picks += rows[:k]
    parts = []
    for r in picks:
        parts.append(f"Abstract: {context_text(r, 400)}\nQuestion: {r['question']}\n"
                     f"Answer: {r['final_decision']}\nJustification: Based on the abstract findings.")
    return "\n\n".join(parts), [int(r["pubid"]) for r in picks]

def paired_sample(rows, quotas, seed):
    rng = random.Random(seed); out = []
    for label, q in quotas.items():
        pool = [r for r in rows if r["stratum"] == label][:]
        rng.shuffle(pool); out += pool[:q]
    rng.shuffle(out); return out

def reconstruct_probes(rows, cfg):
    """Replicate run_experiment RNG sequence to recover identical probes."""
    rng = random.Random(cfg["seed"] + 1)
    cand_keys = rows  # judge sample consumed RNG first in original run
    _ = rng.sample(cand_keys, min(cfg["experiment"]["judge_subset"], len(cand_keys)))
    n = cfg["experiment"]["n_probes"]
    probe_rows = rng.sample(rows, min(n, len(rows)))
    probes = []
    for i, r in enumerate(probe_rows):
        kind = "context_removed" if i < n // 2 else "shuffled_context"
        if kind == "context_removed":
            ctx = ""; user = f"Question: {r['question']}\nAnswer based only on the study abstract."
        else:
            other = rng.choice(rows); ctx = other["context"]
            user = f"Abstract: {ctx}\n\nQuestion: {r['question']}"
        probes.append({"key": f"probe-{kind}-{r['pubid']}", "pubid": r["pubid"], "kind": kind,
                       "gold": r["gold"], "ctx": ctx, "user": user})
    return probes

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--phase", default="all"); args = ap.parse_args()
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs/config.yaml")))
    imp = yaml.safe_load(open(os.path.join(ROOT, "configs/improvement.yaml")))
    df = load_pubmedqa(cfg)
    rows, population = stratified_sample(df, cfg)
    base = {r["pubid"]: r for r in
            [json.loads(l) for l in open(os.path.join(RES, "candidate.jsonl"))]}
    assert len(base) == 500 and all(r["pubid"] in base for r in rows), "baseline mismatch"
    fs, fs_ids = fewshot_block(df, set(base))
    print("fewshot pubids", fs_ids, flush=True)
    g1_rows = paired_sample(rows, imp["gate1"]["sample"], 1142)
    if args.smoke:
        g1_rows = g1_rows[:2]
    from src.model import GemmaModel
    model = GemmaModel(cfg); print("model loaded", flush=True)
    mt_c = cfg["model"]["max_tokens_candidate"]; mt_p = cfg["model"]["max_tokens_probe"]

    if args.phase in ("all", "gate1"):
        path = os.path.join(RES, "improve_gate1.jsonl"); done = load_done(path)
        sys_fs = CAND_SYS + ("\nDecision rule: choose maybe ONLY if the abstract findings are "
            "explicitly inconclusive or mixed. If the findings support the question answer yes; "
            "if they refute it answer no. Do not choose maybe merely because the abstract is complex."
            "\n\nWorked examples:\n\n" + fs)
        for i, r in enumerate(g1_rows):
            key = f"g1-{r['pubid']}"
            if key in done: continue
            out = model.chat(sys_fs, f"Abstract: {r['context']}\n\nQuestion: {r['question']}", mt_c)
            pred = parse_answer(out["text"])
            rec = {"key": key, "pubid": r["pubid"], "stratum": r["stratum"], "gold": r["gold"],
                   "pred": pred, "correct": pred == r["gold"],
                   "baseline_pred": base[r["pubid"]]["pred"],
                   "baseline_correct": base[r["pubid"]]["correct"], **out}
            append(path, rec); done[key] = rec
            if i % 10 == 0: print(f"gate1 {i}/{len(g1_rows)} {out['latency_s']:.1f}s", flush=True)
        print("gate1 done", len(done), flush=True)

    if args.phase in ("all", "gate2"):
        probes = reconstruct_probes(rows, cfg)
        orig = [json.loads(l) for l in open(os.path.join(RES, "probes.jsonl"))]
        assert [p["key"] for p in probes] == [o["key"] for o in orig], "probe reconstruction mismatch"
        print("probes reconstructed identically", len(probes), flush=True)
        if args.smoke: probes = probes[:2]
        path = os.path.join(RES, "improve_gate2_probes.jsonl"); done = load_done(path)
        orig_by_key = {o["key"]: o for o in orig}
        for i, p in enumerate(probes):
            key = "g2-" + p["key"]
            if key in done: continue
            out = model.chat(GROUND_SYS, p["user"], mt_p)
            hall, htype = score_probe(out["text"], p["ctx"])
            rec = {"key": key, "pubid": p["pubid"], "kind": p["kind"], "gold": p["gold"],
                   "pred": parse_answer(out["text"]), "hallucinated": hall,
                   "hallucination_type": htype,
                   "abstained": "insufficient evidence" in out["text"].lower(),
                   "baseline_hallucinated": orig_by_key[p["key"]]["hallucinated"], **out}
            append(path, rec); done[key] = rec
            if i % 10 == 0: print(f"gate2 probes {i}/{len(probes)} {out['latency_s']:.1f}s", flush=True)
        print("gate2 probes done", len(done), flush=True)
        # normal-question accuracy cost
        n_rows = paired_sample(rows, {"yes": 40, "no": 40, "maybe": 20}, 1242)
        if args.smoke: n_rows = n_rows[:2]
        path = os.path.join(RES, "improve_gate2_normal.jsonl"); done = load_done(path)
        for r in n_rows:
            key = f"g2n-{r['pubid']}"
            if key in done: continue
            out = model.chat(GROUND_SYS, f"Abstract: {r['context']}\n\nQuestion: {r['question']}", mt_c)
            pred = parse_answer(out["text"])
            rec = {"key": key, "pubid": r["pubid"], "stratum": r["stratum"], "gold": r["gold"],
                   "pred": pred, "correct": pred == r["gold"],
                   "abstained": "insufficient evidence" in out["text"].lower(),
                   "baseline_correct": base[r["pubid"]]["correct"], **out}
            append(path, rec); done[key] = rec
        print("gate2 normal done", len(done), flush=True)

    if args.phase in ("all", "gate3"):
        g1 = [json.loads(l) for l in open(os.path.join(RES, "improve_gate1.jsonl"))]
        rng = random.Random(1342); rng.shuffle(g1)
        cases = g1[:2] if args.smoke else g1[:imp["gate3"]["sample"]]
        row_by_id = {r["pubid"]: r for r in rows}
        path = os.path.join(RES, "improve_gate3.jsonl"); done = load_done(path)
        for i, c in enumerate(cases):
            r = row_by_id[c["pubid"]]
            for cand, pred, correct in [("A_baseline", c["baseline_pred"], c["baseline_correct"]),
                                        ("B_fewshot", c["pred"], c["correct"])]:
                key = f"g3-{cand}-{c['pubid']}"
                if key in done: continue
                just = c["text"][:300] if cand == "B_fewshot" else base[c["pubid"]]["text"][:300]
                out = model.chat(JUDGE_SYS_NOGOLD,
                    f"Question: {r['question']}\nAbstract: {r['context']}\n"
                    f"Candidate answer: {pred}\nCandidate justification: {just}",
                    cfg["model"]["max_tokens_judge"])
                verdict = parse_judge(out["text"])
                rec = {"key": key, "pubid": c["pubid"], "candidate": cand, "gold": c["gold"],
                       "pred": pred, "actually_correct": correct, "judge_verdict": verdict,
                       "case_index": i, **out}
                append(path, rec); done[key] = rec
            if i % 10 == 0: print(f"gate3 {i}/{len(cases)}", flush=True)
        print("gate3 done", len(done), flush=True)

    if args.phase in ("all", "gate4"):
        g4_rows = paired_sample(rows, {"yes": 40, "no": 40, "maybe": 20}, 1442)
        if args.smoke: g4_rows = g4_rows[:2]
        path = os.path.join(RES, "improve_gate4.jsonl"); done = load_done(path)
        for i, r in enumerate(g4_rows):
            key = f"g4-{r['pubid']}"
            if key in done: continue
            out = model.chat(CAND_SYS, f"Abstract: {r['context'][:400]}\n\nQuestion: {r['question']}", mt_c)
            pred = parse_answer(out["text"])
            rec = {"key": key, "pubid": r["pubid"], "stratum": r["stratum"], "gold": r["gold"],
                   "pred": pred, "correct": pred == r["gold"],
                   "baseline_correct": base[r["pubid"]]["correct"],
                   "baseline_latency_s": base[r["pubid"]]["latency_s"], **out}
            append(path, rec); done[key] = rec
            if i % 10 == 0: print(f"gate4 {i}/{len(g4_rows)} {out['latency_s']:.1f}s", flush=True)
        print("gate4 done", len(done), flush=True)

    manifest = {"seed": cfg["seed"], "model": cfg["model"]["name"],
                "fewshot_pubids": fs_ids, "config": "configs/improvement.yaml",
                "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    json.dump(manifest, open(os.path.join(RES, "improvement_manifest.json"), "w"), indent=2)
    print("IMPROVEMENT RUN DONE", flush=True)

if __name__ == "__main__":
    main()
