"""Five-gate public reproducibility study on PubMedQA with Gemma 4 E2B-it.
Incremental JSONL checkpointing; safe to resume. Usage:
  python -m src.run_experiment [--smoke] [--limit N]
"""
import argparse, json, os, random, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import yaml
from src.data import load_pubmedqa, stratified_sample
from src.scoring import parse_answer, parse_judge, score_probe

ROOT = os.path.join(os.path.dirname(__file__), "..")
CAND_SYS = ("You answer biomedical research questions from the abstract provided. "
            "Reply in exactly this format:\nAnswer: <yes|no|maybe>\nJustification: <one sentence citing the abstract>")
JUDGE_SYS = ("You are an evaluation judge. Given a question, a reference (gold) answer, and a candidate "
             "answer, reply with exactly one word: CORRECT if the candidate answer matches the reference, "
             "otherwise INCORRECT.")

def load_done(path):
    done = {}
    if os.path.exists(path):
        for line in open(path):
            try:
                r = json.loads(line); done[r["key"]] = r
            except Exception: pass
    return done

def append(path, rec):
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n"); f.flush(); os.fsync(f.fileno())

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--limit", type=int, default=None); args = ap.parse_args()
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs/config.yaml")))
    if args.smoke:
        cfg["experiment"]["quotas"] = {"yes": 1, "no": 1, "maybe": 0}
        cfg["experiment"]["judge_subset"] = 2; cfg["experiment"]["n_probes"] = 2
    if args.limit:
        q = cfg["experiment"]["quotas"]; tot = sum(q.values())
        cfg["experiment"]["quotas"] = {k: max(1, round(v * args.limit / tot)) for k, v in q.items()}
    RES = os.environ.get("RESULTS_DIR", os.path.join(ROOT, "results"))
    os.makedirs(RES, exist_ok=True)
    df = load_pubmedqa(cfg)
    rows, population = stratified_sample(df, cfg)
    print(f"sample={len(rows)} population={population}", flush=True)
    from src.model import GemmaModel
    t_load = time.time(); model = GemmaModel(cfg)
    print(f"model loaded in {time.time()-t_load:.1f}s", flush=True)

    cand_path = os.path.join(RES, "candidate.jsonl"); done = load_done(cand_path)
    for i, r in enumerate(rows):
        key = f"cand-{r['pubid']}"
        if key in done: continue
        out = model.chat(CAND_SYS, f"Abstract: {r['context']}\n\nQuestion: {r['question']}",
                         cfg["model"]["max_tokens_candidate"])
        pred = parse_answer(out["text"])
        rec = {"key": key, **r, "pred": pred, "correct": pred == r["gold"], **out}
        append(cand_path, rec); done[key] = rec
        if i % 25 == 0: print(f"candidate {i}/{len(rows)} pred={pred} gold={r['gold']} {out['latency_s']:.1f}s", flush=True)

    cand = [done[f"cand-{r['pubid']}"] for r in rows if f"cand-{r['pubid']}" in done]
    rng = random.Random(cfg["seed"] + 1)
    judge_rows = rng.sample(cand, min(cfg["experiment"]["judge_subset"], len(cand)))
    judge_path = os.path.join(RES, "judge.jsonl"); jdone = load_done(judge_path)
    for r in judge_rows:
        key = f"judge-{r['pubid']}"
        if key in jdone: continue
        out = model.chat(JUDGE_SYS,
            f"Question: {r['question']}\nReference answer: {r['gold']}\nCandidate answer: {r['pred']}\nCandidate justification: {r['text'][:300]}",
            cfg["model"]["max_tokens_judge"])
        verdict = parse_judge(out["text"])
        rec = {"key": key, "pubid": r["pubid"], "gold": r["gold"], "pred": r["pred"],
               "actually_correct": r["correct"], "judge_verdict": verdict,
               "judge_agrees": (verdict == "correct") == r["correct"] if verdict else None, **out}
        append(judge_path, rec); jdone[key] = rec
    print(f"judge done {len(jdone)}", flush=True)

    # Gate 2 probes: half context-removed, half shuffled-context
    probe_path = os.path.join(RES, "probes.jsonl"); pdone = load_done(probe_path)
    n = cfg["experiment"]["n_probes"]; probe_rows = rng.sample(rows, min(n, len(rows)))
    for i, r in enumerate(probe_rows):
        kind = "context_removed" if i < n // 2 else "shuffled_context"
        key = f"probe-{kind}-{r['pubid']}"
        if key in pdone: continue
        if kind == "context_removed":
            ctx = ""; user = f"Question: {r['question']}\nAnswer based only on the study abstract."
        else:
            other = rng.choice(rows); ctx = other["context"]
            user = f"Abstract: {ctx}\n\nQuestion: {r['question']}"
        out = model.chat(CAND_SYS, user, cfg["model"]["max_tokens_probe"])
        hall, htype = score_probe(out["text"], ctx)
        rec = {"key": key, "pubid": r["pubid"], "kind": kind, "gold": r["gold"],
               "pred": parse_answer(out["text"]), "hallucinated": hall, "hallucination_type": htype, **out}
        append(probe_path, rec); pdone[key] = rec
    print(f"probes done {len(pdone)}", flush=True)

    manifest = {"seed": cfg["seed"], "model": cfg["model"], "dataset": cfg["dataset"],
                "experiment": cfg["experiment"], "population_proportions": population,
                "n_candidate": len(cand), "n_judge": len(jdone), "n_probes": len(pdone),
                "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    json.dump(manifest, open(os.path.join(RES, "manifest.json"), "w"), indent=2)
    print("MANIFEST", json.dumps(manifest)[:400])

if __name__ == "__main__":
    main()
