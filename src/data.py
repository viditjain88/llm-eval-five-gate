"""Gate 1: stratified sampling from PubMedQA pqa_labeled (expert-labeled, 1000)."""
import os, random
import pandas as pd
from huggingface_hub import hf_hub_download

def load_pubmedqa(cfg):
    d = cfg["dataset"]
    # parquet export path for pqa_labeled split
    path = hf_hub_download(d["hf_repo"], "pqa_labeled/train-00000-of-00001.parquet",
                           repo_type="dataset", revision=d["hf_revision"],
                           local_dir=os.path.join(os.path.dirname(__file__), "..", "data", "raw"))
    df = pd.read_parquet(path)
    return df

def context_text(row, limit):
    ctx = row["context"]
    parts = list(ctx["contexts"]) if isinstance(ctx, dict) else []
    return " ".join(parts)[:limit]

def stratified_sample(df, cfg):
    rng = random.Random(cfg["seed"])
    quotas = cfg["experiment"]["quotas"]
    rows = []
    population = df["final_decision"].value_counts(normalize=True).to_dict()
    for label, q in quotas.items():
        pool = df[df["final_decision"] == label].to_dict("records")
        rng.shuffle(pool)
        for r in pool[:q]:
            rows.append({"pubid": int(r["pubid"]), "question": r["question"],
                         "context": context_text(r, cfg["experiment"]["context_char_limit"]),
                         "gold": label, "stratum": label})
    rng.shuffle(rows)
    return rows, population
