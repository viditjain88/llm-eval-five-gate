# llm-eval-five-gate

Five-gate evaluation framework for production healthcare LLMs, with a public
reproducibility study on PubMedQA using Gemma 4 E2B-it.

Companion code and paper source for: *Gating Production LLMs in Healthcare:
A Five-Gate Evaluation Framework at 10,000 Evaluations per Month*
(IEEE Cloud Summit 2027, Track 4: Industry Papers — draft, not yet submitted).

## Integrity note

Two kinds of numbers appear in the paper and they are never blended:

- **Production experience (paper §5.1):** the author's operating metrics
  (>10,000 evaluations/month, 94% production accuracy, LoRA 70%/95%).
  Several production details remain `[CONFIRM]` placeholders pending the
  author's clearance.
- **Public reproducibility study (paper §5.2, this repo):** a fresh experiment
  on public data (PubMedQA, MIT license) with an open model
  (Gemma 4 E2B-it QAT Q4_0 GGUF, Apache 2.0). Every number in §5.2 traces to
  `results/summary.json`, generated from the raw records in `results/*.jsonl`.

## The five gates

1. **Representative evaluation** — stratified test sets from real cases, rare
   but expensive categories oversampled, results reweighted to population mix.
2. **Hallucination as a separate failure class** — four-type taxonomy
   (invented policy clause, invented procedure code, invented clinical fact,
   unsupported inference), own threshold, zero-tolerance review queue.
3. **Calibrated AI judges** — judge treated as a measurement instrument,
   agreement with reference labels measured (Cohen's kappa) and re-measured on
   any judge change.
4. **Cost and latency as quality** — accuracy per dollar and latency under load
   scored alongside accuracy.
5. **Continuous post-release evaluation** — drift monitoring, refreshed test
   sets, time-boxed approvals with automatic escalation.

## Reproduce the public study

Requirements: Python 3.12, ~4 GB RAM free, ~4 GB disk for model weights, CPU only.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python tests/test_scoring.py
.venv/bin/python -m src.run_experiment --smoke   # 2-sample smoke test
.venv/bin/python -m src.run_experiment           # full run (checkpointed, resumable)
.venv/bin/python -m src.metrics                  # -> results/summary.json + CSVs
.venv/bin/python -m src.figures                  # -> figures/*.pdf|png
```

Model and dataset are pinned by revision in `configs/config.yaml`
(model `google/gemma-4-E2B-it-qat-q4_0-gguf`, dataset `qiaojin/PubMedQA`
`pqa_labeled`). Weights and raw data download on first run and are git-ignored.
The run manifest (`results/manifest.json`) records seed, versions and counts.

Experiment design: 500 stratified samples (yes 200 / no 200 / maybe 100,
`maybe` oversampled as the rare stratum), 200 judge-calibration cases,
100 hallucination probes (50 context-removed, 50 shuffled-context).
The judge is the same model with a rubric prompt — a stated limitation
(self-judging); calibration is against dataset gold labels.

## Improvement experiment (paper §5.3)

Pre-registered before/after tests per gate (`configs/improvement.yaml`,
fixed before running; paired items, exact McNemar, nulls reported):

```bash
.venv/bin/python -m src.run_improvement        # checkpointed, resumable
.venv/bin/python -m src.improvement_metrics    # -> results/improvement_summary.json
.venv/bin/python -m src.improvement_figures    # -> figures/fig7_*
```

Headline results (public study only): Gate 2 grounding cut probe
fabrication 89% -> 2% with small normal-accuracy cost; Gate 4 cheaper
configuration cut latency 34% at statistically unchanged accuracy;
Gate 1 targeted prompt fix raised aggregate accuracy but collapsed the
`maybe` stratum (blocked by per-stratum floors); Gate 3 judge without
reference label was unusable (kappa 0) and correctly rejected by
calibration; Gate 5 refreshed-set estimate error +0.03pp vs stale
+0.55pp (simulation).

## Paper

`paper/main.tex` is IEEEtran two-column (conference). Build:

```bash
cd paper && pdflatex main.tex && pdflatex main.tex
```

## Layout

- `src/` — data sampling, model wrapper, scoring, experiment runner, metrics, figures
- `configs/config.yaml` — seed, pinned model/dataset revisions, quotas
- `results/` — raw JSONL records, CSVs, `summary.json`, `manifest.json`
- `figures/` — IEEE figures (PDF + PNG), incl. fig7 before/after per gate
- `paper/` — LaTeX source and built PDF

## License

Apache-2.0 (see `LICENSE`). PubMedQA is MIT-licensed; Gemma 4 weights are
Apache-2.0. No production or patient data is included in this repository.
