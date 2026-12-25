# Applied Research & Paper Reproductions

This directory tracks reproducible ablation harnesses inspired by:

1. **Self-RAG** — Asai et al. (2023), *Learning to Retrieve, Generate, and Critique through Self-Reflection* (`arXiv:2310.11511`).
2. **Corrective RAG (CRAG)** — Yan et al. (2024), *Corrective Retrieval Augmented Generation* (`arXiv:2401.15884`).
3. **Two-Stage Bi-Encoder + Cross-Encoder Reranking** — dense recall (top-50) followed by cross-encoder scoring (top-5) vs. dense-only baseline.

## Experimental Protocol

- **Datasets**: HotpotQA (multi-hop RAG), HaluEval (hallucination detection), BFCL (function calling), plus custom indirect prompt-injection & PII canary sets.
- **Statistical Rigor**: Every candidate ablation is compared against the baseline on identical items via `paired_bootstrap_ci` (95% CI) and exact two-sided `mcnemar_test` in `evalguard.stats`.
- **Judge Calibration**: Pairwise LLM-as-a-judge audits run `(A, B)` and `(B, A)` via `evaluate_pairwise_with_swap` and report Cohen's κ against a human-labeled subset.

## Results Log

> Populate after executing full dataset runs with `pip install -e ".[ml,eval]"`. No synthetic numbers are recorded as paper benchmarks.

| Variant | Dataset | Mean Score | Δ vs. Baseline (95% CI) | p95 Latency (ms) | Cost / Case | Status |
|:---|:---|---:|---:|---:|---:|:---|
| Vanilla RAG (Dense top-5) | HotpotQA | — | — | — | — | Pending full run |
| Bi-Encoder + Cross-Encoder | HotpotQA | — | — | — | — | Pending full run |
| Self-RAG Gating | HotpotQA | — | — | — | — | Pending full run |
| CRAG Rewrite Fallback | HotpotQA | — | — | — | — | Pending full run |
