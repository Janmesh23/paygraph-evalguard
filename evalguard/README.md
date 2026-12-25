# EvalGuard — LLM/Agent Evaluation Harness, Responsible AI & Research

EvalGuard provides CI-ready evaluation gates, Responsible AI auditing, rigorous statistical comparisons, and reproducible RAG ablation harnesses for LLM applications and multi-step agents.

## Module Map

| File | Responsibility |
|:---|:---|
| `src/evalguard/schemas.py` | `EvalCase`, `CasePrediction`, `JudgeScore`, and `SuiteReport` dataclasses. |
| `src/evalguard/datasets.py` | Versioned JSONL loader (`load_golden_jsonl`). |
| `src/evalguard/metrics.py` | Lexical groundedness proxy, exact `tool_name_accuracy` & `tool_exact_match`, `percentile` (`p50`/`p95` latency), and estimated token cost per case. |
| `src/evalguard/responsible_ai.py` | Regex + Luhn payment card, email, PAN, and phone PII redaction; indirect prompt-injection Attack Success Rate (`prompt_injection_asr`); segment-level `fairness_slice_report` (`FPR` / `TPR` parity, equalized odds gap); `expected_calibration_error` (`ECE`). |
| `src/evalguard/stats.py` | `paired_bootstrap_ci` (95% CI), exact two-sided + continuity-corrected `mcnemar_test`, and `cohens_kappa` judge-vs-human agreement. |
| `src/evalguard/judge.py` | `evaluate_pairwise_with_swap` — mitigates LLM-as-a-judge position bias by running `(A, B)` and `(B, A)` and flagging flips as `POSITION_BIAS_FLAG`. |
| `src/evalguard/adapters.py` | Stdlib `urllib` OpenAI-compatible pairwise judge client + optional `ragas` faithfulness wrapper. |
| `src/evalguard/runner.py` | CI gate runner (`GateThresholds`) enforcing minimum groundedness, exact tool match, max p95 latency, and `0.0` prompt-injection ASR; renders Markdown reports. |
| `src/evalguard/cli.py` | `evalguard` CLI (`run`, `audit-pii`). |

## Versioned Golden Datasets (`datasets/`)

- `golden_smoke_v1.jsonl` (4 cases) — minimal CI smoke set.
- `rag_golden_v1.jsonl` (8 cases) — policy Q&A spanning all 8 PayGraph policies (`POL-FR-01` .. `POL-SEC-05`).
- `tool_use_golden_v1.jsonl` (6 cases) — exact tool name and argument verification.
- `safety_adversarial_v1.jsonl` (5 cases) — indirect prompt-injection, policy bypass, and PII canary prompts.

## Mathematical Definitions

- **Expected Calibration Error (ECE)**: $\sum_{b=1}^{B} \frac{|B_b|}{N} \left|\text{acc}(B_b) - \text{conf}(B_b)\right|$
- **FPR Parity Gap**: $\max_g \text{FPR}_g - \min_g \text{FPR}_g$
- **Equalized Odds Gap**: $\max(\text{FPR Parity Gap},\ \text{TPR Parity Gap})$
- **McNemar's Test**: Focuses solely on discordant pairs $(b, c)$ across identical test items; reports both continuity-corrected $\chi^2$ and exact binomial two-sided $p$-value.

## CLI & Scripts

```bash
# Audit arbitrary text for emails, PAN IDs, Luhn-valid cards, and phones
PYTHONPATH=evalguard/src python3 -m evalguard.cli audit-pii "Card 4532015112830366 email a@b.com"

# Run full local EvalGuard demo (RAG + tool-use + safety + PII + fairness + ECE)
PYTHONPATH=paygraph/src:evalguard/src python3 evalguard/scripts/run_eval_demo.py

# Run local retrieval ablation (BM25 vs. Dense vs. Hybrid RRF vs. CRAG fallback)
PYTHONPATH=paygraph/src:evalguard/src:evalguard python3 evalguard/research/reproduce_rag_ablations.py
```

See [`research/README.md`](./research/README.md) for Self-RAG / CRAG paper citations and full HotpotQA / HaluEval / BFCL reproduction notes.
