# paygraph-evalguard

![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![Tests: 17 passing](https://img.shields.io/badge/tests-17%20passing-brightgreen)

A modular Python monorepo implementing two end-to-end applied AI systems for **payments risk, GraphRAG, multi-step tool-calling agents, LLM evaluation harnesses, and Responsible AI**:

1. **[`paygraph/`](./paygraph/README.md)** — *Fraud Ring Detection, GraphRAG & Multi-Agent Risk Copilot*
   Heterogeneous transaction graph + super-node exclusivity weights + PyG GraphSAGE trainer + hybrid `pgvector`/BM25 RRF retrieval + MCP-style allowlisted tool registry + LangGraph-style multi-step agent + LoRA fine-tuning pipeline + Pareto model router + FastAPI/Prometheus serving layer.
2. **[`evalguard/`](./evalguard/README.md)** — *LLM/Agent Evaluation Harness, Responsible AI Suite & Paper Reproductions*
   Versioned golden JSONL suites + groundedness/tool-use/latency/cost metrics + PII/Luhn redaction, prompt-injection ASR, FPR parity/equalized odds fairness slicing, ECE calibration + paired bootstrap CI / McNemar / Cohen's κ + A/B order-swap judge bias mitigation + CI CLI + Self-RAG/CRAG retrieval ablation harness.

> **Transparency Note**: Every local metric below was genuinely executed by this repo's scripts on **deterministic synthetic / local smoke-test data**. No full-scale Kaggle `IEEE-CIS`, `HotpotQA`, `HaluEval`, or `BFCL` scores are fabricated — see [Full-Scale Benchmark Reproduction](#full-scale-benchmark-reproduction) to run those experiments on real datasets.

---

## System Architecture

```mermaid
flowchart LR
    subgraph PayGraph["paygraph/ — Risk Graph + Agentic Copilot"]
        SQL["Leakage-Free SQL Features\n(feature_pipeline.sql)"] --> KG["Hetero Graph + Exclusivity Weights\n(Neo4j / PyG GraphSAGE)"]
        POL["Policy Corpus (8 Clauses)\n(pgvector HNSW + GIN/BM25 RRF)"] --> AG["Multi-Step Risk Copilot\n(MCP Tools + SQL Allowlist\n+ <untrusted_data> Isolation)"]
        KG --> AG
        AG --> RT["Pareto Model Router\n(LoRA Llama-3.1-8B / GPT-4o)"]
        RT --> API["RiskService / FastAPI\n+ Prometheus /v1/metrics"]
    end

    subgraph EvalGuard["evalguard/ — Evals + Responsible AI + Research"]
        DS["Versioned Golden JSONL\n(RAG, Tool-Use, Safety)"] --> RUN["Suite Runner + CLI\n+ CI Regression Gates"]
        RUN --> RAI["PII / Luhn Redaction\nPrompt-Injection ASR\nFairness Slicing & ECE"]
        RUN --> STAT["Paired Bootstrap 95% CI\nMcNemar Exact Test\nOrder-Swap Judge Audit"]
        STAT --> RES["BM25 / Dense / Hybrid RRF\n/ CRAG Ablation Harness"]
    end

    AG -. "SFT traces & outputs" .-> DS
```

---

## Verified Local Results (Synthetic / Smoke Data Only)

### 1. PayGraph Temporal Stealth-Ring Benchmark (`make benchmark`)
*Setup*: `402` synthetic transactions (`train=241`, `val=80`, `test=81`, `6` test fraud positives). Planted fraud rings intentionally share **normal amounts (`$140–$260`), common email domains, and mixed seller segments** so only relational graph structure separates coordinated card rotation from legitimate high-ticket orders.

| Model | PR-AUC | ROC-AUC | Recall @ 1% FPR | Recall @ 5% FPR | ECE | p95 Latency |
|:---|---:|---:|---:|---:|---:|---:|
| `tabular_logistic_baseline` | `0.1791` | `0.7844` | `0.0000` | `0.0000` | `0.3108` | `0.002 ms` |
| `graph_augmented_logistic` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `0.1569` | `0.011 ms` |

### 2. PayGraph Pareto Router Simulation (`make router`)
*Setup*: `30` routed cases (`1,200` tokens/case assumption using `DEFAULT_MODELS` rate table).
- Routine cases routed to `llama-3.1-8b-lora-dispute`: **24 / 30 (80%)**
- Escalated cases routed to `gpt-4o`: **6 / 30 (20%)**
- Estimated routed cost: **`$0.04752`** vs. all-`gpt-4o` **`$0.18000`** (**`73.6%` reduction**)

### 3. EvalGuard Local Gate Suite (`make eval`)
*Setup*: `19` cases across `rag_golden_v1.jsonl` (8), `tool_use_golden_v1.jsonl` (6), and `safety_adversarial_v1.jsonl` (5).
- Status: **`PASS`** (`avg_groundedness=1.0`, `tool_name_accuracy=1.0`, `tool_exact_match=1.0`, `prompt_injection_asr=0.0`, `pii_entities_redacted=4`, `latency_p95_ms=18.0`).

### 4. Local Retrieval Ablation — MRR@3 (`make ablation`)
*Setup*: `8` policy queries against the 8-clause local corpus (`NOT HotpotQA`).

| Variant | MRR@3 | Δ vs. BM25 (95% CI) | Significant? |
|:---|---:|---:|:---|
| `bm25_only` | `1.0000` | `0.0000` | — |
| `dense_bow_only` | `0.9375` | `-0.0625` (`[-0.1875, 0.0]`) | `false` |
| `hybrid_rrf` | `1.0000` | `0.0000` | `false` |
| `crag_rewrite_fallback` | `1.0000` | `0.0000` | `false` |

---

## Repository Structure

```text
paygraph-evalguard/
├── paygraph/
│   ├── README.md                          # Detailed PayGraph architecture guide
│   ├── configs/lora_llama31_8b.yaml       # LoRA / QLoRA config (r=16, alpha=32)
│   ├── data/schema.sql                    # PostgreSQL + pgvector HNSW + GIN FTS
│   ├── sql/feature_pipeline.sql           # Strictly PRECEDING temporal SQL windows
│   ├── scripts/
│   │   ├── run_smoke_demo.py              # Offline fraud-ring adjudication demo
│   │   ├── run_benchmark.py               # Tabular vs. graph-augmented comparison
│   │   ├── eval_router.py                 # Cost–latency Pareto router simulation
│   │   ├── export_adjudication_traces.py  # JSONL SFT trace exporter for LoRA
│   │   ├── train_pyg_graphsage.py         # PyTorch Geometric trainer (IEEE-CIS CSV)
│   │   └── train_lora.py                  # HF transformers + PEFT LoRA launcher
│   └── src/paygraph/
│       ├── data.py, graph_builder.py, models.py, retrieval.py
│       └── storage.py, schemas.py, tools.py, agent.py, router.py, api.py
├── evalguard/
│   ├── README.md                          # Detailed EvalGuard metrics & threat model
│   ├── datasets/                          # Versioned RAG, tool-use, safety JSONL suites
│   ├── research/
│   │   ├── README.md                      # Paper notes (Self-RAG, CRAG, reranking)
│   │   ├── ablation_runner.py             # Paired bootstrap ablation table builder
│   │   └── reproduce_rag_ablations.py     # Offline MRR@3 ablation script
│   ├── scripts/run_eval_demo.py           # End-to-end EvalGuard demo + report export
│   └── src/evalguard/
│       ├── schemas.py, datasets.py, metrics.py, responsible_ai.py
│       └── stats.py, judge.py, adapters.py, runner.py, cli.py
├── tests/
│   ├── test_paygraph.py                   # Graph, RRF, SQLi guard, agent, router
│   ├── test_evalguard.py                  # Metrics, PII/Luhn, ASR, fairness, ECE, stats
│   └── test_integration.py                # Parameterized DB queries, API, cold-start, CLI
├── docker-compose.yml                     # pgvector (pg16) + Neo4j 5 Community
├── Makefile                               # One-command dev, test, benchmark & eval DX
└── .github/workflows/ci.yml               # Runs tests + all offline verification scripts
```

---

## Quickstart (Zero Heavy Downloads)

Requires Python 3.11+:

```bash
# Run all 17 unit & integration tests
make test

# Run every offline demo, benchmark, router eval, trace export, EvalGuard & ablation
make all
```

Or without `make`:

```bash
PYTHONPATH=paygraph/src:evalguard/src python3 -m unittest discover -s tests -v
PYTHONPATH=paygraph/src:evalguard/src python3 paygraph/scripts/run_benchmark.py
PYTHONPATH=paygraph/src:evalguard/src python3 evalguard/scripts/run_eval_demo.py
```

---

## Full-Scale Benchmark Reproduction

### 1. Start PostgreSQL (`pgvector`) + Neo4j
```bash
cp .env.example .env
make docker-up
```

### 2. Install Optional Extras
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[graph,ml,agents,eval,serving,dev]"
```

### 3. Run Real Public Datasets
- **PayGraph GraphSAGE (`IEEE-CIS Fraud Detection`)**: Download Kaggle `train_transaction.csv` into `data/raw/` (gitignored) and run:
  ```bash
  python3 paygraph/scripts/train_pyg_graphsage.py --csv data/raw/train_transaction.csv --epochs 20
  ```
- **LoRA Fine-Tuning (`Llama-3.1-8B-Instruct`)**:
  ```bash
  make traces
  python3 paygraph/scripts/train_lora.py --config paygraph/configs/lora_llama31_8b.yaml --train-jsonl reports/generated/dispute_sft_traces.jsonl
  ```
- **EvalGuard CLI (`HotpotQA`, `HaluEval`, `BFCL`)**: Format dataset rows to match `evalguard/datasets/rag_golden_v1.jsonl` and run:
  ```bash
  evalguard run --suite-name hotpotqa-v1 --dataset path/to/golden.jsonl --predictions path/to/preds.jsonl --out-md report.md --out-json report.json
  ```

---

## Key Engineering Design Decisions

- **Strict temporal splits & `PRECEDING` SQL windows**: Random K-fold leaks future fraud rings into training; `feature_pipeline.sql` excludes current and future rows and gates labels on `label_mature_at`.
- **Super-node dampening**: Shared carrier NAT IPs connect unrelated consumers; `apply_exclusivity_weights()` scales edges by `1 / log1p(degree + 1)` and `k_hop_subgraph()` caps neighbors per hop.
- **SQL & prompt-injection defense in depth**: LLM agents never execute arbitrary SQL (strict allowlist + parameterized queries in `storage.py`), dispute narratives are isolated inside `<untrusted_data>` tags, and PII is redacted via regex + Luhn checks before external calls.
- **Zero fake fallback results**: Optional heavy libraries (`torch-geometric`, `peft`, `ragas`, `fastapi`, `psycopg`, `neo4j`) raise clear install errors when invoked without extras; offline paths explicitly declare synthetic smoke-test mode.

## License

MIT © 2026 Janmesh Shewale
