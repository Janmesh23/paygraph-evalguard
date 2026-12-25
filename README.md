# paygraph-evalguard

A clean, modular Python monorepo housing two applied AI systems for payments risk, GraphRAG, agentic tool use, evaluation harnesses, and Responsible AI:

1. **[`paygraph/`](./paygraph)** — *Fraud Ring Detection, GraphRAG & Multi-Agent Risk Copilot*
2. **[`evalguard/`](./evalguard)** — *LLM/Agent Evaluation Harness, Responsible AI Suite & Paper Reproductions*

> **Honesty / Status Note**: Core pipelines, schemas, SQL feature queries, LoRA configs, statistical gates, Responsible AI audits, and unit tests run offline right out of the box using deterministic synthetic smoke-test data. **No full-scale benchmark scores are fabricated here** — follow the dataset commands below to run on Kaggle IEEE-CIS, HotpotQA, HaluEval, and BFCL.

---

## Architecture Overview

```mermaid
flowchart LR
    subgraph PayGraph["paygraph/ (Graph AI + Agents)"]
        SQL["SQL Temporal Features\n(feature_pipeline.sql)"] --> KG["Hetero Graph + Exclusivity Weights\n(Neo4j / PyG GraphSAGE)"]
        POL["Policy Docs\n(pgvector HNSW + BM25 RRF)"] --> AG["LangGraph-Style Risk Copilot\n(MCP Tools + SQL Allowlist)"]
        KG --> AG
        AG --> RT["Pareto Model Router\n(LoRA Llama-3.1-8B / GPT-4o / Claude)"]
    end

    subgraph EvalGuard["evalguard/ (Evals + Responsible AI)"]
        DS["Versioned Golden JSONL"] --> RUN["Suite Runner + CI Gates"]
        RUN --> RAI["PII / Luhn, Prompt-Injection ASR,\nFPR Parity, Equalized Odds, ECE"]
        RUN --> STAT["Paired Bootstrap CI,\nMcNemar Test, Cohen's kappa"]
        STAT --> RES["Self-RAG / CRAG /\nReranker Ablations"]
    end
```

---

## Repository Structure

```text
paygraph-evalguard/
├── paygraph/
│   ├── configs/lora_llama31_8b.yaml    # LoRA/QLoRA config for dispute traces
│   ├── data/schema.sql                 # PostgreSQL + pgvector HNSW + GIN FTS schema
│   ├── sql/feature_pipeline.sql        # Leakage-free temporal SQL windows
│   ├── scripts/run_smoke_demo.py       # Offline end-to-end smoke demo
│   └── src/paygraph/                   # data, graph_builder, models, retrieval,
│                                       # schemas, tools, agent, router
├── evalguard/
│   ├── datasets/golden_smoke_v1.jsonl  # Sample golden RAG / tool-use / safety cases
│   ├── research/                       # Self-RAG / CRAG / reranker ablation runner
│   └── src/evalguard/                  # schemas, datasets, metrics, responsible_ai,
│                                       # stats, judge, runner
├── tests/                              # Stdlib unittest suites (also pytest-compatible)
├── docker-compose.yml                  # pgvector (pg16) + Neo4j 5 Community
└── .github/workflows/ci.yml            # Unit tests + smoke demo CI workflow
```

---

## Quickstart (Zero Heavy Downloads)

Requires Python 3.11+:

```bash
# 1. Run all unit tests (PayGraph + EvalGuard)
PYTHONPATH=paygraph/src:evalguard/src python3 -m unittest discover -s tests -v

# 2. Run the PayGraph offline smoke demo (synthetic transactions)
PYTHONPATH=paygraph/src python3 paygraph/scripts/run_smoke_demo.py
```

---

## Full Stack Setup (Optional)

### Local Postgres (`pgvector`) + Neo4j
```bash
cp .env.example .env
docker compose up -d
```

### Install Full ML / Graph / Eval Dependencies
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[graph,ml,agents,eval,dev]"
pytest -v
```

### Plug In Public Benchmark Datasets
- **PayGraph (`IEEE-CIS Fraud Detection`)**: Download `train_transaction.csv` from Kaggle into `data/raw/` (gitignored) and load with `paygraph.data.load_ieee_cis_csv("data/raw/train_transaction.csv")`. Apply strict temporal splits (`paygraph/sql/feature_pipeline.sql`) and evaluate PR-AUC & Recall@1%FPR.
- **EvalGuard (`HotpotQA`, `HaluEval`, `BFCL`)**: Convert subsets into the versioned JSONL schema shown in `evalguard/datasets/golden_smoke_v1.jsonl` and run `evalguard.runner.run_eval_suite(...)`.
- **Ablations**: See [`evalguard/research/README.md`](./evalguard/research/README.md) for Self-RAG, CRAG, and cross-encoder reranking reproduction notes.

---

## License

MIT © 2026 Janmesh Shewale
