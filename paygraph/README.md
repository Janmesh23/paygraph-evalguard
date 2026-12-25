# PayGraph — Fraud Ring Detection, GraphRAG & Multi-Agent Risk Copilot

PayGraph pairs **heterogeneous graph intelligence** (consumer–merchant–device–card–IP) with **hybrid GraphRAG policy retrieval** and a **multi-step tool-calling risk copilot** wrapped behind a **cost–latency–accuracy Pareto model router**.

## Why Graphs + GraphRAG?

1. **Tabular blind spot**: Single-row classifiers score transactions independently. Coordinated fraud rings rotate cards and accounts on shared devices while keeping normal amounts (`$140–$260`) and common email domains.
2. **Vanilla RAG blind spot**: Chunked policy PDFs cannot answer relational questions such as *"How many distinct cards touched this device in the last 24h, and which reserve clause applies?"*
3. **Production guardrails**: Every non-`APPROVE` decision must cite bounded graph node IDs and policy clause IDs, pass schema validation, isolate untrusted dispute text inside `<untrusted_data>` tags, and escalate high-dollar (`>= $1,000`) or low-confidence (`< 0.75`) cases to human analysts.

## Module Map

| File | Responsibility |
|:---|:---|
| `src/paygraph/data.py` | Transaction/policy schemas, synthetic stealth-ring generator, 8-clause policy corpus, strict `temporal_split`, and Kaggle `load_ieee_cis_csv` loader. |
| `src/paygraph/graph_builder.py` | Heterogeneous graph builder, inverse-log-degree super-node exclusivity weights (`1 / log1p(deg + 1)`), bounded `k_hop_subgraph` BFS, and Neo4j Cypher `MERGE` exporter. |
| `src/paygraph/models.py` | Exact pure-Python `PR-AUC`, `ROC-AUC`, `Recall@k%FPR`, tabular vs. graph feature extractors with degree-0 cold-start fallback, L2 class-weighted `LogisticRiskModel`, and optional PyTorch Geometric `GraphSAGERiskModel`. |
| `src/paygraph/retrieval.py` | Pure-Python BM25 + dense cosine similarity fused via Reciprocal Rank Fusion (`k=60`) and compact 2-hop subgraph serializer. |
| `src/paygraph/storage.py` | Parameterized `PostgresPolicyStore` (`pgvector` HNSW + GIN `ts_rank_cd` RRF SQL) and `Neo4jGraphStore` (recency-filtered bounded 2-hop Cypher). Never interpolates untrusted strings. |
| `src/paygraph/schemas.py` | `RiskAdjudication` & `ToolCallTrace` contracts validating bounds, non-empty plain-language rationales, and mandatory citations. |
| `src/paygraph/tools.py` | MCP-style `RiskToolRegistry` exposing `sql_velocity_lookup` (allowlisted, injection-blocking), `graph_2hop_subgraph`, `policy_hybrid_search`, and `score_transaction_risk`. |
| `src/paygraph/agent.py` | Deterministic multi-step orchestrator (`max_steps=6`) mirroring the LangGraph state machine with `<untrusted_data>` prompt-injection boundary escaping. |
| `src/paygraph/router.py` | `ParetoModelRouter` sending routine high-confidence cases to self-hosted LoRA `Llama-3.1-8B` and escalating hard/high-dollar cases to `gpt-4o`. |
| `src/paygraph/api.py` | Framework-agnostic `RiskService`, Prometheus `/v1/metrics` text exporter, and optional FastAPI ASGI factory (`create_fastapi_app`). |

## Scripts & Pipelines

| Script | What It Does |
|:---|:---|
| `scripts/run_smoke_demo.py` | End-to-end offline synthetic fraud-ring adjudication demo. |
| `scripts/run_benchmark.py` | Temporal split comparison: tabular-only vs. graph-augmented logistic model on stealth fraud rings (`reports/generated/paygraph_benchmark.json`). |
| `scripts/eval_router.py` | Simulates traffic split and estimated cost savings of `ParetoModelRouter` vs. all-`gpt-4o`. |
| `scripts/export_adjudication_traces.py` | Writes structured JSONL SFT traces (`reports/generated/dispute_sft_traces.jsonl`) for LoRA fine-tuning. |
| `scripts/train_pyg_graphsage.py` | Trains a 2-layer PyTorch Geometric GraphSAGE model on Kaggle IEEE-CIS `train_transaction.csv` with strict temporal splitting and class-weighted BCE loss. |
| `scripts/train_lora.py` | Launches `transformers` + `peft` LoRA fine-tuning using `configs/lora_llama31_8b.yaml`. |

## Database Schemas

- `data/schema.sql`: PostgreSQL + `pgvector` HNSW index (`m=16, ef_construction=64`), GIN `tsvector` index, and chargeback maturity guard (`label_mature_at`).
- `sql/feature_pipeline.sql`: Strictly `PRECEDING` rolling 1h/24h velocity windows preventing look-ahead leakage and defining `train` / `val` / `test` temporal cutoffs.
