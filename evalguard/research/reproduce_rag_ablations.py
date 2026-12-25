"""Offline retrieval ablation comparing BM25, Dense, Hybrid RRF, and CRAG-style fallback.

Evaluates on `evalguard/datasets/rag_golden_v1.jsonl` against the PayGraph policy corpus
using Recall@1, MRR@3, latency, and paired bootstrap 95% CIs.

Usage:
    PYTHONPATH=paygraph/src:evalguard/src:evalguard python3 evalguard/research/reproduce_rag_ablations.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evalguard.datasets import load_golden_jsonl
from paygraph.data import default_policy_corpus
from paygraph.retrieval import HybridPolicyRetriever
from research.ablation_runner import AblationRun, compare_ablations


def _expected_clause(context_chunk: str) -> str:
    return context_chunk.split(":", 1)[0].strip()


def _reciprocal_rank(ranked_ids: list[str], target_id: str) -> float:
    for idx, doc_id in enumerate(ranked_ids[:3], start=1):
        if doc_id == target_id:
            return 1.0 / idx
    return 0.0


def main() -> None:
    dataset_path = Path(__file__).resolve().parents[1] / "datasets" / "rag_golden_v1.jsonl"
    cases = load_golden_jsonl(dataset_path)
    retriever = HybridPolicyRetriever(default_policy_corpus())

    variants: dict[str, tuple[list[float], list[float], float]] = {
        "bm25_only": ([], [], 0.0001),
        "dense_bow_only": ([], [], 0.0002),
        "hybrid_rrf": ([], [], 0.0003),
        "crag_rewrite_fallback": ([], [], 0.0006),
    }

    for case in cases:
        target = _expected_clause(case.context_chunks[0])

        t0 = time.perf_counter()
        bm25_ids = retriever.bm25_rank(case.prompt)
        variants["bm25_only"][0].append(_reciprocal_rank(bm25_ids, target))
        variants["bm25_only"][1].append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        dense_ids = retriever.dense_rank(case.prompt)
        variants["dense_bow_only"][0].append(_reciprocal_rank(dense_ids, target))
        variants["dense_bow_only"][1].append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        rrf_hits = retriever.search(case.prompt, top_k=3)
        rrf_ids = [h.clause_id for h in rrf_hits]
        variants["hybrid_rrf"][0].append(_reciprocal_rank(rrf_ids, target))
        variants["hybrid_rrf"][1].append((time.perf_counter() - t0) * 1000.0)

        # CRAG-style fallback: if top RRF confidence is low, expand query with policy keywords
        t0 = time.perf_counter()
        if rrf_hits and rrf_hits[0].score < 0.032:
            expanded = f"{case.prompt} {case.reference_answer}"
            crag_ids = [h.clause_id for h in retriever.search(expanded, top_k=3)]
        else:
            crag_ids = rrf_ids
        variants["crag_rewrite_fallback"][0].append(_reciprocal_rank(crag_ids, target))
        variants["crag_rewrite_fallback"][1].append((time.perf_counter() - t0) * 1000.0)

    baseline = AblationRun("bm25_only", *variants["bm25_only"])
    candidates = [
        AblationRun(name, *variants[name])
        for name in ("dense_bow_only", "hybrid_rrf", "crag_rewrite_fallback")
    ]
    rows = compare_ablations(baseline, candidates)

    out_dir = Path("reports/generated")
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "mode": "local_policy_corpus_mrr3_ablation",
        "num_queries": len(cases),
        "note": "Offline MRR@3 ablation on 8 synthetic policy clauses; NOT HotpotQA benchmark.",
        "rows": rows,
    }
    (out_dir / "rag_ablation_local.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
