"""Runnable offline smoke demo for PayGraph using synthetic transactions.

Usage:
    PYTHONPATH=paygraph/src python3 paygraph/scripts/run_smoke_demo.py
"""

from __future__ import annotations

import json

from paygraph.agent import RiskCopilotAgent
from paygraph.data import default_policy_corpus, generate_synthetic_transactions, temporal_split
from paygraph.graph_builder import build_transaction_graph
from paygraph.models import average_precision_score_simple, recall_at_fpr, score_batch
from paygraph.retrieval import HybridPolicyRetriever
from paygraph.router import ParetoModelRouter
from paygraph.tools import RiskToolRegistry


def main() -> None:
    records = generate_synthetic_transactions(count=240, seed=42, fraud_ring_size=6)
    _, _, test_rows = temporal_split(records)

    graph = build_transaction_graph(records)
    retriever = HybridPolicyRetriever(default_policy_corpus())
    registry = RiskToolRegistry(records, graph, retriever)
    agent = RiskCopilotAgent(tools=registry)
    router = ParetoModelRouter()

    y_true = [r.is_fraud for r in test_rows]
    y_scores = score_batch(test_rows, graph)
    pr_auc = average_precision_score_simple(y_true, y_scores)
    rec_1pct = recall_at_fpr(y_true, y_scores, max_fpr=0.01)

    sample_fraud = next(r for r in records if r.is_fraud == 1)
    adjudication = router.apply(agent.investigate(sample_fraud), amount_usd=sample_fraud.amount_usd)

    print(
        json.dumps(
            {
                "mode": "synthetic_smoke_test",
                "note": "NOT an IEEE-CIS benchmark; run on Kaggle IEEE-CIS CSV for real metrics.",
                "test_rows": len(test_rows),
                "fraud_positives_in_test": sum(y_true),
                "smoke_pr_auc": pr_auc,
                "smoke_recall_at_1pct_fpr": rec_1pct,
                "sample_adjudication": {
                    "transaction_id": adjudication.transaction_id,
                    "risk_score": adjudication.risk_score,
                    "risk_tier": adjudication.risk_tier,
                    "decision": adjudication.decision,
                    "model_used": adjudication.model_used,
                    "cited_policy_clauses": adjudication.cited_policy_clauses,
                    "rationale": adjudication.plain_language_rationale,
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
