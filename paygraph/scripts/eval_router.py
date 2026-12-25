"""Simulate Pareto model routing cost and latency across a batch of risk cases.

Usage:
    PYTHONPATH=paygraph/src python3 paygraph/scripts/eval_router.py
"""

from __future__ import annotations

import json
from collections import Counter

from paygraph.agent import RiskCopilotAgent
from paygraph.data import default_policy_corpus, generate_synthetic_transactions
from paygraph.graph_builder import build_transaction_graph
from paygraph.retrieval import HybridPolicyRetriever
from paygraph.router import DEFAULT_MODELS, ParetoModelRouter
from paygraph.tools import RiskToolRegistry


def main() -> None:
    records = generate_synthetic_transactions(count=180, seed=42, fraud_ring_size=8)
    graph = build_transaction_graph(records)
    retriever = HybridPolicyRetriever(default_policy_corpus())
    agent = RiskCopilotAgent(tools=RiskToolRegistry(records, graph, retriever))
    router = ParetoModelRouter()

    model_counts: Counter[str] = Counter()
    routed_cost = 0.0
    all_frontier_cost = 0.0
    frontier = DEFAULT_MODELS["frontier_primary"]
    spec_by_name = {m.name: m for m in DEFAULT_MODELS.values()}

    # Sample background + all fraud ring records
    sample = records[-30:] + [r for r in records if r.is_fraud == 1]
    seen: set[str] = set()
    unique_sample = [r for r in sample if not (r.transaction_id in seen or seen.add(r.transaction_id))]

    for rec in unique_sample:
        adj = router.apply(agent.investigate(rec), amount_usd=rec.amount_usd)
        spec = spec_by_name[adj.model_used]
        model_counts[adj.model_used] += 1
        routed_cost += router.estimate_case_cost_usd(spec, tokens_used=1200)
        all_frontier_cost += router.estimate_case_cost_usd(frontier, tokens_used=1200)

    savings_pct = ((all_frontier_cost - routed_cost) / max(all_frontier_cost, 1e-9)) * 100.0
    print(
        json.dumps(
            {
                "mode": "synthetic_router_simulation",
                "cases_routed": len(unique_sample),
                "model_distribution": dict(model_counts),
                "estimated_routed_cost_usd": round(routed_cost, 5),
                "estimated_all_gpt4o_cost_usd": round(all_frontier_cost, 5),
                "estimated_cost_savings_pct": round(savings_pct, 2),
                "assumption": "1,200 tokens/case at DEFAULT_MODELS rate table.",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
