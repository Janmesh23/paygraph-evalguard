"""MCP-style tool registry with parameterized read-only SQL allowlist guards."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Callable

from .data import TransactionRecord
from .graph_builder import HeteroTransactionGraph
from .models import heuristic_graph_risk_score
from .retrieval import HybridPolicyRetriever, retrieve_graph_context

ALLOWED_SQL_QUERIES = {
    "consumer_velocity_24h",
    "device_shared_cards_24h",
    "merchant_volume_24h",
}

UNSAFE_SQL_RE = re.compile(r"\b(DROP|DELETE|UPDATE|INSERT|ALTER|TRUNCATE|UNION|EXEC)\b|;|--", re.I)


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    handler: Callable[..., dict[str, object]]


class RiskToolRegistry:
    """Decoupled MCP-style tool registry allowing live or mock tool execution."""

    def __init__(
        self,
        records: list[TransactionRecord],
        graph: HeteroTransactionGraph,
        retriever: HybridPolicyRetriever,
    ) -> None:
        self._by_tx_id = {r.transaction_id: r for r in records}
        self._records = records
        self._graph = graph
        self._retriever = retriever
        self._tools: dict[str, ToolDefinition] = {
            "sql_velocity_lookup": ToolDefinition(
                name="sql_velocity_lookup",
                description="Execute an allowlisted parameterized read-only velocity query.",
                handler=self.sql_velocity_lookup,
            ),
            "graph_2hop_subgraph": ToolDefinition(
                name="graph_2hop_subgraph",
                description="Fetch a bounded 2-hop heterogeneous subgraph around a transaction.",
                handler=self.graph_2hop_subgraph,
            ),
            "policy_hybrid_search": ToolDefinition(
                name="policy_hybrid_search",
                description="Search risk and chargeback policies via BM25 + dense RRF.",
                handler=self.policy_hybrid_search,
            ),
            "score_transaction_risk": ToolDefinition(
                name="score_transaction_risk",
                description="Score transaction fraud-ring and seller risk probability.",
                handler=self.score_transaction_risk,
            ),
        }

    def list_tools(self) -> list[str]:
        return sorted(self._tools)

    def invoke(self, tool_name: str, **kwargs: object) -> tuple[dict[str, object], float]:
        if tool_name not in self._tools:
            raise KeyError(f"Unknown tool: {tool_name}")
        start = time.perf_counter()
        result = self._tools[tool_name].handler(**kwargs)
        latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
        return result, latency_ms

    def sql_velocity_lookup(
        self,
        query_name: str,
        entity_id: str,
        raw_sql: str | None = None,
    ) -> dict[str, object]:
        """Allowlist-gated lookup preventing LLM-initiated SQL injection."""
        if raw_sql and UNSAFE_SQL_RE.search(raw_sql):
            raise ValueError("Rejected unsafe raw SQL payload.")
        if query_name not in ALLOWED_SQL_QUERIES:
            raise ValueError(f"Query '{query_name}' is not in the read-only allowlist.")

        if query_name == "device_shared_cards_24h":
            stats = self._graph.shared_entity_stats(entity_id)
            return {"query": query_name, "entity_id": entity_id, **stats}
        if query_name == "consumer_velocity_24h":
            hits = [r for r in self._records if r.consumer_id == entity_id]
            return {
                "query": query_name,
                "entity_id": entity_id,
                "txn_count": len(hits),
                "total_amount_usd": round(sum(r.amount_usd for r in hits), 2),
            }
        hits = [r for r in self._records if r.merchant_id == entity_id]
        return {
            "query": query_name,
            "entity_id": entity_id,
            "txn_count": len(hits),
            "total_amount_usd": round(sum(r.amount_usd for r in hits), 2),
        }

    def graph_2hop_subgraph(self, transaction_id: str, max_hops: int = 2) -> dict[str, object]:
        nodes, context = retrieve_graph_context(self._graph, f"tx:{transaction_id}", max_hops=max_hops)
        return {"transaction_id": transaction_id, "nodes": nodes, "context": context}

    def policy_hybrid_search(self, query: str, top_k: int = 2) -> dict[str, object]:
        hits = self._retriever.search(query, top_k=top_k)
        return {
            "query": query,
            "hits": [
                {"clause_id": h.clause_id, "title": h.title, "category": h.category, "score": h.score}
                for h in hits
            ],
        }

    def score_transaction_risk(self, transaction_id: str) -> dict[str, object]:
        rec = self._by_tx_id[transaction_id]
        score = heuristic_graph_risk_score(rec, self._graph)
        confidence = round(min(0.98, 0.55 + abs(score - 0.5) * 0.9), 4)
        return {"transaction_id": transaction_id, "risk_score": score, "confidence": confidence}
