"""Serving layer for PayGraph: RiskService, Prometheus metrics, and optional FastAPI app."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

from .agent import RiskCopilotAgent
from .data import TransactionRecord
from .graph_builder import HeteroTransactionGraph
from .router import ParetoModelRouter


@dataclass
class ServiceMetrics:
    """In-memory atomic-style counters exported in Prometheus exposition format."""

    requests_total: int = 0
    decisions_total: dict[str, int] = field(
        default_factory=lambda: {"APPROVE": 0, "REVIEW_HOLD": 0, "ESCALATE_HUMAN": 0}
    )
    latency_ms_sum: float = 0.0

    def observe(self, decision: str, latency_ms: float) -> None:
        self.requests_total += 1
        self.decisions_total[decision] = self.decisions_total.get(decision, 0) + 1
        self.latency_ms_sum += latency_ms

    def to_prometheus_text(self) -> str:
        lines = [
            "# HELP paygraph_requests_total Total risk adjudication requests.",
            "# TYPE paygraph_requests_total counter",
            f"paygraph_requests_total {self.requests_total}",
            "# HELP paygraph_latency_ms_sum Cumulative adjudication latency in milliseconds.",
            "# TYPE paygraph_latency_ms_sum counter",
            f"paygraph_latency_ms_sum {self.latency_ms_sum:.3f}",
            "# HELP paygraph_decisions_total Adjudications grouped by decision outcome.",
            "# TYPE paygraph_decisions_total counter",
        ]
        for decision, count in sorted(self.decisions_total.items()):
            lines.append(f'paygraph_decisions_total{{decision="{decision}"}} {count}')
        return "\n".join(lines) + "\n"


class RiskService:
    """Framework-agnostic service controller backing HTTP endpoints and batch jobs."""

    def __init__(
        self,
        records: list[TransactionRecord],
        graph: HeteroTransactionGraph,
        agent: RiskCopilotAgent,
        router: ParetoModelRouter | None = None,
    ) -> None:
        self._by_id = {r.transaction_id: r for r in records}
        self._graph = graph
        self._agent = agent
        self._router = router or ParetoModelRouter()
        self.metrics = ServiceMetrics()

    def health(self) -> dict[str, object]:
        return {
            "status": "ok",
            "indexed_transactions": len(self._by_id),
            "graph_nodes": len(self._graph.node_types),
        }

    def adjudicate(self, transaction_id: str) -> dict[str, object]:
        if transaction_id not in self._by_id:
            raise KeyError(f"Unknown transaction_id: {transaction_id}")
        rec = self._by_id[transaction_id]
        start = time.perf_counter()
        result = self._router.apply(self._agent.investigate(rec), amount_usd=rec.amount_usd)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        self.metrics.observe(result.decision, elapsed_ms)
        payload = asdict(result)
        payload["service_latency_ms"] = round(elapsed_ms, 3)
        return payload

    def get_subgraph(self, transaction_id: str, max_hops: int = 2) -> dict[str, object]:
        nodes, edges = self._graph.k_hop_subgraph(f"tx:{transaction_id}", max_hops=max_hops)
        return {
            "transaction_id": transaction_id,
            "node_count": len(nodes),
            "edge_count": len(edges),
            "nodes": nodes,
            "edges": [asdict(e) for e in edges[:32]],
        }


def create_fastapi_app(service: RiskService):
    """Create a FastAPI ASGI app wrapping RiskService (requires optional `serving` extra)."""
    try:
        from fastapi import FastAPI, HTTPException
        from fastapi.responses import PlainTextResponse
    except ImportError as exc:
        raise ImportError("Install serving extras with: pip install -e '.[serving]'") from exc

    app = FastAPI(title="PayGraph Risk Copilot API", version="0.1.0")

    @app.get("/health")
    def health() -> dict[str, object]:
        return service.health()

    @app.post("/v1/adjudicate/{transaction_id}")
    def adjudicate(transaction_id: str) -> dict[str, object]:
        try:
            return service.adjudicate(transaction_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/v1/graph/{transaction_id}")
    def graph(transaction_id: str, max_hops: int = 2) -> dict[str, object]:
        return service.get_subgraph(transaction_id, max_hops=min(max(max_hops, 1), 3))

    @app.get("/v1/metrics", response_class=PlainTextResponse)
    def metrics() -> str:
        return service.metrics.to_prometheus_text()

    return app
