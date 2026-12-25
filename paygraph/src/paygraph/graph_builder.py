"""Heterogeneous transaction knowledge graph builder with super-node protection."""

from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Iterable

from .data import TransactionRecord


@dataclass(frozen=True)
class GraphEdge:
    src: str
    dst: str
    relation: str
    weight: float
    timestamp_iso: str


@dataclass
class HeteroTransactionGraph:
    """In-memory heterogeneous graph mirroring the Neo4j / PyG schema."""

    adjacency: dict[str, list[GraphEdge]] = field(default_factory=lambda: defaultdict(list))
    node_types: dict[str, str] = field(default_factory=dict)
    node_degrees: dict[str, int] = field(default_factory=lambda: defaultdict(int))

    def add_edge(self, src: str, src_type: str, dst: str, dst_type: str, relation: str, ts_iso: str) -> None:
        self.node_types[src] = src_type
        self.node_types[dst] = dst_type
        self.adjacency[src].append(GraphEdge(src, dst, relation, 1.0, ts_iso))
        self.adjacency[dst].append(GraphEdge(dst, src, f"REV_{relation}", 1.0, ts_iso))
        self.node_degrees[src] += 1
        self.node_degrees[dst] += 1

    def apply_exclusivity_weights(self) -> None:
        """Down-weight super-nodes (e.g., carrier NAT IPs) via inverse log degree."""
        for node, edges in self.adjacency.items():
            updated: list[GraphEdge] = []
            for edge in edges:
                dst_deg = max(self.node_degrees.get(edge.dst, 1), 1)
                weight = round(1.0 / math.log1p(dst_deg + 1), 4)
                updated.append(GraphEdge(edge.src, edge.dst, edge.relation, weight, edge.timestamp_iso))
            self.adjacency[node] = updated

    def k_hop_subgraph(
        self,
        seed_node: str,
        max_hops: int = 2,
        max_neighbors_per_node: int = 12,
    ) -> tuple[list[str], list[GraphEdge]]:
        """Bounded BFS expansion preventing super-node latency explosions."""
        if seed_node not in self.node_types:
            return [], []

        visited = {seed_node}
        collected_edges: list[GraphEdge] = []
        queue: deque[tuple[str, int]] = deque([(seed_node, 0)])

        while queue:
            current, depth = queue.popleft()
            if depth >= max_hops:
                continue
            neighbors = sorted(
                self.adjacency.get(current, []),
                key=lambda e: (e.weight, e.timestamp_iso),
                reverse=True,
            )[:max_neighbors_per_node]
            for edge in neighbors:
                collected_edges.append(edge)
                if edge.dst not in visited:
                    visited.add(edge.dst)
                    queue.append((edge.dst, depth + 1))

        return sorted(visited), collected_edges

    def shared_entity_stats(self, device_id: str) -> dict[str, int]:
        """Count distinct linked cards, consumers, and merchants around a device."""
        key = f"device:{device_id}"
        tx_nodes = [e.dst for e in self.adjacency.get(key, []) if e.dst.startswith("tx:")]
        cards, consumers, merchants = set(), set(), set()
        for tx_node in tx_nodes:
            for edge in self.adjacency.get(tx_node, []):
                if edge.dst.startswith("card:"):
                    cards.add(edge.dst)
                elif edge.dst.startswith("consumer:"):
                    consumers.add(edge.dst)
                elif edge.dst.startswith("merchant:"):
                    merchants.add(edge.dst)
        return {
            "linked_transactions": len(tx_nodes),
            "distinct_cards": len(cards),
            "distinct_consumers": len(consumers),
            "distinct_merchants": len(merchants),
        }

    def to_cypher_statements(self, limit: int = 100) -> list[str]:
        """Generate parameterized-style Cypher MERGE statements for Neo4j seeding."""
        stmts: list[str] = []
        seen = 0
        for src, edges in self.adjacency.items():
            for edge in edges:
                if edge.relation.startswith("REV_"):
                    continue
                if seen >= limit:
                    return stmts
                src_label = self.node_types[edge.src].capitalize()
                dst_label = self.node_types[edge.dst].capitalize()
                stmts.append(
                    f"MERGE (a:{src_label} {{id: '{edge.src}'}}) "
                    f"MERGE (b:{dst_label} {{id: '{edge.dst}'}}) "
                    f"MERGE (a)-[:{edge.relation} {{weight: {edge.weight}, ts: '{edge.timestamp_iso}'}}]->(b);"
                )
                seen += 1
        return stmts


def build_transaction_graph(records: Iterable[TransactionRecord]) -> HeteroTransactionGraph:
    """Construct a consumer-merchant-device-card-IP heterogeneous graph."""
    graph = HeteroTransactionGraph()
    for rec in records:
        tx_key = f"tx:{rec.transaction_id}"
        ts_iso = rec.transaction_ts.isoformat()
        graph.add_edge(tx_key, "transaction", f"consumer:{rec.consumer_id}", "consumer", "INITIATED_BY", ts_iso)
        graph.add_edge(tx_key, "transaction", f"merchant:{rec.merchant_id}", "merchant", "PAID_TO", ts_iso)
        graph.add_edge(tx_key, "transaction", f"card:{rec.card_id}", "card", "USED_CARD", ts_iso)
        graph.add_edge(tx_key, "transaction", f"device:{rec.device_id}", "device", "FROM_DEVICE", ts_iso)
        graph.add_edge(tx_key, "transaction", f"ip:{rec.ip_hash}", "ip", "FROM_IP", ts_iso)
    graph.apply_exclusivity_weights()
    return graph
