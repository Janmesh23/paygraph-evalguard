"""Risk scoring models, PR-AUC evaluation, and optional PyTorch Geometric GraphSAGE."""

from __future__ import annotations

import math
from typing import Iterable

from .data import TransactionRecord
from .graph_builder import HeteroTransactionGraph


def average_precision_score_simple(y_true: list[int], y_scores: list[float]) -> float:
    """Exact PR-AUC (average precision) computed in pure Python for CI portability."""
    if not y_true or len(y_true) != len(y_scores):
        raise ValueError("y_true and y_scores must be non-empty and equal length.")
    positives = sum(y_true)
    if positives == 0:
        return 0.0

    paired = sorted(zip(y_scores, y_true), key=lambda pair: pair[0], reverse=True)
    tp = 0
    fp = 0
    ap = 0.0
    for _, label in paired:
        if label == 1:
            tp += 1
            ap += tp / (tp + fp)
        else:
            fp += 1
    return round(ap / positives, 6)


def recall_at_fpr(y_true: list[int], y_scores: list[float], max_fpr: float = 0.01) -> float:
    """Compute maximum recall achievable at or below a target false-positive rate."""
    negatives = sum(1 for y in y_true if y == 0)
    positives = sum(y_true)
    if positives == 0 or negatives == 0:
        return 0.0

    max_fp = max(1, int(math.floor(negatives * max_fpr)))
    paired = sorted(zip(y_scores, y_true), key=lambda pair: pair[0], reverse=True)
    tp = 0
    fp = 0
    best_recall = 0.0
    for _, label in paired:
        if label == 1:
            tp += 1
        else:
            fp += 1
        if fp <= max_fp:
            best_recall = max(best_recall, tp / positives)
    return round(best_recall, 6)


def heuristic_graph_risk_score(
    record: TransactionRecord,
    graph: HeteroTransactionGraph,
) -> float:
    """Fast inductive risk proxy combining transaction amount and shared-device fanout.

    Used in lightweight local smoke tests and as a cold-start fallback when PyG
    weights are not loaded.
    """
    stats = graph.shared_entity_stats(record.device_id)
    card_fanout = stats["distinct_cards"]
    txn_fanout = stats["linked_transactions"]

    logit = -3.2
    logit += 0.9 * max(0, card_fanout - 2)
    logit += 0.25 * max(0, txn_fanout - 2)
    logit += 0.0022 * max(0.0, record.amount_usd - 200.0)
    if record.segment_bucket == "new_seller":
        logit += 0.65
    if record.email_domain == "proton.me":
        logit += 0.35

    score = 1.0 / (1.0 + math.exp(-logit))
    return round(score, 4)


def score_batch(
    records: Iterable[TransactionRecord],
    graph: HeteroTransactionGraph,
) -> list[float]:
    return [heuristic_graph_risk_score(rec, graph) for rec in records]


def build_pyg_graphsage_encoder(in_channels: int = 16, hidden_channels: int = 64, out_channels: int = 1):
    """Build a 2-layer PyTorch Geometric GraphSAGE classifier (optional `ml` extra)."""
    try:
        import torch
        import torch.nn as nn
        from torch_geometric.nn import SAGEConv
    except ImportError as exc:
        raise ImportError(
            "PyTorch and torch-geometric are required for GraphSAGE training. "
            "Install with: pip install -e '.[ml]'"
        ) from exc

    class GraphSAGERiskModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv1 = SAGEConv(in_channels, hidden_channels)
            self.conv2 = SAGEConv(hidden_channels, hidden_channels)
            self.head = nn.Linear(hidden_channels, out_channels)
            self.act = nn.ReLU()
            self.dropout = nn.Dropout(p=0.2)

        def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
            h = self.dropout(self.act(self.conv1(x, edge_index)))
            h = self.dropout(self.act(self.conv2(h, edge_index)))
            return self.head(h).squeeze(-1)

    return GraphSAGERiskModel()
