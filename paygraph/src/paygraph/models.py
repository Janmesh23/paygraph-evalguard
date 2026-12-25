"""Risk scoring models, pure-Python logistic baseline, PR/ROC-AUC, and PyG GraphSAGE."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable

from .data import TransactionRecord
from .graph_builder import HeteroTransactionGraph


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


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


def roc_auc_simple(y_true: list[int], y_scores: list[float]) -> float:
    """Exact ROC-AUC via Mann-Whitney U rank statistic (tie-aware)."""
    positives = sum(y_true)
    negatives = len(y_true) - positives
    if positives == 0 or negatives == 0:
        return 0.0

    paired = sorted(zip(y_scores, y_true), key=lambda pair: pair[0])
    rank_sum_pos = 0.0
    i = 0
    while i < len(paired):
        j = i
        while j < len(paired) and paired[j][0] == paired[i][0]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            if paired[k][1] == 1:
                rank_sum_pos += avg_rank
        i = j

    u_stat = rank_sum_pos - positives * (positives + 1) / 2.0
    return round(u_stat / (positives * negatives), 6)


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


def extract_tabular_features(record: TransactionRecord) -> list[float]:
    """Transaction-only features (no graph neighborhood signals)."""
    return [
        math.log1p(max(0.0, record.amount_usd)) / 8.0,
        1.0 if record.segment_bucket == "new_seller" else 0.0,
        1.0 if record.segment_bucket == "cross_border" else 0.0,
        1.0 if record.email_domain == "proton.me" else 0.0,
    ]


def extract_graph_features(record: TransactionRecord, graph: HeteroTransactionGraph) -> list[float]:
    """Tabular features augmented with inductive heterogeneous graph neighborhood signals."""
    stats = graph.shared_entity_stats(record.device_id)
    tx_degree = graph.node_degrees.get(f"tx:{record.transaction_id}", 0)
    if tx_degree == 0:
        # Cold-start fallback for unseen nodes
        return extract_tabular_features(record) + [0.0, 0.0, 0.0]
    card_fanout = stats["distinct_cards"]
    consumer_fanout = stats["distinct_consumers"]
    tx_fanout = stats["linked_transactions"]
    return extract_tabular_features(record) + [
        math.log1p(card_fanout) / 3.0,
        math.log1p(consumer_fanout) / 3.0,
        math.log1p(tx_fanout) / 3.0,
    ]


@dataclass
class LogisticRiskModel:
    """L2-regularized class-weighted logistic classifier trained in pure Python."""

    weights: list[float] = field(default_factory=list)
    bias: float = 0.0

    def fit(
        self,
        features: list[list[float]],
        labels: list[int],
        epochs: int = 250,
        lr: float = 0.35,
        l2_reg: float = 0.01,
    ) -> None:
        if not features or len(features) != len(labels):
            raise ValueError("features and labels must be non-empty and equal length.")
        n = len(features)
        dim = len(features[0])
        self.weights = [0.0] * dim
        self.bias = 0.0

        positives = max(sum(labels), 1)
        negatives = max(n - positives, 1)
        pos_weight = negatives / positives

        for _ in range(epochs):
            grad_w = [0.0] * dim
            grad_b = 0.0
            for x, y in zip(features, labels):
                z = sum(wj * xj for wj, xj in zip(self.weights, x)) + self.bias
                pred = _sigmoid(z)
                sample_w = pos_weight if y == 1 else 1.0
                err = (pred - y) * sample_w
                for j in range(dim):
                    grad_w[j] += err * x[j]
                grad_b += err
            for j in range(dim):
                self.weights[j] -= lr * ((grad_w[j] / n) + l2_reg * self.weights[j])
            self.bias -= lr * (grad_b / n)

    def predict_proba(self, features: list[list[float]]) -> list[float]:
        return [
            round(_sigmoid(sum(wj * xj for wj, xj in zip(self.weights, x)) + self.bias), 6)
            for x in features
        ]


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

    return round(_sigmoid(logit), 4)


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
