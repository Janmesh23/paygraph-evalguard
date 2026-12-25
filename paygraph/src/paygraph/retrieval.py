"""Hybrid GraphRAG retriever: BM25 + cosine dense search fused with RRF and 2-hop context."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Iterable

from .data import PolicyClause
from .graph_builder import GraphEdge, HeteroTransactionGraph

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    if len(vec_a) != len(vec_b) or not vec_a:
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _hashed_bow_embed(text: str, dims: int = 64) -> list[float]:
    """Deterministic lightweight bag-of-words projection for offline smoke tests.

    In production, inject a Sentence-Transformers / pgvector embedding function.
    """
    vec = [0.0] * dims
    for tok in tokenize(text):
        slot = sum(ord(ch) * (idx + 1) for idx, ch in enumerate(tok)) % dims
        vec[slot] += 1.0
    return vec


@dataclass(frozen=True)
class RetrievalHit:
    clause_id: str
    title: str
    category: str
    content: str
    score: float


def reciprocal_rank_fusion(
    rankings: Iterable[list[str]],
    k: int = 60,
) -> list[tuple[str, float]]:
    """Fuse multiple ranked ID lists via Reciprocal Rank Fusion (RRF)."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda pair: pair[1], reverse=True)


class HybridPolicyRetriever:
    """BM25 + dense vector policy retriever mirroring pgvector (HNSW) + GIN FTS."""

    def __init__(
        self,
        clauses: list[PolicyClause],
        embed_fn: Callable[[str], list[float]] | None = None,
    ) -> None:
        self.clauses = clauses
        self._by_id = {c.clause_id: c for c in clauses}
        self._embed_fn = embed_fn or _hashed_bow_embed
        self._doc_tokens = [tokenize(f"{c.title} {c.content}") for c in clauses]
        self._doc_freqs = self._compute_doc_freqs(self._doc_tokens)
        self._avgdl = sum(len(t) for t in self._doc_tokens) / max(len(self._doc_tokens), 1)
        self._doc_vectors = [self._embed_fn(f"{c.title} {c.content}") for c in clauses]

    @staticmethod
    def _compute_doc_freqs(tokenized_docs: list[list[str]]) -> dict[str, int]:
        df: dict[str, int] = {}
        for tokens in tokenized_docs:
            for tok in set(tokens):
                df[tok] = df.get(tok, 0) + 1
        return df

    def bm25_rank(self, query: str, k1: float = 1.5, b: float = 0.75) -> list[str]:
        q_tokens = tokenize(query)
        n_docs = max(len(self.clauses), 1)
        scored: list[tuple[str, float]] = []

        for clause, tokens in zip(self.clauses, self._doc_tokens):
            tf = Counter(tokens)
            dl = len(tokens)
            score = 0.0
            for tok in q_tokens:
                if tf[tok] == 0:
                    continue
                df = self._doc_freqs.get(tok, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = tf[tok] + k1 * (1.0 - b + b * dl / max(self._avgdl, 1.0))
                score += idf * (tf[tok] * (k1 + 1.0)) / denom
            scored.append((clause.clause_id, score))

        scored.sort(key=lambda pair: pair[1], reverse=True)
        return [doc_id for doc_id, _ in scored]

    def dense_rank(self, query: str) -> list[str]:
        q_vec = self._embed_fn(query)
        scored = [
            (clause.clause_id, cosine_similarity(q_vec, d_vec))
            for clause, d_vec in zip(self.clauses, self._doc_vectors)
        ]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return [doc_id for doc_id, _ in scored]

    def search(self, query: str, top_k: int = 3) -> list[RetrievalHit]:
        fused = reciprocal_rank_fusion([self.bm25_rank(query), self.dense_rank(query)])
        hits: list[RetrievalHit] = []
        for doc_id, score in fused[:top_k]:
            clause = self._by_id[doc_id]
            hits.append(
                RetrievalHit(
                    clause_id=clause.clause_id,
                    title=clause.title,
                    category=clause.category,
                    content=clause.content,
                    score=round(score, 6),
                )
            )
        return hits


def serialize_subgraph(
    nodes: list[str],
    edges: list[GraphEdge],
    max_edges: int = 16,
) -> str:
    """Serialize bounded 2-hop graph evidence into compact triples for LLM context."""
    lines = [f"nodes={len(nodes)} edges={len(edges)}"]
    for edge in edges[:max_edges]:
        lines.append(f"({edge.src})-[{edge.relation} w={edge.weight}]->({edge.dst})")
    return "\n".join(lines)


def retrieve_graph_context(
    graph: HeteroTransactionGraph,
    seed_node: str,
    max_hops: int = 2,
    max_neighbors_per_node: int = 10,
) -> tuple[list[str], str]:
    nodes, edges = graph.k_hop_subgraph(
        seed_node,
        max_hops=max_hops,
        max_neighbors_per_node=max_neighbors_per_node,
    )
    return nodes, serialize_subgraph(nodes, edges)
