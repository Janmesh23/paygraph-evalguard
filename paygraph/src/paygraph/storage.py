"""Parameterized storage adapters for PostgreSQL (pgvector) and Neo4j.

Query builders can be inspected and unit-tested offline without live databases.
Install optional drivers with: pip install -e ".[graph]"
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


HYBRID_POLICY_SQL = """
WITH dense AS (
    SELECT
        clause_id,
        title,
        category,
        content,
        ROW_NUMBER() OVER (ORDER BY embedding <=> %s::vector) AS dense_rank
    FROM policy_documents
    ORDER BY embedding <=> %s::vector
    LIMIT %s
),
lexical AS (
    SELECT
        clause_id,
        title,
        category,
        content,
        ROW_NUMBER() OVER (ORDER BY ts_rank_cd(tsv, plainto_tsquery('english', %s)) DESC) AS lex_rank
    FROM policy_documents
    WHERE tsv @@ plainto_tsquery('english', %s)
    ORDER BY ts_rank_cd(tsv, plainto_tsquery('english', %s)) DESC
    LIMIT %s
)
SELECT
    COALESCE(d.clause_id, l.clause_id) AS clause_id,
    COALESCE(d.title, l.title) AS title,
    COALESCE(d.category, l.category) AS category,
    COALESCE(d.content, l.content) AS content,
    COALESCE(1.0 / (60 + d.dense_rank), 0.0) + COALESCE(1.0 / (60 + l.lex_rank), 0.0) AS rrf_score
FROM dense d
FULL OUTER JOIN lexical l ON d.clause_id = l.clause_id
ORDER BY rrf_score DESC
LIMIT %s;
""".strip()

BOUNDED_2HOP_CYPHER = """
MATCH p = (seed:Transaction {id: $tx_id})-[*1..2]-(n)
WITH p, relationships(p) AS rels
WHERE all(r IN rels WHERE r.ts >= $min_ts)
UNWIND rels AS r
WITH DISTINCT startNode(r) AS a, r, endNode(r) AS b
ORDER BY r.weight DESC, r.ts DESC
LIMIT $max_edges
RETURN a.id AS src, type(r) AS relation, b.id AS dst, r.weight AS weight, r.ts AS ts;
""".strip()


@dataclass
class PostgresPolicyStore:
    """pgvector (HNSW) + PostgreSQL GIN full-text RRF policy retriever."""

    dsn: str
    connection: Any | None = None

    @staticmethod
    def build_hybrid_query(
        query_text: str,
        query_embedding: list[float],
        candidate_k: int = 20,
        top_k: int = 3,
    ) -> tuple[str, tuple[object, ...]]:
        """Return parameterized SQL and bind values (never interpolates user text)."""
        vec_literal = "[" + ",".join(f"{v:.6f}" for v in query_embedding) + "]"
        params = (
            vec_literal,
            vec_literal,
            candidate_k,
            query_text,
            query_text,
            query_text,
            candidate_k,
            top_k,
        )
        return HYBRID_POLICY_SQL, params

    def search_hybrid(
        self,
        query_text: str,
        query_embedding: list[float],
        candidate_k: int = 20,
        top_k: int = 3,
    ) -> list[dict[str, object]]:
        sql, params = self.build_hybrid_query(query_text, query_embedding, candidate_k, top_k)
        conn = self.connection
        owns_conn = False
        if conn is None:
            try:
                import psycopg
            except ImportError as exc:
                raise ImportError("Install psycopg with: pip install -e '.[graph]'") from exc
            conn = psycopg.connect(self.dsn)
            owns_conn = True

        try:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                cols = [desc.name for desc in cur.description]
                return [dict(zip(cols, row)) for row in cur.fetchall()]
        finally:
            if owns_conn:
                conn.close()


@dataclass
class Neo4jGraphStore:
    """Neo4j adapter executing bounded, recency-filtered parameterized Cypher traversals."""

    uri: str
    user: str
    password: str
    driver: Any | None = None

    @staticmethod
    def build_2hop_query(
        transaction_id: str,
        min_ts_iso: str = "1970-01-01T00:00:00+00:00",
        max_edges: int = 24,
    ) -> tuple[str, dict[str, object]]:
        tx_node_id = transaction_id if transaction_id.startswith("tx:") else f"tx:{transaction_id}"
        return BOUNDED_2HOP_CYPHER, {
            "tx_id": tx_node_id,
            "min_ts": min_ts_iso,
            "max_edges": int(max_edges),
        }

    def fetch_2hop_edges(
        self,
        transaction_id: str,
        min_ts_iso: str = "1970-01-01T00:00:00+00:00",
        max_edges: int = 24,
    ) -> list[dict[str, object]]:
        cypher, params = self.build_2hop_query(transaction_id, min_ts_iso, max_edges)
        driver = self.driver
        owns_driver = False
        if driver is None:
            try:
                from neo4j import GraphDatabase
            except ImportError as exc:
                raise ImportError("Install neo4j driver with: pip install -e '.[graph]'") from exc
            driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password))
            owns_driver = True

        try:
            with driver.session() as session:
                result = session.run(cypher, **params)
                return [dict(record) for record in result]
        finally:
            if owns_driver:
                driver.close()
