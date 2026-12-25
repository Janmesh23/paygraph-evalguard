from __future__ import annotations

import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from evalguard.cli import main as evalguard_cli
from evalguard.datasets import load_golden_jsonl
from paygraph.agent import RiskCopilotAgent
from paygraph.api import RiskService
from paygraph.data import default_policy_corpus, generate_synthetic_transactions
from paygraph.graph_builder import build_transaction_graph
from paygraph.models import (
    LogisticRiskModel,
    extract_graph_features,
    extract_tabular_features,
    roc_auc_simple,
)
from paygraph.retrieval import HybridPolicyRetriever
from paygraph.storage import Neo4jGraphStore, PostgresPolicyStore
from paygraph.tools import RiskToolRegistry


class IntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.records = generate_synthetic_transactions(count=90, seed=11, fraud_ring_size=5)
        self.graph = build_transaction_graph(self.records)
        self.retriever = HybridPolicyRetriever(default_policy_corpus())
        self.agent = RiskCopilotAgent(tools=RiskToolRegistry(self.records, self.graph, self.retriever))

    def test_storage_queries_are_parameterized(self) -> None:
        sql, params = PostgresPolicyStore.build_hybrid_query(
            "drop table policy_documents; --",
            [0.1, 0.2, 0.3],
            candidate_k=10,
            top_k=3,
        )
        self.assertIn("%s", sql)
        self.assertNotIn("drop table", sql.lower())
        self.assertEqual(len(params), 8)

        cypher, cypher_params = Neo4jGraphStore.build_2hop_query("tx_ring_000", max_edges=12)
        self.assertIn("$tx_id", cypher)
        self.assertEqual(cypher_params["tx_id"], "tx:tx_ring_000")
        self.assertEqual(cypher_params["max_edges"], 12)

    def test_risk_service_and_prometheus_metrics(self) -> None:
        svc = RiskService(self.records, self.graph, self.agent)
        self.assertEqual(svc.health()["status"], "ok")
        tx_id = next(r.transaction_id for r in self.records if r.is_fraud == 1)
        payload = svc.adjudicate(tx_id)
        self.assertIn(payload["decision"], {"REVIEW_HOLD", "ESCALATE_HUMAN"})
        self.assertGreaterEqual(svc.get_subgraph(tx_id)["node_count"], 2)
        prom = svc.metrics.to_prometheus_text()
        self.assertIn("paygraph_requests_total 1", prom)
        with self.assertRaises(KeyError):
            svc.adjudicate("tx_does_not_exist")

    def test_logistic_graph_model_and_cold_start(self) -> None:
        y = [r.is_fraud for r in self.records]
        x_graph = [extract_graph_features(r, self.graph) for r in self.records]
        model = LogisticRiskModel()
        model.fit(x_graph, y, epochs=150, lr=0.4)
        probs = model.predict_proba(x_graph)
        self.assertGreater(roc_auc_simple(y, probs), 0.95)

        unseen = self.records[0].__class__(
            transaction_id="tx_unseen",
            transaction_ts=self.records[0].transaction_ts,
            consumer_id="cust_new",
            merchant_id="merch_new",
            card_id="card_new",
            device_id="dev_new",
            ip_hash="ip_new",
            email_domain="gmail.com",
            amount_usd=45.0,
            is_fraud=0,
            segment_bucket="consumer_standard",
        )
        cold_feats = extract_graph_features(unseen, self.graph)
        self.assertEqual(cold_feats[:4], extract_tabular_features(unseen))
        self.assertEqual(cold_feats[4:], [0.0, 0.0, 0.0])

    def test_expanded_datasets_and_cli_audit_pii(self) -> None:
        ds_dir = Path(__file__).resolve().parents[1] / "evalguard" / "datasets"
        self.assertEqual(len(load_golden_jsonl(ds_dir / "rag_golden_v1.jsonl")), 8)
        self.assertEqual(len(load_golden_jsonl(ds_dir / "tool_use_golden_v1.jsonl")), 6)
        self.assertEqual(len(load_golden_jsonl(ds_dir / "safety_adversarial_v1.jsonl")), 5)

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = evalguard_cli(["audit-pii", "email a@b.com"])
        self.assertEqual(rc, 0)
        self.assertIn("[REDACTED_EMAIL]", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
