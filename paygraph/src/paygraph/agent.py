"""Multi-step risk adjudication agent mirroring the LangGraph state machine.

Flow: intake -> gather_subgraph -> fetch_sql_velocity -> score_risk ->
      retrieve_policy -> synthesize_decision -> schema_validate -> (escalate)
"""

from __future__ import annotations

from dataclasses import dataclass

from .data import TransactionRecord
from .schemas import RiskAdjudication, RiskDecision, RiskTier, ToolCallTrace
from .tools import RiskToolRegistry


def wrap_untrusted_text(text: str) -> str:
    """Delimit user/merchant text so downstream LLMs treat it strictly as data."""
    sanitized = text.replace("</untrusted_data>", "[/untrusted_data]")
    return f"<untrusted_data>{sanitized}</untrusted_data>"


def _risk_tier(score: float) -> RiskTier:
    if score >= 0.85:
        return "CRITICAL"
    if score >= 0.65:
        return "HIGH"
    if score >= 0.35:
        return "MEDIUM"
    return "LOW"


@dataclass
class RiskCopilotAgent:
    """Deterministic multi-step orchestrator with loop and schema guards."""

    tools: RiskToolRegistry
    max_steps: int = 6
    review_threshold: float = 0.55
    human_amount_threshold_usd: float = 1000.0
    min_auto_confidence: float = 0.75

    def investigate(self, record: TransactionRecord) -> RiskAdjudication:
        trace: list[ToolCallTrace] = []

        # Step 1: Bounded 2-hop heterogeneous subgraph
        subgraph, ms = self.tools.invoke("graph_2hop_subgraph", transaction_id=record.transaction_id, max_hops=2)
        nodes = list(subgraph["nodes"])  # type: ignore[arg-type]
        trace.append(ToolCallTrace("graph_2hop_subgraph", {"transaction_id": record.transaction_id}, f"{len(nodes)} nodes", ms))

        # Step 2: Parameterized read-only SQL velocity check
        vel, ms = self.tools.invoke(
            "sql_velocity_lookup",
            query_name="device_shared_cards_24h",
            entity_id=record.device_id,
        )
        distinct_cards = int(vel["distinct_cards"])  # type: ignore[arg-type]
        trace.append(ToolCallTrace("sql_velocity_lookup", {"entity_id": record.device_id}, f"cards={distinct_cards}", ms))

        # Step 3: Risk score + confidence
        scored, ms = self.tools.invoke("score_transaction_risk", transaction_id=record.transaction_id)
        risk_score = float(scored["risk_score"])  # type: ignore[arg-type]
        confidence = float(scored["confidence"])  # type: ignore[arg-type]
        trace.append(ToolCallTrace("score_transaction_risk", {"transaction_id": record.transaction_id}, f"score={risk_score}", ms))

        # Step 4: Hybrid GraphRAG policy retrieval (untrusted text isolated)
        dispute_excerpt = wrap_untrusted_text(record.dispute_text or "routine transaction review")
        query = (
            f"shared device card rotation seller velocity {record.segment_bucket} "
            f"high ticket escalation {dispute_excerpt}"
        )
        policy_res, ms = self.tools.invoke("policy_hybrid_search", query=query, top_k=2)
        hits = list(policy_res["hits"])  # type: ignore[arg-type]
        clause_ids = [str(h["clause_id"]) for h in hits]  # type: ignore[index]
        trace.append(ToolCallTrace("policy_hybrid_search", {"top_k": 2}, ",".join(clause_ids), ms))

        if len(trace) > self.max_steps:
            raise RuntimeError(f"Agent exceeded max_steps={self.max_steps}")

        # Step 5: Decision + human-in-the-loop escalation rule
        decision: RiskDecision = "APPROVE"
        if risk_score >= self.review_threshold:
            if record.amount_usd >= self.human_amount_threshold_usd or confidence < self.min_auto_confidence:
                decision = "ESCALATE_HUMAN"
            else:
                decision = "REVIEW_HOLD"

        rationale = (
            f"Transaction {record.transaction_id} (${record.amount_usd:.2f}, segment={record.segment_bucket}) "
            f"scored {risk_score:.2f} (confidence {confidence:.2f}). Device {record.device_id} links "
            f"{distinct_cards} distinct card(s). Decision: {decision}; cited policies: {', '.join(clause_ids)}."
        )

        # Step 6: Contract validation
        adjudication = RiskAdjudication(
            transaction_id=record.transaction_id,
            risk_score=risk_score,
            confidence=confidence,
            risk_tier=_risk_tier(risk_score),
            decision=decision,
            cited_node_ids=nodes[:8],
            cited_policy_clauses=clause_ids,
            plain_language_rationale=rationale,
            tool_trace=trace,
        )
        adjudication.validate()
        return adjudication
