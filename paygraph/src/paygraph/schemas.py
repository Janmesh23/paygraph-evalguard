"""Validated output schemas for PayGraph tool calls and risk adjudications."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

RiskDecision = Literal["APPROVE", "REVIEW_HOLD", "ESCALATE_HUMAN"]
RiskTier = Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]


@dataclass(frozen=True)
class ToolCallTrace:
    tool_name: str
    args: dict[str, object]
    summary: str
    latency_ms: float


@dataclass(frozen=True)
class RiskAdjudication:
    """Structured output contract enforced before emitting any risk decision."""

    transaction_id: str
    risk_score: float
    confidence: float
    risk_tier: RiskTier
    decision: RiskDecision
    cited_node_ids: list[str]
    cited_policy_clauses: list[str]
    plain_language_rationale: str
    model_used: str = "pending-router"
    tool_trace: list[ToolCallTrace] = field(default_factory=list)

    def validate(self) -> None:
        if not 0.0 <= self.risk_score <= 1.0:
            raise ValueError(f"risk_score out of bounds: {self.risk_score}")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence out of bounds: {self.confidence}")
        if self.decision != "APPROVE" and not self.cited_policy_clauses:
            raise ValueError("Non-approve decisions must cite at least one policy clause.")
        if not self.plain_language_rationale.strip():
            raise ValueError("plain_language_rationale must be non-empty.")
        if self.decision != "APPROVE" and not self.cited_node_ids:
            raise ValueError("Non-approve decisions must cite graph evidence node IDs.")
