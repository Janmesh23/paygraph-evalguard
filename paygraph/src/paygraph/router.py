"""Cost-latency-accuracy Pareto router for open-source vs. commercial LLM selection."""

from __future__ import annotations

from dataclasses import dataclass, replace

from .schemas import RiskAdjudication


@dataclass(frozen=True)
class ModelSpec:
    name: str
    cost_per_1k_tokens_usd: float
    expected_p95_latency_ms: float
    is_open_source: bool


DEFAULT_MODELS: dict[str, ModelSpec] = {
    "local_lora": ModelSpec(
        name="llama-3.1-8b-lora-dispute",
        cost_per_1k_tokens_usd=0.0004,
        expected_p95_latency_ms=140.0,
        is_open_source=True,
    ),
    "frontier_primary": ModelSpec(
        name="gpt-4o",
        cost_per_1k_tokens_usd=0.0050,
        expected_p95_latency_ms=680.0,
        is_open_source=False,
    ),
    "frontier_fallback": ModelSpec(
        name="claude-sonnet",
        cost_per_1k_tokens_usd=0.0030,
        expected_p95_latency_ms=620.0,
        is_open_source=False,
    ),
}


@dataclass
class ParetoModelRouter:
    """Routes routine high-confidence cases to self-hosted LoRA, escalates hard cases."""

    confidence_escalation_threshold: float = 0.75
    amount_escalation_usd: float = 1000.0
    models: dict[str, ModelSpec] | None = None

    def select_model(self, confidence: float, amount_usd: float, decision: str) -> ModelSpec:
        catalog = self.models or DEFAULT_MODELS
        if (
            decision == "ESCALATE_HUMAN"
            or confidence < self.confidence_escalation_threshold
            or amount_usd >= self.amount_escalation_usd
        ):
            return catalog["frontier_primary"]
        return catalog["local_lora"]

    def estimate_case_cost_usd(self, model: ModelSpec, tokens_used: int = 1200) -> float:
        return round((tokens_used / 1000.0) * model.cost_per_1k_tokens_usd, 6)

    def apply(self, adjudication: RiskAdjudication, amount_usd: float) -> RiskAdjudication:
        chosen = self.select_model(adjudication.confidence, amount_usd, adjudication.decision)
        return replace(adjudication, model_used=chosen.name)
