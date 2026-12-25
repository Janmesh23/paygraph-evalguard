"""Data schemas for EvalGuard test cases, results, and regression reports."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class EvalCase:
    case_id: str
    suite: str  # rag | tool_use | safety | fairness
    prompt: str
    expected_tool: str | None = None
    expected_args: dict[str, object] = field(default_factory=dict)
    reference_answer: str = ""
    context_chunks: list[str] = field(default_factory=list)
    segment: str = "standard"


@dataclass(frozen=True)
class CasePrediction:
    case_id: str
    response_text: str
    predicted_tool: str | None = None
    predicted_args: dict[str, object] = field(default_factory=dict)
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass(frozen=True)
class JudgeScore:
    case_id: str
    rubric: str
    score: float  # 0.0 - 1.0
    order_swapped_score: float | None = None
    rationale: str = ""


@dataclass(frozen=True)
class SuiteReport:
    suite_name: str
    num_cases: int
    metrics: dict[str, float]
    passed_gate: bool
    gate_failures: list[str] = field(default_factory=list)
