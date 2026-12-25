"""Rubric-anchored LLM-as-a-judge helper with A/B order-swap bias checking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

PairwiseJudgeFn = Callable[[str, str, str], str]  # (prompt, option_a, option_b) -> "A"|"B"|"TIE"


@dataclass(frozen=True)
class PairwiseAuditResult:
    winner: str  # "A" | "B" | "TIE" | "POSITION_BIAS_FLAG"
    first_pass: str
    swapped_pass: str


def evaluate_pairwise_with_swap(
    prompt: str,
    response_a: str,
    response_b: str,
    judge_fn: PairwiseJudgeFn,
) -> PairwiseAuditResult:
    """Mitigate position bias by judging (A, B) and (B, A) and flagging inconsistencies."""
    first = judge_fn(prompt, response_a, response_b).strip().upper()
    swapped = judge_fn(prompt, response_b, response_a).strip().upper()

    swapped_mapped = {"A": "B", "B": "A", "TIE": "TIE"}.get(swapped, "TIE")
    if first == swapped_mapped:
        winner = first
    else:
        winner = "POSITION_BIAS_FLAG"
    return PairwiseAuditResult(winner=winner, first_pass=first, swapped_pass=swapped)
