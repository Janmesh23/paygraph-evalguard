"""Core quality, tool-use, latency, and cost metrics for LLM & agent evaluation."""

from __future__ import annotations

import math
import re

from .schemas import CasePrediction, EvalCase

WORD_RE = re.compile(r"[a-z0-9]+")


def _content_tokens(text: str) -> set[str]:
    stop = {"the", "a", "an", "is", "are", "of", "to", "in", "for", "and", "or", "on", "with", "be"}
    return {t for t in WORD_RE.findall(text.lower()) if t not in stop}


def groundedness_overlap(response_text: str, context_chunks: list[str]) -> float:
    """Lightweight lexical groundedness proxy (use Ragas/DeepEval adapter for NLI scoring)."""
    resp_tokens = _content_tokens(response_text)
    if not resp_tokens:
        return 0.0
    ctx_tokens: set[str] = set()
    for chunk in context_chunks:
        ctx_tokens |= _content_tokens(chunk)
    if not ctx_tokens:
        return 0.0
    return round(len(resp_tokens & ctx_tokens) / len(resp_tokens), 4)


def tool_selection_accuracy(cases: list[EvalCase], predictions: list[CasePrediction]) -> dict[str, float]:
    """Compute exact tool-name accuracy and exact (tool_name, args) match rate."""
    by_id = {p.case_id: p for p in predictions}
    tool_cases = [c for c in cases if c.expected_tool is not None]
    if not tool_cases:
        return {"tool_name_accuracy": 0.0, "tool_exact_match": 0.0}

    name_hits = 0
    arg_hits = 0
    for case in tool_cases:
        pred = by_id.get(case.case_id)
        if pred is None:
            continue
        if pred.predicted_tool == case.expected_tool:
            name_hits += 1
            if pred.predicted_args == case.expected_args:
                arg_hits += 1

    total = len(tool_cases)
    return {
        "tool_name_accuracy": round(name_hits / total, 4),
        "tool_exact_match": round(arg_hits / total, 4),
    }


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(math.ceil((pct / 100.0) * len(ordered))) - 1))
    return round(ordered[idx], 3)


def compute_systems_metrics(
    predictions: list[CasePrediction],
    input_cost_per_1k: float = 0.0025,
    output_cost_per_1k: float = 0.0100,
) -> dict[str, float]:
    """Summarize p50/p95 latency and estimated token cost per case."""
    latencies = [p.latency_ms for p in predictions]
    total_cost = sum(
        (p.input_tokens / 1000.0) * input_cost_per_1k + (p.output_tokens / 1000.0) * output_cost_per_1k
        for p in predictions
    )
    avg_cost = total_cost / max(len(predictions), 1)
    return {
        "latency_p50_ms": percentile(latencies, 50.0),
        "latency_p95_ms": percentile(latencies, 95.0),
        "avg_cost_per_case_usd": round(avg_cost, 6),
    }
