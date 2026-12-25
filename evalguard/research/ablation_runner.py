"""Ablation runner comparing Vanilla RAG, Self-RAG gating, CRAG fallback, and reranking."""

from __future__ import annotations

from dataclasses import dataclass

from evalguard.stats import paired_bootstrap_ci


@dataclass(frozen=True)
class AblationRun:
    name: str
    per_case_scores: list[float]
    latencies_ms: list[float]
    avg_cost_usd: float


def compare_ablations(baseline: AblationRun, candidates: list[AblationRun]) -> list[dict[str, object]]:
    """Compare each candidate ablation against baseline using paired bootstrap 95% CIs."""
    rows: list[dict[str, object]] = []
    base_mean = sum(baseline.per_case_scores) / max(len(baseline.per_case_scores), 1)
    rows.append(
        {
            "variant": baseline.name,
            "mean_score": round(base_mean, 4),
            "delta_vs_baseline": 0.0,
            "ci_95": [0.0, 0.0],
            "significant": False,
            "avg_latency_ms": round(sum(baseline.latencies_ms) / max(len(baseline.latencies_ms), 1), 2),
            "avg_cost_usd": baseline.avg_cost_usd,
        }
    )
    for cand in candidates:
        stats = paired_bootstrap_ci(baseline.per_case_scores, cand.per_case_scores)
        cand_mean = sum(cand.per_case_scores) / max(len(cand.per_case_scores), 1)
        rows.append(
            {
                "variant": cand.name,
                "mean_score": round(cand_mean, 4),
                "delta_vs_baseline": stats["mean_delta"],
                "ci_95": [stats["ci_low"], stats["ci_high"]],
                "significant": stats["significant"],
                "avg_latency_ms": round(sum(cand.latencies_ms) / max(len(cand.latencies_ms), 1), 2),
                "avg_cost_usd": cand.avg_cost_usd,
            }
        )
    return rows
