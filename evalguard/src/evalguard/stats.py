"""Statistical significance tests for rigorous LLM and model comparisons."""

from __future__ import annotations

import math
import random


def paired_bootstrap_ci(
    baseline: list[float],
    candidate: list[float],
    num_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, object]:
    """Compute paired bootstrap mean delta and (1 - alpha) confidence interval."""
    n = len(baseline)
    if n == 0 or n != len(candidate):
        raise ValueError("baseline and candidate must be non-empty and equal length.")

    deltas = [c - b for b, c in zip(baseline, candidate)]
    observed_delta = sum(deltas) / n
    rng = random.Random(seed)

    boot_means: list[float] = []
    for _ in range(num_resamples):
        sample_sum = sum(deltas[rng.randrange(n)] for _ in range(n))
        boot_means.append(sample_sum / n)
    boot_means.sort()

    lo_idx = max(0, int((alpha / 2.0) * num_resamples))
    hi_idx = min(num_resamples - 1, int((1.0 - alpha / 2.0) * num_resamples))
    ci_low = boot_means[lo_idx]
    ci_high = boot_means[hi_idx]
    return {
        "mean_delta": round(observed_delta, 6),
        "ci_low": round(ci_low, 6),
        "ci_high": round(ci_high, 6),
        "significant": bool(ci_low > 0.0 or ci_high < 0.0),
    }


def mcnemar_test(baseline_correct: list[bool], candidate_correct: list[bool]) -> dict[str, float]:
    """Continuity-corrected McNemar chi-squared statistic and exact two-sided p-value."""
    if len(baseline_correct) != len(candidate_correct):
        raise ValueError("Input vectors must have equal length.")

    b = sum(1 for a, c in zip(baseline_correct, candidate_correct) if a and not c)
    c = sum(1 for a, c in zip(baseline_correct, candidate_correct) if not a and c)
    discordant = b + c
    if discordant == 0:
        return {"b": 0.0, "c": 0.0, "chi2": 0.0, "p_value": 1.0}

    chi2 = ((abs(b - c) - 1.0) ** 2) / discordant if abs(b - c) > 0 else 0.0
    # Exact binomial two-sided tail under p=0.5
    tail_k = min(b, c)
    cdf = sum(math.comb(discordant, k) for k in range(tail_k + 1)) * (0.5 ** discordant)
    p_value = min(1.0, 2.0 * cdf)
    return {
        "b": float(b),
        "c": float(c),
        "chi2": round(chi2, 4),
        "p_value": round(p_value, 6),
    }


def cohens_kappa(rater_a: list[int], rater_b: list[int]) -> float:
    """Inter-annotator agreement for calibrating LLM-as-a-judge against human labels."""
    n = len(rater_a)
    if n == 0 or n != len(rater_b):
        raise ValueError("rater_a and rater_b must be non-empty and equal length.")

    observed = sum(1 for a, b in zip(rater_a, rater_b) if a == b) / n
    labels = set(rater_a) | set(rater_b)
    expected = sum(
        (sum(1 for a in rater_a if a == lbl) / n) * (sum(1 for b in rater_b if b == lbl) / n)
        for lbl in labels
    )
    if expected >= 1.0:
        return 1.0
    return round((observed - expected) / (1.0 - expected), 4)
