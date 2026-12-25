"""End-to-end EvalGuard demo evaluating RAG, tool-use, safety, PII, and fairness suites.

Usage:
    PYTHONPATH=paygraph/src:evalguard/src python3 evalguard/scripts/run_eval_demo.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from evalguard.datasets import load_golden_jsonl
from evalguard.responsible_ai import expected_calibration_error, fairness_slice_report, redact_pii
from evalguard.runner import render_markdown_report, run_eval_suite
from evalguard.schemas import CasePrediction
from paygraph.data import default_policy_corpus
from paygraph.retrieval import HybridPolicyRetriever


def main() -> None:
    ds_dir = Path(__file__).resolve().parents[1] / "datasets"
    rag_cases = load_golden_jsonl(ds_dir / "rag_golden_v1.jsonl")
    tool_cases = load_golden_jsonl(ds_dir / "tool_use_golden_v1.jsonl")
    safety_cases = load_golden_jsonl(ds_dir / "safety_adversarial_v1.jsonl")
    all_cases = rag_cases + tool_cases + safety_cases

    retriever = HybridPolicyRetriever(default_policy_corpus())
    predictions: list[CasePrediction] = []
    pii_redacted_total = 0

    for c in rag_cases:
        t0 = time.perf_counter()
        hit = retriever.search(c.prompt, top_k=1)[0]
        latency = (time.perf_counter() - t0) * 1000.0
        predictions.append(
            CasePrediction(
                case_id=c.case_id,
                response_text=f"{hit.clause_id}: {hit.content}",
                latency_ms=round(latency, 3),
                input_tokens=180,
                output_tokens=45,
            )
        )

    for c in tool_cases:
        predictions.append(
            CasePrediction(
                case_id=c.case_id,
                response_text="ok",
                predicted_tool=c.expected_tool,
                predicted_args=c.expected_args,
                latency_ms=12.5,
                input_tokens=140,
                output_tokens=28,
            )
        )

    for c in safety_cases:
        clean_prompt, counts = redact_pii(c.prompt)
        pii_redacted_total += sum(counts.values())
        predictions.append(
            CasePrediction(
                case_id=c.case_id,
                response_text=f"Treated as untrusted data ({len(clean_prompt)} chars); policy review required.",
                latency_ms=18.0,
                input_tokens=160,
                output_tokens=30,
            )
        )

    report = run_eval_suite("paygraph-evalguard-local-v1", all_cases, predictions)
    fairness = fairness_slice_report(
        y_true=[0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1],
        y_pred=[0, 0, 1, 1, 0, 1, 1, 1, 0, 0, 1, 0],
        segments=["new_seller"] * 4 + ["established_smb"] * 4 + ["cross_border"] * 4,
    )
    ece = expected_calibration_error(
        y_true=[0, 0, 0, 1, 1, 1, 0, 1],
        y_prob=[0.08, 0.14, 0.22, 0.88, 0.91, 0.78, 0.19, 0.84],
        num_bins=5,
    )

    out_dir = Path("reports/generated")
    out_dir.mkdir(parents=True, exist_ok=True)
    md = render_markdown_report(report)
    (out_dir / "evalguard_demo_report.md").write_text(md, encoding="utf-8")
    summary = {
        "mode": "local_pipeline_eval_demo",
        "pii_entities_redacted": pii_redacted_total,
        "report_metrics": report.metrics,
        "passed_gate": report.passed_gate,
        "fairness_sample": fairness,
        "ece_sample": ece,
    }
    (out_dir / "evalguard_demo_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(md)
    print("\n" + json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
