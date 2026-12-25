"""Command-line interface for EvalGuard evaluation suites and PII auditing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .datasets import load_golden_jsonl
from .responsible_ai import redact_pii
from .runner import render_markdown_report, run_eval_suite
from .schemas import CasePrediction


def _load_predictions(path: str | Path) -> list[CasePrediction]:
    preds: list[CasePrediction] = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            preds.append(
                CasePrediction(
                    case_id=str(raw["case_id"]),
                    response_text=str(raw.get("response_text", "")),
                    predicted_tool=raw.get("predicted_tool"),
                    predicted_args=dict(raw.get("predicted_args") or {}),
                    latency_ms=float(raw.get("latency_ms", 0.0)),
                    input_tokens=int(raw.get("input_tokens", 0)),
                    output_tokens=int(raw.get("output_tokens", 0)),
                )
            )
    return preds


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evalguard", description="EvalGuard LLM/Agent evaluation CLI.")
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Evaluate predictions JSONL against golden dataset JSONL.")
    run_p.add_argument("--suite-name", default="custom-suite")
    run_p.add_argument("--dataset", required=True)
    run_p.add_argument("--predictions", required=True)
    run_p.add_argument("--out-md", default="")
    run_p.add_argument("--out-json", default="")

    pii_p = sub.add_parser("audit-pii", help="Redact and count PII entities in input text.")
    pii_p.add_argument("text")

    args = parser.parse_args(argv)

    if args.command == "audit-pii":
        redacted, counts = redact_pii(args.text)
        print(json.dumps({"redacted": redacted, "counts": counts}, indent=2))
        return 0

    cases = load_golden_jsonl(args.dataset)
    preds = _load_predictions(args.predictions)
    report = run_eval_suite(args.suite_name, cases, preds)
    md = render_markdown_report(report)
    if args.out_md:
        Path(args.out_md).write_text(md, encoding="utf-8")
    if args.out_json:
        Path(args.out_json).write_text(
            json.dumps(
                {
                    "suite_name": report.suite_name,
                    "num_cases": report.num_cases,
                    "metrics": report.metrics,
                    "passed_gate": report.passed_gate,
                    "gate_failures": report.gate_failures,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    print(md)
    return 0 if report.passed_gate else 1


if __name__ == "__main__":
    raise SystemExit(main())
