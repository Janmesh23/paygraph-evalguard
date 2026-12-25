"""Versioned golden JSONL dataset loaders for RAG, tool-calling, and safety evals."""

from __future__ import annotations

import json
from pathlib import Path

from .schemas import EvalCase


def load_golden_jsonl(path: str | Path) -> list[EvalCase]:
    """Load versioned golden evaluation cases from a JSONL file."""
    cases: list[EvalCase] = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            cases.append(
                EvalCase(
                    case_id=str(raw["case_id"]),
                    suite=str(raw.get("suite", "rag")),
                    prompt=str(raw["prompt"]),
                    expected_tool=raw.get("expected_tool"),
                    expected_args=dict(raw.get("expected_args") or {}),
                    reference_answer=str(raw.get("reference_answer", "")),
                    context_chunks=list(raw.get("context_chunks") or []),
                    segment=str(raw.get("segment", "standard")),
                )
            )
    return cases
