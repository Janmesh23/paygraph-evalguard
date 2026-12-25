"""Optional integration adapters for Ragas, DeepEval, and OpenAI-compatible LLM judges."""

from __future__ import annotations

import json
import os
import urllib.request

from .judge import PairwiseJudgeFn


def make_openai_compatible_judge(
    model: str = "gpt-4o-mini",
    base_url: str | None = None,
    api_key_env: str = "OPENAI_API_KEY",
    timeout_s: float = 30.0,
) -> PairwiseJudgeFn:
    """Create a rubric-anchored pairwise judge callable using stdlib urllib."""
    api_key = os.environ.get(api_key_env, "")
    endpoint = (base_url or os.environ.get("LOCAL_VLLM_BASE_URL") or "https://api.openai.com/v1").rstrip("/")

    def _judge(prompt: str, option_a: str, option_b: str) -> str:
        if not api_key and "localhost" not in endpoint:
            raise RuntimeError(f"Set {api_key_env} before invoking remote LLM judge.")
        body = json.dumps(
            {
                "model": model,
                "temperature": 0.0,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "Compare Candidate A and Candidate B on factual groundedness, "
                            "policy citation accuracy, and clarity. Reply ONLY with A, B, or TIE."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"Question:\n{prompt}\n\nCandidate A:\n{option_a}\n\nCandidate B:\n{option_b}",
                    },
                ],
            }
        ).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        req = urllib.request.Request(f"{endpoint}/chat/completions", data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        text = str(payload["choices"][0]["message"]["content"]).strip().upper()
        return text if text in {"A", "B", "TIE"} else "TIE"

    return _judge


def run_ragas_faithfulness(records: list[dict[str, object]]) -> dict[str, float]:
    """Optional wrapper calling Ragas faithfulness (requires `pip install -e '.[eval]'`)."""
    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import faithfulness
    except ImportError as exc:
        raise ImportError("Install Ragas with: pip install -e '.[eval]'") from exc

    ds = Dataset.from_list(records)
    result = evaluate(ds, metrics=[faithfulness])
    return {"ragas_faithfulness": float(result["faithfulness"])}
