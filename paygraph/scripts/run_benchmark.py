"""Compare tabular-only vs. graph-augmented risk models on synthetic temporal splits.

Usage:
    PYTHONPATH=paygraph/src:evalguard/src python3 paygraph/scripts/run_benchmark.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from evalguard.metrics import percentile
from evalguard.responsible_ai import expected_calibration_error
from paygraph.data import TransactionRecord, generate_synthetic_transactions, temporal_split
from paygraph.graph_builder import build_transaction_graph
from paygraph.models import (
    LogisticRiskModel,
    average_precision_score_simple,
    extract_graph_features,
    extract_tabular_features,
    recall_at_fpr,
    roc_auc_simple,
)


def _add_early_fraud_rings(records: list[TransactionRecord], seed: int = 99) -> list[TransactionRecord]:
    """Ensure train, val, and test temporal windows all contain distinct fraud rings."""
    from datetime import datetime, timedelta, timezone
    import random

    rng = random.Random(seed)
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    extra: list[TransactionRecord] = []
    # 3 rings placed strictly inside train (d<108), val (108<=d<144), and test (d>=144)
    # Tabular fields deliberately mirror normal orders so only graph structure separates rings.
    ring_offsets = [(30, "train_ring"), (125, "val_ring"), (162, "test_ring")]
    domains = ["gmail.com", "outlook.com", "yahoo.com"]
    for day_offset, prefix in ring_offsets:
        ring_ts = start + timedelta(days=day_offset)
        for j in range(6):
            extra.append(
                TransactionRecord(
                    transaction_id=f"tx_{prefix}_{j:02d}",
                    transaction_ts=ring_ts + timedelta(minutes=12 * j),
                    consumer_id=f"cust_{prefix}_{j % 3}",
                    merchant_id=f"merch_{prefix}",
                    card_id=f"card_{prefix}_{j:02d}",
                    device_id=f"dev_{prefix}",
                    ip_hash=f"ip_{prefix}",
                    email_domain=rng.choice(domains),
                    amount_usd=round(rng.uniform(140.0, 260.0), 2),
                    is_fraud=1,
                    segment_bucket="new_seller" if j % 2 == 0 else "established_smb",
                    dispute_text="Item not received; rapid card rotation.",
                )
            )
    # Hard negatives: legitimate high-ticket single-device purchases across train, val, and test
    for k in range(24):
        day = 10 + (k * 7) % 168
        extra.append(
            TransactionRecord(
                transaction_id=f"tx_legit_hi_{k:02d}",
                transaction_ts=start + timedelta(days=day, hours=3),
                consumer_id=f"cust_hi_{k:02d}",
                merchant_id=f"merch_est_{k % 6}",
                card_id=f"card_hi_{k:02d}",
                device_id=f"dev_hi_{k:02d}",
                ip_hash=f"ip_hi_{k:02d}",
                email_domain="proton.me" if k % 3 == 0 else "gmail.com",
                amount_usd=round(rng.uniform(550.0, 1200.0), 2),
                is_fraud=0,
                segment_bucket="new_seller" if k % 2 == 0 else "established_smb",
            )
        )
    merged = list(records) + extra
    merged.sort(key=lambda r: r.transaction_ts)
    return merged


def _eval_model(name: str, y_true: list[int], y_prob: list[float], latencies_ms: list[float]) -> dict[str, object]:
    return {
        "model": name,
        "pr_auc": average_precision_score_simple(y_true, y_prob),
        "roc_auc": roc_auc_simple(y_true, y_prob),
        "recall_at_1pct_fpr": recall_at_fpr(y_true, y_prob, max_fpr=0.01),
        "recall_at_5pct_fpr": recall_at_fpr(y_true, y_prob, max_fpr=0.05),
        "ece": expected_calibration_error(y_true, y_prob, num_bins=10),
        "latency_p50_ms": percentile(latencies_ms, 50.0),
        "latency_p95_ms": percentile(latencies_ms, 95.0),
    }


def main() -> None:
    base = generate_synthetic_transactions(count=360, seed=42, fraud_ring_size=0)
    records = _add_early_fraud_rings(base)
    train_rows, val_rows, test_rows = temporal_split(records, train_frac=0.60, val_frac=0.20)
    graph = build_transaction_graph(records)

    y_train = [r.is_fraud for r in train_rows]
    y_test = [r.is_fraud for r in test_rows]

    # 1. Tabular-only logistic baseline
    x_tab_train = [extract_tabular_features(r) for r in train_rows]
    tab_model = LogisticRiskModel()
    tab_model.fit(x_tab_train, y_train, epochs=300, lr=0.4)
    tab_probs: list[float] = []
    tab_lat: list[float] = []
    for r in test_rows:
        t0 = time.perf_counter()
        tab_probs.extend(tab_model.predict_proba([extract_tabular_features(r)]))
        tab_lat.append((time.perf_counter() - t0) * 1000.0)

    # 2. Graph-augmented logistic model
    x_grp_train = [extract_graph_features(r, graph) for r in train_rows]
    grp_model = LogisticRiskModel()
    grp_model.fit(x_grp_train, y_train, epochs=300, lr=0.4)
    grp_probs: list[float] = []
    grp_lat: list[float] = []
    for r in test_rows:
        t0 = time.perf_counter()
        grp_probs.extend(grp_model.predict_proba([extract_graph_features(r, graph)]))
        grp_lat.append((time.perf_counter() - t0) * 1000.0)

    results = [
        _eval_model("tabular_logistic_baseline", y_test, tab_probs, tab_lat),
        _eval_model("graph_augmented_logistic", y_test, grp_probs, grp_lat),
    ]

    report = {
        "mode": "synthetic_temporal_benchmark",
        "disclaimer": (
            "Measured on deterministic synthetic data with planted fraud rings and hard negatives. "
            "Run train_pyg_graphsage.py on Kaggle IEEE-CIS CSV for full-scale benchmarks."
        ),
        "split_sizes": {"train": len(train_rows), "val": len(val_rows), "test": len(test_rows)},
        "test_fraud_positives": sum(y_test),
        "results": results,
    }

    out_dir = Path("reports/generated")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "paygraph_benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
