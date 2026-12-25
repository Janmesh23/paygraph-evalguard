"""Train a PyTorch Geometric GraphSAGE fraud detector on IEEE-CIS CSV data.

Install dependencies first:
    pip install -e ".[ml]"

Usage:
    python3 paygraph/scripts/train_pyg_graphsage.py --csv data/raw/train_transaction.csv --epochs 20
"""

from __future__ import annotations

import argparse
from collections import defaultdict

from paygraph.data import load_ieee_cis_csv, temporal_split
from paygraph.models import (
    average_precision_score_simple,
    build_pyg_graphsage_encoder,
    extract_tabular_features,
    recall_at_fpr,
)


def _build_shared_entity_edges(records) -> tuple[list[int], list[int]]:
    """Connect transactions sharing the same card/device/email inside bounded windows."""
    buckets: dict[str, list[int]] = defaultdict(list)
    for idx, rec in enumerate(records):
        buckets[f"card:{rec.card_id}"].append(idx)
        buckets[f"dev:{rec.device_id}"].append(idx)

    src, dst = [], []
    for members in buckets.values():
        # Cap high-degree hubs to prevent quadratic edge blow-up
        capped = members[-25:]
        for i in range(len(capped) - 1):
            a, b = capped[i], capped[i + 1]
            src.extend([a, b])
            dst.extend([b, a])
    return src, dst


def main() -> None:
    parser = argparse.ArgumentParser(description="Train GraphSAGE on IEEE-CIS transaction data.")
    parser.add_argument("--csv", required=True, help="Path to IEEE-CIS train_transaction.csv")
    parser.add_argument("--limit", type=int, default=50000, help="Row limit for dev runs")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--out", default="checkpoints/graphsage_ieee_cis.pt")
    args = parser.parse_args()

    try:
        import torch
        import torch.nn.functional as F
    except ImportError as exc:
        raise SystemExit("Install PyTorch & PyG first: pip install -e '.[ml]'") from exc

    records = load_ieee_cis_csv(args.csv, limit=args.limit)
    train_rows, val_rows, test_rows = temporal_split(records)
    ordered = train_rows + val_rows + test_rows

    x = torch.tensor([extract_tabular_features(r) for r in ordered], dtype=torch.float32)
    y = torch.tensor([r.is_fraud for r in ordered], dtype=torch.float32)
    src, dst = _build_shared_entity_edges(ordered)
    edge_index = torch.tensor([src, dst], dtype=torch.long)

    n_train = len(train_rows)
    n_val = n_train + len(val_rows)
    train_mask = torch.zeros(len(ordered), dtype=torch.bool)
    train_mask[:n_train] = True

    pos = max(float(y[train_mask].sum().item()), 1.0)
    neg = max(float((train_mask.sum() - pos).item()), 1.0)
    pos_weight = torch.tensor([neg / pos], dtype=torch.float32)

    model = build_pyg_graphsage_encoder(in_channels=x.shape[1], hidden_channels=64, out_channels=1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(x, edge_index)
        loss = F.binary_cross_entropy_with_logits(logits[train_mask], y[train_mask], pos_weight=pos_weight)
        loss.backward()
        optimizer.step()
        if epoch % 5 == 0 or epoch == args.epochs:
            model.eval()
            with torch.no_grad():
                probs = torch.sigmoid(model(x, edge_index)).cpu().tolist()
            val_y = [r.is_fraud for r in val_rows]
            val_p = probs[n_train:n_val]
            print(
                f"epoch={epoch:02d} loss={loss.item():.4f} "
                f"val_pr_auc={average_precision_score_simple(val_y, val_p):.4f}"
            )

    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(x, edge_index)).cpu().tolist()
    test_y = [r.is_fraud for r in test_rows]
    test_p = probs[n_val:]
    print(
        f"TEST pr_auc={average_precision_score_simple(test_y, test_p):.4f} "
        f"recall@1%fpr={recall_at_fpr(test_y, test_p, max_fpr=0.01):.4f}"
    )
    torch.save(model.state_dict(), args.out)
    print(f"Saved checkpoint to {args.out}")


if __name__ == "__main__":
    main()
