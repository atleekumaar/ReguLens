"""Fine-tune SequenceOnlyHybridTransformer on cell-type-specific wet-lab MPRA
activity (HuggingFaceBio/malinois-mpra-regression: K562, HepG2, SK-N-SH).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from datasets import load_dataset
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.registry import build_sequence_model
from src.preprocessing.sequence import (
    batch_one_hot_encode,
    center_crop_or_pad,
    validate_dna_sequence,
)
from src.utils.device import load_config, resolve_device, set_seed

CELL_TYPES = ["K562", "HepG2", "SKNSH"]
TARGET_COLS = ["K562_log2FC", "HepG2_log2FC", "SKNSH_log2FC"]


def load_mpra_split(
    split: str,
    seq_length: int,
    max_samples: int | None,
    filter_low_se: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Stream malinois-mpra-regression split and return (X_onehot, y_log2fc)."""
    ds = load_dataset("HuggingFaceBio/malinois-mpra-regression", split=split, streaming=True)
    seqs: List[str] = []
    targets: List[List[float]] = []

    for row in ds:
        if filter_low_se and not bool(row.get("all_se_le_1", True)):
            continue
        try:
            clean = validate_dna_sequence(row["sequence"], min_len=50)
            vals = [float(row[c]) for c in TARGET_COLS]
            if not all(np.isfinite(vals)):
                continue
            seqs.append(center_crop_or_pad(clean, seq_length))
            targets.append(vals)
        except (ValueError, KeyError, TypeError):
            continue
        if max_samples is not None and len(seqs) >= max_samples:
            break

    X = batch_one_hot_encode(seqs, seq_length)
    y = np.asarray(targets, dtype=np.float32)
    return X, y


@torch.no_grad()
def predict_mpra(
    model: nn.Module,
    X: np.ndarray,
    device: torch.device,
    batch_size: int = 512,
) -> np.ndarray:
    """Run batched inference returning (N, 3) predicted log2FC."""
    model.eval()
    preds = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[i : i + batch_size]).to(device)
        preds.append(model(xb).cpu().numpy())
    return np.concatenate(preds, axis=0)


def compute_mpra_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, object]:
    """Compute per-cell-type Pearson/Spearman/RMSE and HepG2-vs-K562 specificity."""
    per_cell: Dict[str, Dict[str, float]] = {}
    pearsons = []
    spearmans = []

    for idx, cell in enumerate(CELL_TYPES):
        yt = y_true[:, idx]
        yp = y_pred[:, idx]
        pr, pp = pearsonr(yt, yp)
        sr, sp = spearmanr(yt, yp)
        rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
        per_cell[cell] = {
            "pearson_r": round(float(pr), 4),
            "pearson_p": float(pp),
            "spearman_r": round(float(sr), 4),
            "spearman_p": float(sp),
            "rmse": round(rmse, 4),
        }
        pearsons.append(float(pr))
        spearmans.append(float(sr))

    # Cell-type specificity: HepG2 (idx=1) minus K562 (idx=0)
    diff_true = y_true[:, 1] - y_true[:, 0]
    diff_pred = y_pred[:, 1] - y_pred[:, 0]
    diff_r, _ = pearsonr(diff_true, diff_pred)
    diff_rho, _ = spearmanr(diff_true, diff_pred)

    # Binary specificity AUROC on strongly differential elements (|HepG2 - K562| >= 1.0)
    spec_mask = np.abs(diff_true) >= 1.0
    spec_auroc = None
    if int(spec_mask.sum()) >= 50:
        y_spec = (diff_true[spec_mask] > 0).astype(np.int64)
        if len(np.unique(y_spec)) == 2:
            spec_auroc = round(float(roc_auc_score(y_spec, diff_pred[spec_mask])), 4)

    return {
        "mean_pearson_r": round(float(np.mean(pearsons)), 4),
        "mean_spearman_r": round(float(np.mean(spearmans)), 4),
        "per_cell": per_cell,
        "hepg2_vs_k562_specificity": {
            "diff_pearson_r": round(float(diff_r), 4),
            "diff_spearman_r": round(float(diff_rho), 4),
            "differential_n": int(spec_mask.sum()),
            "differential_auroc": spec_auroc,
        },
    }


def main() -> None:
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/kaggle_gpu.yaml")
    ap.add_argument("--model", default="hybrid_transformer")
    ap.add_argument("--seq-length", type=int, default=200)
    ap.add_argument("--max-train", type=int, default=150000)
    ap.add_argument("--max-val", type=int, default=20000)
    ap.add_argument("--max-test", type=int, default=20000)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-filter-se", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config) if Path(args.config).exists() else {"device": "auto"}
    set_seed(args.seed)
    device = resolve_device(cfg)
    print(f"[MPRA Train] Device: {device} | Model: {args.model} | SeqLen: {args.seq_length}")

    t0 = time.time()
    filter_se = not args.no_filter_se
    X_train, y_train = load_mpra_split("train", args.seq_length, args.max_train, filter_se)
    X_val, y_val = load_mpra_split("validation", args.seq_length, args.max_val, filter_se)
    X_test, y_test = load_mpra_split("test", args.seq_length, args.max_test, filter_se)
    print(
        f"[MPRA Data] train={len(X_train)}, val={len(X_val)}, test={len(X_test)} "
        f"loaded in {time.time() - t0:.1f}s"
    )

    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)

    model = build_sequence_model(args.model, n_classes=3, seq_length=args.seq_length).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.SmoothL1Loss(beta=0.5)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_dir = ROOT / "results" / "checkpoints" / f"mpra_{args.model}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path = ckpt_dir / "best.pt"

    best_val_r = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        n_seen = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                preds = model(xb)
                loss = criterion(preds, yb)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.item()) * len(xb)
            n_seen += len(xb)
        scheduler.step()

        val_preds = predict_mpra(model, X_val, device, batch_size=args.batch_size)
        val_metrics = compute_mpra_metrics(y_val, val_preds)
        val_r = float(val_metrics["mean_pearson_r"])
        train_loss = total_loss / max(1, n_seen)
        history.append({"epoch": epoch, "train_loss": round(train_loss, 5), "val_mean_pearson_r": val_r})

        print(
            f"Epoch {epoch:02d}/{args.epochs} | loss={train_loss:.4f} | "
            f"val_mean_r={val_r:.4f} | K562={val_metrics['per_cell']['K562']['pearson_r']:.4f} "
            f"HepG2={val_metrics['per_cell']['HepG2']['pearson_r']:.4f} "
            f"SKNSH={val_metrics['per_cell']['SKNSH']['pearson_r']:.4f}"
        )

        if val_r > best_val_r:
            best_val_r = val_r
            torch.save(
                {
                    "model_name": args.model,
                    "seq_length": args.seq_length,
                    "cell_types": CELL_TYPES,
                    "epoch": epoch,
                    "val_mean_pearson_r": val_r,
                    "model_state_dict": model.state_dict(),
                },
                best_path,
            )

    # Evaluate best checkpoint on held-out test set
    best_ckpt = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(best_ckpt["model_state_dict"])
    test_preds = predict_mpra(model, X_test, device, batch_size=args.batch_size)
    test_metrics = compute_mpra_metrics(y_test, test_preds)

    out_path = ROOT / "results" / "metrics" / "mpra_finetune_eval.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": "HuggingFaceBio/malinois-mpra-regression",
        "model": args.model,
        "seq_length": args.seq_length,
        "cell_types": CELL_TYPES,
        "n_train": int(len(X_train)),
        "n_val": int(len(X_val)),
        "n_test": int(len(X_test)),
        "best_val_mean_pearson_r": round(best_val_r, 4),
        "test_metrics": test_metrics,
        "history": history,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"\n[MPRA Test Summary] Saved to {out_path}")
    print(json.dumps(test_metrics, indent=2))


if __name__ == "__main__":
    main()
