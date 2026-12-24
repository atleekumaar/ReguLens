"""Train RC-augmented SequenceOnlyHybridTransformer on DeepSTARR (Dev vs. Hk enhancers)."""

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

TASKS = ["Dev", "Hk"]
TARGET_COLS = ["Dev_log2_enrichment", "Hk_log2_enrichment"]


def rc_onehot(x: torch.Tensor) -> torch.Tensor:
    return torch.flip(x, dims=[1, 2])


def load_deepstarr_split(
    split: str,
    seq_length: int = 249,
    max_samples: int | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    ds = load_dataset("GenerTeam/DeepSTARR-enhancer-activity", split=split, streaming=True)
    seqs: List[str] = []
    targets: List[List[float]] = []
    for row in ds:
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
    return batch_one_hot_encode(seqs, seq_length), np.asarray(targets, dtype=np.float32)


@torch.no_grad()
def predict_deepstarr(model: nn.Module, X: np.ndarray, device: torch.device, batch_size: int = 512) -> np.ndarray:
    model.eval()
    preds = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[i : i + batch_size]).to(device)
        preds.append((0.5 * (model(xb) + model(rc_onehot(xb)))).cpu().numpy())
    return np.concatenate(preds, axis=0)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, object]:
    out: Dict[str, Dict[str, float]] = {}
    prs, srs = [], []
    for i, name in enumerate(TASKS):
        pr, _ = pearsonr(y_true[:, i], y_pred[:, i])
        sr, _ = spearmanr(y_true[:, i], y_pred[:, i])
        rmse = float(np.sqrt(np.mean((y_true[:, i] - y_pred[:, i]) ** 2)))
        out[name] = {"pearson_r": round(float(pr), 4), "spearman_r": round(float(sr), 4), "rmse": round(rmse, 4)}
        prs.append(float(pr))
        srs.append(float(sr))
    diff_r, _ = pearsonr(y_true[:, 0] - y_true[:, 1], y_pred[:, 0] - y_pred[:, 1])
    return {
        "mean_pearson_r": round(float(np.mean(prs)), 4),
        "mean_spearman_r": round(float(np.mean(srs)), 4),
        "dev_vs_hk_diff_pearson_r": round(float(diff_r), 4),
        "per_task": out,
    }


def main() -> None:
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/kaggle_gpu.yaml")
    ap.add_argument("--model", default="hybrid_transformer")
    ap.add_argument("--seq-length", type=int, default=249)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cfg = load_config(args.config) if Path(args.config).exists() else {"device": "auto"}
    set_seed(args.seed)
    device = resolve_device(cfg)

    t0 = time.time()
    X_train, y_train = load_deepstarr_split("train", args.seq_length)
    X_val, y_val = load_deepstarr_split("validation", args.seq_length)
    X_test, y_test = load_deepstarr_split("test", args.seq_length)
    print(f"[DeepSTARR] train={len(X_train)}, val={len(X_val)}, test={len(X_test)} in {time.time() - t0:.1f}s")

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=args.batch_size,
        shuffle=True,
    )
    model = build_sequence_model(args.model, n_classes=2, seq_length=args.seq_length).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.SmoothL1Loss(beta=0.5)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_dir = ROOT / "results" / "checkpoints" / f"deepstarr_{args.model}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path = ckpt_dir / "best.pt"
    best_val_r = -1.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, n_seen = 0.0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            if torch.rand(1).item() < 0.5:
                xb = rc_onehot(xb)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = criterion(model(xb), yb)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.item()) * len(xb)
            n_seen += len(xb)
        scheduler.step()

        val_preds = predict_deepstarr(model, X_val, device, batch_size=args.batch_size)
        val_m = compute_metrics(y_val, val_preds)
        val_r = float(val_m["mean_pearson_r"])
        print(
            f"Epoch {epoch:02d}/{args.epochs} | loss={total_loss/max(1,n_seen):.4f} | "
            f"val_r={val_r:.4f} (Dev={val_m['per_task']['Dev']['pearson_r']:.4f}, "
            f"Hk={val_m['per_task']['Hk']['pearson_r']:.4f})"
        )
        if val_r > best_val_r:
            best_val_r = val_r
            torch.save({"model_name": args.model, "seq_length": args.seq_length, "model_state_dict": model.state_dict()}, best_path)

    best_ckpt = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(best_ckpt["model_state_dict"])
    test_preds = predict_deepstarr(model, X_test, device, batch_size=args.batch_size)
    test_m = compute_metrics(y_test, test_preds)

    out_path = ROOT / "results" / "metrics" / "deepstarr_eval.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset": "GenerTeam/DeepSTARR-enhancer-activity",
                "model": args.model,
                "seq_length": args.seq_length,
                "n_train": int(len(X_train)),
                "n_val": int(len(X_val)),
                "n_test": int(len(X_test)),
                "best_val_mean_pearson_r": round(best_val_r, 4),
                "test_metrics": test_m,
            },
            f,
            indent=2,
        )
    print(json.dumps(test_m, indent=2))


if __name__ == "__main__":
    main()
