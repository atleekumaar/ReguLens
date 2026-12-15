"""Resumable trainer with strict device policy, AMP (Kaggle GPU only), and memory tracking."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import psutil
import torch
from torch.utils.data import DataLoader

from src.data.hf_stream import CLASS_NAMES, SequenceDataset
from src.evaluation.metrics import compute_classification_metrics
from src.models.registry import build_sequence_model, count_parameters
from src.models.scgram_adapter import FocalLoss


@torch.no_grad()
def evaluate_loader(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    """Evaluate a sequence model on a DataLoader."""
    model.eval()
    probs_list = []
    labels_list = []
    for x, y in loader:
        logits = model(x.to(device))
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        probs_list.append(probs)
        labels_list.append(y.numpy())
    y_prob = np.concatenate(probs_list, axis=0)
    y_true = np.concatenate(labels_list, axis=0)
    y_pred = y_prob.argmax(axis=1)
    return compute_classification_metrics(y_true, y_pred, y_prob, CLASS_NAMES), y_prob, y_true


def _get_peak_memory_mb(device: torch.device) -> float:
    if device.type == "cuda":
        return float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
    proc = psutil.Process()
    return float(proc.memory_info().rss / (1024 ** 2))


def train_and_evaluate(
    model_name: str,
    cfg: Dict[str, Any],
    device: torch.device,
    processed_dir: Path,
    epochs_override: int | None = None,
    resume: bool = False,
) -> Dict[str, Any]:
    """Train a registered sequence model with checkpointing and return metrics."""
    seq_len = int(cfg["data"]["seq_length"])
    tr_cfg = cfg["training"]
    batch_size = int(tr_cfg["batch_size"])
    epochs = int(epochs_override if epochs_override is not None else tr_cfg["epochs"])
    num_workers = int(tr_cfg.get("num_workers", 0))

    # AMP is strictly restricted to Kaggle CUDA; never enabled on CPU.
    use_amp = bool(tr_cfg.get("use_amp", False)) and device.type == "cuda"

    train_ds = SequenceDataset(processed_dir / "train.npz", seq_length=seq_len, augment_rc=True)
    val_ds = SequenceDataset(processed_dir / "val.npz", seq_length=seq_len, augment_rc=False)
    test_ds = SequenceDataset(processed_dir / "test.npz", seq_length=seq_len, augment_rc=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    model = build_sequence_model(model_name, n_classes=len(CLASS_NAMES), seq_length=seq_len).to(device)
    n_params = count_parameters(model)

    counts = np.bincount(train_ds.labels.numpy(), minlength=len(CLASS_NAMES)).astype(np.float32)
    alpha = counts.sum() / (len(CLASS_NAMES) * np.maximum(counts, 1.0))
    alpha = torch.tensor(alpha / alpha.sum() * len(CLASS_NAMES), dtype=torch.float32, device=device)

    criterion = FocalLoss(alpha=alpha, gamma=2.0)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(tr_cfg["learning_rate"]),
        weight_decay=float(tr_cfg["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    ckpt_dir = Path(tr_cfg["checkpoint_dir"]) / model_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt = ckpt_dir / "last.pt"
    best_ckpt = ckpt_dir / "best.pt"

    start_epoch = 1
    best_val_f1 = -1.0
    history = []

    if resume and last_ckpt.exists():
        state = torch.load(last_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        start_epoch = int(state["epoch"]) + 1
        best_val_f1 = float(state["best_val_f1"])
        history = list(state.get("history", []))
        print(f"[{model_name}] Resumed from epoch {start_epoch - 1} (best_val_f1={best_val_f1:.4f})")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.time()
    for epoch in range(start_epoch, epochs + 1):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            if use_amp and scaler is not None:
                with torch.amp.autocast("cuda"):
                    logits = model(x)
                    loss = criterion(logits, y)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(x)
                loss = criterion(logits, y)
                loss.backward()
                optimizer.step()
            total_loss += float(loss.item()) * x.size(0)

        scheduler.step()
        val_metrics, _, _ = evaluate_loader(model, val_loader, device)
        row = {
            "epoch": epoch,
            "train_loss": round(total_loss / len(train_ds), 4),
            "val_macro_f1": round(val_metrics["macro_f1"], 4),
            "val_auroc": round(val_metrics["auroc_macro"], 4),
        }
        history.append(row)
        print(
            f"[{model_name}] Epoch {epoch}/{epochs} | loss={row['train_loss']:.4f} "
            f"| val_macro_f1={val_metrics['macro_f1']:.4f} | val_auroc={val_metrics['auroc_macro']:.4f}"
        )

        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            torch.save(
                {"model_state_dict": model.state_dict(), "epoch": epoch, "val_macro_f1": best_val_f1},
                best_ckpt,
            )

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "epoch": epoch,
                "best_val_f1": best_val_f1,
                "history": history,
            },
            last_ckpt,
        )

    elapsed = time.time() - t0
    peak_mem_mb = _get_peak_memory_mb(device)

    best_state = torch.load(best_ckpt, map_location=device, weights_only=True)
    model.load_state_dict(best_state["model_state_dict"])

    val_metrics, val_prob, val_labels = evaluate_loader(model, val_loader, device)
    test_metrics, test_prob, test_labels = evaluate_loader(model, test_loader, device)

    np.savez_compressed(
        ckpt_dir / "preds.npz",
        val_prob=val_prob,
        val_labels=val_labels,
        test_prob=test_prob,
        test_labels=test_labels,
    )

    return {
        "model": model_name,
        "n_params": n_params,
        "epochs": epochs,
        "device": str(device),
        "use_amp": use_amp,
        "train_time_sec": round(elapsed, 2),
        "peak_memory_mb": round(peak_mem_mb, 2),
        "history": history,
        "val": val_metrics,
        "test": test_metrics,
    }
