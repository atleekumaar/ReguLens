"""Phase 2 runner: stream HF dataset, build chromosome-disjoint splits, and run baselines."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.hf_stream import CLASS_NAMES, SequenceDataset, build_streaming_dataset
from src.evaluation.metrics import compute_classification_metrics
from src.models.scgram_adapter import (
    FocalLoss,
    SequenceOnlyScGRAMCNN,
    count_parameters,
)
from src.preprocessing.sequence import compute_kmer_frequencies
from src.utils.device import load_config, resolve_device, set_seed


def run_classical_kmer_baseline(processed_dir: Path, seed: int) -> dict:
    """Train and evaluate a 5-mer canonical LogisticRegression baseline."""
    tr = np.load(processed_dir / "train.npz", allow_pickle=True)
    va = np.load(processed_dir / "val.npz", allow_pickle=True)
    te = np.load(processed_dir / "test.npz", allow_pickle=True)

    t0 = time.time()
    X_tr = compute_kmer_frequencies(list(tr["sequences"]), k=5, canonical=True)
    X_va = compute_kmer_frequencies(list(va["sequences"]), k=5, canonical=True)
    X_te = compute_kmer_frequencies(list(te["sequences"]), k=5, canonical=True)

    clf = LogisticRegression(
        max_iter=500,
        class_weight="balanced",
        random_state=seed,
    )
    clf.fit(X_tr, tr["labels"])
    elapsed = time.time() - t0

    val_prob = clf.predict_proba(X_va)
    val_pred = val_prob.argmax(axis=1)
    test_prob = clf.predict_proba(X_te)
    test_pred = test_prob.argmax(axis=1)

    return {
        "model": "classical_5mer_logreg",
        "n_features": int(X_tr.shape[1]),
        "train_time_sec": round(elapsed, 2),
        "val": compute_classification_metrics(va["labels"], val_pred, val_prob, CLASS_NAMES),
        "test": compute_classification_metrics(te["labels"], test_pred, test_prob, CLASS_NAMES),
    }


def run_scgram_cnn_baseline(cfg: dict, device: torch.device, processed_dir: Path) -> dict:
    """Train and evaluate SequenceOnlyScGRAMCNN on the configured device."""
    seq_len = int(cfg["data"]["seq_length"])
    tr_cfg = cfg["training"]
    batch_size = int(tr_cfg["batch_size"])
    epochs = int(tr_cfg["epochs"])

    train_ds = SequenceDataset(processed_dir / "train.npz", seq_length=seq_len, augment_rc=True)
    val_ds = SequenceDataset(processed_dir / "val.npz", seq_length=seq_len, augment_rc=False)
    test_ds = SequenceDataset(processed_dir / "test.npz", seq_length=seq_len, augment_rc=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = SequenceOnlyScGRAMCNN(n_classes=len(CLASS_NAMES), seq_length=seq_len).to(device)
    n_params = count_parameters(model)

    # Inverse-frequency class weights for FocalLoss
    counts = np.bincount(train_ds.labels.numpy(), minlength=len(CLASS_NAMES)).astype(np.float32)
    alpha = (counts.sum() / (len(CLASS_NAMES) * np.maximum(counts, 1.0)))
    alpha = torch.tensor(alpha / alpha.sum() * len(CLASS_NAMES), dtype=torch.float32, device=device)

    criterion = FocalLoss(alpha=alpha, gamma=2.0)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(tr_cfg["learning_rate"]),
        weight_decay=float(tr_cfg["weight_decay"]),
    )

    ckpt_dir = Path(tr_cfg["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_val_f1 = -1.0
    best_ckpt = ckpt_dir / "scgram_cnn_best.pt"

    t0 = time.time()
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * x.size(0)

        val_metrics, _, _ = _eval_loader(model, val_loader, device)
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(total_loss / len(train_ds), 4),
                "val_macro_f1": round(val_metrics["macro_f1"], 4),
                "val_auroc": round(val_metrics["auroc_macro"], 4),
            }
        )
        print(
            f"[Epoch {epoch}/{epochs}] loss={history[-1]['train_loss']:.4f} "
            f"val_macro_f1={val_metrics['macro_f1']:.4f} "
            f"val_auroc={val_metrics['auroc_macro']:.4f}"
        )
        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            torch.save(
                {"model_state_dict": model.state_dict(), "epoch": epoch, "val_macro_f1": best_val_f1},
                best_ckpt,
            )

    elapsed = time.time() - t0
    ckpt = torch.load(best_ckpt, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])

    val_metrics, val_prob, val_labels = _eval_loader(model, val_loader, device)
    test_metrics, test_prob, test_labels = _eval_loader(model, test_loader, device)

    # Save validation & test probabilities for downstream calibration (no test leakage)
    np.savez_compressed(
        ckpt_dir / "scgram_cnn_preds.npz",
        val_prob=val_prob,
        val_labels=val_labels,
        test_prob=test_prob,
        test_labels=test_labels,
    )

    return {
        "model": "scgram_cnn_seq_only",
        "n_params": n_params,
        "epochs": epochs,
        "train_time_sec": round(elapsed, 2),
        "history": history,
        "val": val_metrics,
        "test": test_metrics,
    }


@torch.no_grad()
def _eval_loader(model, loader, device):
    model.eval()
    all_probs = []
    all_labels = []
    for x, y in loader:
        logits = model(x.to(device))
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        all_probs.append(probs)
        all_labels.append(y.numpy())
    y_prob = np.concatenate(all_probs, axis=0)
    y_true = np.concatenate(all_labels, axis=0)
    y_pred = y_prob.argmax(axis=1)
    return compute_classification_metrics(y_true, y_pred, y_prob, CLASS_NAMES), y_prob, y_true


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/local_cpu.yaml")
    ap.add_argument("--force-rebuild", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg.get("seed", 42)))
    device = resolve_device(cfg)

    print("Building/loading HF streaming dataset...")
    provenance = build_streaming_dataset(cfg, force=args.force_rebuild)
    print(json.dumps(provenance["splits"], indent=2))

    processed_dir = Path(cfg["data"]["processed_dir"])
    classical_res = run_classical_kmer_baseline(processed_dir, seed=int(cfg.get("seed", 42)))
    print(
        f"[Classical 5-mer LogReg] Test Macro-F1={classical_res['test']['macro_f1']:.4f}, "
        f"AUROC={classical_res['test']['auroc_macro']:.4f}, "
        f"AUPRC={classical_res['test']['auprc_macro']:.4f}"
    )

    cnn_res = run_scgram_cnn_baseline(cfg, device, processed_dir)
    print(
        f"[scGRAM Seq-Only CNN] Test Macro-F1={cnn_res['test']['macro_f1']:.4f}, "
        f"AUROC={cnn_res['test']['auroc_macro']:.4f}, "
        f"AUPRC={cnn_res['test']['auprc_macro']:.4f}"
    )

    out_path = Path("results/phase2_baseline_metrics.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {"provenance": provenance, "classical": classical_res, "scgram_cnn": cnn_res},
            f,
            indent=2,
        )
    print(f"Saved Phase 2 metrics to {out_path}")


if __name__ == "__main__":
    main()
