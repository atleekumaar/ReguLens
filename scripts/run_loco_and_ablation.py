"""Multi-fold LOCO-CV (reusing scGRAM 10_loco_cv_folds) and RC-augmentation ablation."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.hf_stream import CLASS_NAMES, build_streaming_dataset
from src.evaluation.generalization import get_loco_fold_split
from src.evaluation.metrics import compute_classification_metrics
from src.models.registry import build_sequence_model
from src.models.scgram_adapter import FocalLoss
from src.preprocessing.sequence import batch_one_hot_encode, reverse_complement
from src.utils.device import load_config, resolve_device, set_seed


def _load_all_processed(processed_dir: Path):
    seqs, labels, chroms = [], [], []
    for sp in ("train", "val", "test"):
        d = np.load(processed_dir / f"{sp}.npz", allow_pickle=True)
        seqs.extend(list(d["sequences"]))
        labels.append(d["labels"])
        chroms.extend([str(c) for c in d["chroms"]])
    return seqs, np.concatenate(labels), np.array(chroms, dtype=object)


def _train_eval_subset(
    seqs_tr, y_tr, seqs_va, y_va, seqs_te, y_te,
    device: torch.device,
    seq_len: int = 300,
    epochs: int = 10,
    batch_size: int = 128,
    augment_rc: bool = True,
    seed: int = 42,
):
    set_seed(seed)
    X_tr = batch_one_hot_encode(seqs_tr, seq_len)
    if augment_rc:
        rc_seqs = [reverse_complement(s) for s in seqs_tr]
        X_tr = np.concatenate([X_tr, batch_one_hot_encode(rc_seqs, seq_len)], axis=0)
        y_tr_aug = np.concatenate([y_tr, y_tr], axis=0)
    else:
        y_tr_aug = y_tr

    X_va = batch_one_hot_encode(seqs_va, seq_len)
    X_te = batch_one_hot_encode(seqs_te, seq_len)

    tr_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr_aug)),
        batch_size=batch_size,
        shuffle=True,
    )
    model = build_sequence_model("lightweight_cnn", n_classes=len(CLASS_NAMES), seq_length=seq_len).to(device)
    counts = np.bincount(y_tr, minlength=len(CLASS_NAMES)).astype(np.float32)
    alpha = counts.sum() / (len(CLASS_NAMES) * np.maximum(counts, 1.0))
    alpha = torch.tensor(alpha / alpha.sum() * len(CLASS_NAMES), dtype=torch.float32, device=device)

    criterion = FocalLoss(alpha=alpha, gamma=2.0)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    best_f1 = -1.0
    best_state = None
    t0 = time.time()
    for _ in range(epochs):
        model.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            va_prob = torch.softmax(model(torch.from_numpy(X_va).to(device)), dim=1).cpu().numpy()
        va_m = compute_classification_metrics(y_va, va_prob.argmax(axis=1), va_prob, CLASS_NAMES)
        if va_m["macro_f1"] > best_f1:
            best_f1 = va_m["macro_f1"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    elapsed = time.time() - t0
    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    with torch.no_grad():
        te_prob = torch.softmax(model(torch.from_numpy(X_te).to(device)), dim=1).cpu().numpy()
    te_m = compute_classification_metrics(y_te, te_prob.argmax(axis=1), te_prob, CLASS_NAMES)
    return {
        "train_time_sec": round(elapsed, 2),
        "test_macro_f1": round(te_m["macro_f1"], 4),
        "test_auroc": round(te_m["auroc_macro"], 4),
        "test_auprc": round(te_m["auprc_macro"], 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/kaggle_gpu.yaml")
    ap.add_argument("--n-folds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=10)
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = resolve_device(cfg)
    processed_dir = Path(cfg["data"]["processed_dir"])
    if not (processed_dir / "train.npz").exists():
        build_streaming_dataset(cfg, force=False)

    seqs, labels, chroms = _load_all_processed(processed_dir)
    seq_len = int(cfg["data"]["seq_length"])

    loco_results = {}
    for k in range(args.n_folds):
        tr_c, va_c, te_c = get_loco_fold_split(k)
        tr_set, va_set, te_set = set(tr_c), set(va_c), set(te_c)
        tr_idx = [i for i, c in enumerate(chroms) if c in tr_set]
        va_idx = [i for i, c in enumerate(chroms) if c in va_set]
        te_idx = [i for i, c in enumerate(chroms) if c in te_set]
        res = _train_eval_subset(
            [seqs[i] for i in tr_idx], labels[tr_idx],
            [seqs[i] for i in va_idx], labels[va_idx],
            [seqs[i] for i in te_idx], labels[te_idx],
            device=device, seq_len=seq_len, epochs=args.epochs, augment_rc=True, seed=42 + k,
        )
        res["test_chroms"] = te_c
        loco_results[f"fold_{k}"] = res
        print(f"[LOCO fold {k} {te_c}] Macro-F1={res['test_macro_f1']:.4f} AUROC={res['test_auroc']:.4f}")

    # Ablation on Fold 0: RC augmentation ON vs OFF
    tr_c, va_c, te_c = get_loco_fold_split(0)
    tr_set, va_set, te_set = set(tr_c), set(va_c), set(te_c)
    tr_idx = [i for i, c in enumerate(chroms) if c in tr_set]
    va_idx = [i for i, c in enumerate(chroms) if c in va_set]
    te_idx = [i for i, c in enumerate(chroms) if c in te_set]
    no_rc = _train_eval_subset(
        [seqs[i] for i in tr_idx], labels[tr_idx],
        [seqs[i] for i in va_idx], labels[va_idx],
        [seqs[i] for i in te_idx], labels[te_idx],
        device=device, seq_len=seq_len, epochs=args.epochs, augment_rc=False, seed=42,
    )

    f1s = [r["test_macro_f1"] for r in loco_results.values()]
    aurocs = [r["test_auroc"] for r in loco_results.values()]
    summary = {
        "loco_cv": {
            "n_folds": args.n_folds,
            "mean_macro_f1": round(float(np.mean(f1s)), 4),
            "std_macro_f1": round(float(np.std(f1s)), 4),
            "mean_auroc": round(float(np.mean(aurocs)), 4),
            "std_auroc": round(float(np.std(aurocs)), 4),
            "folds": loco_results,
        },
        "ablation_fold0": {
            "with_rc_aug": loco_results["fold_0"],
            "without_rc_aug": no_rc,
        },
    }
    out_path = Path("results/loco_ablation_summary.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved LOCO-CV & ablation summary to {out_path}")


if __name__ == "__main__":
    main()
