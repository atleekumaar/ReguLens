"""Multi-seed stability (3 seeds) and sequence context-length ablation (Kaggle GPU)."""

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

from src.data.grch38_fasta import download_ucsc_hg38_fasta, extract_expanded_splits
from src.data.hf_stream import CLASS_NAMES, build_streaming_dataset
from src.evaluation.metrics import compute_classification_metrics
from src.models.registry import build_sequence_model
from src.models.scgram_adapter import FocalLoss
from src.preprocessing.sequence import batch_one_hot_encode
from src.utils.device import load_config, resolve_device, set_seed


def _train_eval_one(
    model_name: str,
    seqs_tr: list[str],
    y_tr: np.ndarray,
    seqs_va: list[str],
    y_va: np.ndarray,
    seqs_te: list[str],
    y_te: np.ndarray,
    seq_len: int,
    device: torch.device,
    epochs: int = 15,
    seed: int = 42,
) -> dict:
    set_seed(seed)
    X_tr = batch_one_hot_encode(seqs_tr, seq_len)
    X_va = batch_one_hot_encode(seqs_va, seq_len)
    X_te = batch_one_hot_encode(seqs_te, seq_len)

    tr_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
        batch_size=128,
        shuffle=True,
    )
    model = build_sequence_model(model_name, n_classes=len(CLASS_NAMES), seq_length=seq_len).to(device)
    counts = np.bincount(y_tr, minlength=len(CLASS_NAMES)).astype(np.float32)
    alpha = counts.sum() / (len(CLASS_NAMES) * np.maximum(counts, 1.0))
    alpha = torch.tensor(alpha / alpha.sum() * len(CLASS_NAMES), dtype=torch.float32, device=device)

    criterion = FocalLoss(alpha=alpha, gamma=2.0)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    best_f1 = -1.0
    best_state = None
    t0 = time.time()
    for _ in range(epochs):
        model.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            if use_amp and scaler is not None:
                with torch.amp.autocast("cuda"):
                    loss = criterion(model(xb), yb)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss = criterion(model(xb), yb)
                loss.backward()
                opt.step()

        model.eval()
        with torch.no_grad():
            va_p = torch.softmax(model(torch.from_numpy(X_va).to(device)), dim=1).cpu().numpy()
        va_m = compute_classification_metrics(y_va, va_p.argmax(1), va_p, CLASS_NAMES)
        if va_m["macro_f1"] > best_f1:
            best_f1 = va_m["macro_f1"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    elapsed = time.time() - t0
    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    with torch.no_grad():
        te_p = torch.softmax(model(torch.from_numpy(X_te).to(device)), dim=1).cpu().numpy()
    te_m = compute_classification_metrics(y_te, te_p.argmax(1), te_p, CLASS_NAMES)
    return {
        "seed": seed,
        "seq_len": seq_len,
        "train_time_sec": round(elapsed, 2),
        "test_macro_f1": round(te_m["macro_f1"], 4),
        "test_auroc": round(te_m["auroc_macro"], 4),
        "test_auprc": round(te_m["auprc_macro"], 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/kaggle_gpu.yaml")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--fasta-path", default="", help="Path to hg38.fa / GRCh38 FASTA for 500/1000 bp scaling")
    ap.add_argument("--download-hg38", action="store_true", help="Download UCSC hg38.fa.gz into data/raw/ if missing")
    ap.add_argument(
        "--context-lengths",
        type=int,
        nargs="+",
        default=None,
        help="Context lengths to evaluate (default: 100 200 300, or 100 200 300 500 1000 when FASTA is supplied)",
    )
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = resolve_device(cfg)
    processed_dir = Path(cfg["data"]["processed_dir"])
    if not (processed_dir / "train.npz").exists():
        build_streaming_dataset(cfg, force=False)

    fasta_path: Path | None = Path(args.fasta_path) if args.fasta_path else None
    if fasta_path is None and args.download_hg38:
        fasta_path = download_ucsc_hg38_fasta(ROOT / "data" / "raw")

    tr = np.load(processed_dir / "train.npz", allow_pickle=True)
    va = np.load(processed_dir / "val.npz", allow_pickle=True)
    te = np.load(processed_dir / "test.npz", allow_pickle=True)

    seqs_tr, y_tr = [str(s) for s in tr["sequences"]], tr["labels"].astype(np.int64)
    seqs_va, y_va = [str(s) for s in va["sequences"]], va["labels"].astype(np.int64)
    seqs_te, y_te = [str(s) for s in te["sequences"]], te["labels"].astype(np.int64)

    # 1. Multi-seed stability (3 seeds) for lightweight_cnn and hybrid_transformer
    multiseed = {}
    for m_name in ("lightweight_cnn", "hybrid_transformer"):
        runs = [
            _train_eval_one(
                m_name, seqs_tr, y_tr, seqs_va, y_va, seqs_te, y_te,
                seq_len=300, device=device, epochs=args.epochs, seed=sd,
            )
            for sd in (42, 43, 44)
        ]
        f1s = [r["test_macro_f1"] for r in runs]
        aurocs = [r["test_auroc"] for r in runs]
        multiseed[m_name] = {
            "mean_macro_f1": round(float(np.mean(f1s)), 4),
            "std_macro_f1": round(float(np.std(f1s)), 4),
            "mean_auroc": round(float(np.mean(aurocs)), 4),
            "std_auroc": round(float(np.std(aurocs)), 4),
            "runs": runs,
        }
        print(f"[Multi-Seed {m_name}] Macro-F1={multiseed[m_name]['mean_macro_f1']:.4f} +/- {multiseed[m_name]['std_macro_f1']:.4f}")

    # 2. Context-length ablation (100..300 bp from NPZ; 500/1000 bp from raw GRCh38 FASTA)
    lengths = args.context_lengths or ([100, 200, 300, 500, 1000] if fasta_path else [100, 200, 300])
    context_ablation = {}
    for L in lengths:
        if L > 300:
            if fasta_path is None:
                print(f"[Context {L}bp] Skipping (pass --fasta-path or --download-hg38 for >300 bp)")
                continue
            exp_splits = extract_expanded_splits(processed_dir, fasta_path, target_len=L)
            s_tr, l_tr = exp_splits["train"]
            s_va, l_va = exp_splits["val"]
            s_te, l_te = exp_splits["test"]
        else:
            s_tr, l_tr, s_va, l_va, s_te, l_te = seqs_tr, y_tr, seqs_va, y_va, seqs_te, y_te

        context_ablation[f"{L}bp"] = {}
        for m_name in ("lightweight_cnn", "hybrid_transformer"):
            res = _train_eval_one(
                m_name, s_tr, l_tr, s_va, l_va, s_te, l_te,
                seq_len=L, device=device, epochs=args.epochs, seed=42,
            )
            res["n_train"] = len(s_tr)
            res["n_test"] = len(s_te)
            context_ablation[f"{L}bp"][m_name] = res
            print(f"[Context {L}bp | {m_name}] Macro-F1={res['test_macro_f1']:.4f} AUROC={res['test_auroc']:.4f}")

    out = {
        "multiseed_3x": multiseed,
        "context_length_ablation": {
            "fasta_used": str(fasta_path) if fasta_path else None,
            "results": context_ablation,
        },
    }
    out_path = ROOT / "results" / "metrics" / "multiseed_and_context_ablation.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved multi-seed & context ablation to {out_path}")


if __name__ == "__main__":
    main()
