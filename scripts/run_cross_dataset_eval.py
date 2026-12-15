"""Zero-shot cross-dataset evaluation on GenomicBenchmarks human_enhancers_ensembl."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from sklearn.metrics import average_precision_score, roc_auc_score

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


def main() -> None:
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/kaggle_gpu.yaml")
    ap.add_argument("--hf-dataset", default="katarinagresova/Genomic_Benchmarks_human_enhancers_ensembl")
    ap.add_argument("--max-samples", type=int, default=4000)
    ap.add_argument("--models", nargs="+", default=["scgram_cnn", "lightweight_cnn", "hybrid_transformer"])
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg.get("seed", 42)))
    device = resolve_device(cfg)
    seq_len = int(cfg["data"]["seq_length"])

    ds = load_dataset(args.hf_dataset, split="test", streaming=True)
    max_per_class = max(1, args.max_samples // 2)
    seqs_by_cls = {0: [], 1: []}
    for row in ds:
        lbl = int(row["label"])
        if lbl not in (0, 1) or len(seqs_by_cls[lbl]) >= max_per_class:
            continue
        try:
            clean = validate_dna_sequence(row["seq"], min_len=20)
            seqs_by_cls[lbl].append(center_crop_or_pad(clean, seq_len))
        except ValueError:
            continue
        if len(seqs_by_cls[0]) >= max_per_class and len(seqs_by_cls[1]) >= max_per_class:
            break

    seqs = seqs_by_cls[0] + seqs_by_cls[1]
    labels = [0] * len(seqs_by_cls[0]) + [1] * len(seqs_by_cls[1])

    y_true = np.array(labels, dtype=np.int64)
    X = batch_one_hot_encode(seqs, seq_len)

    ckpt_root = Path(cfg["training"]["checkpoint_dir"])
    results = {}
    for m_name in args.models:
        model = build_sequence_model(m_name, n_classes=3, seq_length=seq_len).to(device)
        ckpt_p = ckpt_root / m_name / "best.pt"
        if not ckpt_p.exists():
            alt_p = ROOT / "results" / "kaggle_run" / "ReguLens" / "results" / "checkpoints" / "kaggle_gpu" / m_name / "best.pt"
            ckpt_p = alt_p if alt_p.exists() else ckpt_p
        st = torch.load(ckpt_p, map_location=device, weights_only=True)
        model.load_state_dict(st["model_state_dict"])
        model.eval()

        probs_all = []
        with torch.no_grad():
            for i in range(0, len(X), 256):
                xb = torch.from_numpy(X[i : i + 256]).to(device)
                probs_all.append(torch.softmax(model(xb), dim=1).cpu().numpy())
        probs = np.concatenate(probs_all, axis=0)
        p_enh = probs[:, 2]
        p_enh_vs_bg = probs[:, 2] / np.maximum(probs[:, 2] + probs[:, 0], 1e-8)

        results[m_name] = {
            "n_samples": int(len(y_true)),
            "auroc_p_enhancer": round(float(roc_auc_score(y_true, p_enh)), 4),
            "auprc_p_enhancer": round(float(average_precision_score(y_true, p_enh)), 4),
            "auroc_enh_vs_bg": round(float(roc_auc_score(y_true, p_enh_vs_bg)), 4),
            "auprc_enh_vs_bg": round(float(average_precision_score(y_true, p_enh_vs_bg)), 4),
        }
        print(
            f"[Zero-Shot {m_name}] AUROC(enh_vs_bg)={results[m_name]['auroc_enh_vs_bg']:.4f} "
            f"AUPRC(enh_vs_bg)={results[m_name]['auprc_enh_vs_bg']:.4f}"
        )

    out_path = Path("results/cross_dataset_eval.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset": args.hf_dataset,
                "n_samples": int(len(y_true)),
                "pos_fraction": round(float(y_true.mean()), 4),
                "models": results,
            },
            f,
            indent=2,
        )
    print(f"Saved zero-shot cross-dataset results to {out_path}")


if __name__ == "__main__":
    main()
