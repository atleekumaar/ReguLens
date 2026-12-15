"""Zero-shot validation on experimental human MPRA data (malinois-mpra-regression)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from scipy.stats import spearmanr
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
    ap.add_argument("--config", default="configs/local_cpu.yaml")
    ap.add_argument("--max-samples", type=int, default=3000)
    ap.add_argument("--models", nargs="+", default=["scgram_cnn", "lightweight_cnn", "hybrid_transformer"])
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg.get("seed", 42)))
    device = resolve_device(cfg)
    seq_len = int(cfg["data"]["seq_length"])

    ds = load_dataset("HuggingFaceBio/malinois-mpra-regression", split="test", streaming=True)
    seqs, active_labels, max_lfc = [], [], []
    for row in ds:
        try:
            clean = validate_dna_sequence(row["sequence"], min_len=50)
            seqs.append(center_crop_or_pad(clean, seq_len))
            active_labels.append(1 if bool(row["any_log2fc_gt_0_5"]) else 0)
            max_lfc.append(max(float(row["K562_log2FC"]), float(row["HepG2_log2FC"]), float(row["SKNSH_log2FC"])))
        except ValueError:
            continue
        if len(seqs) >= args.max_samples:
            break

    y_active = np.array(active_labels, dtype=np.int64)
    y_lfc = np.array(max_lfc, dtype=np.float32)
    X = batch_one_hot_encode(seqs, seq_len)

    kaggle_root = ROOT / "results" / "kaggle_run" / "ReguLens"
    ckpt_root = kaggle_root / "results" / "checkpoints" / "kaggle_gpu"
    if not ckpt_root.exists():
        ckpt_root = Path(cfg["training"]["checkpoint_dir"])

    results = {}
    for m_name in args.models:
        model = build_sequence_model(m_name, n_classes=3, seq_length=seq_len).to(device)
        st = torch.load(ckpt_root / m_name / "best.pt", map_location=device, weights_only=True)
        model.load_state_dict(st["model_state_dict"])
        model.eval()

        probs_all = []
        with torch.no_grad():
            for i in range(0, len(X), 256):
                xb = torch.from_numpy(X[i : i + 256]).to(device)
                probs_all.append(torch.softmax(model(xb), dim=1).cpu().numpy())
        probs = np.concatenate(probs_all, axis=0)
        p_reg = 1.0 - probs[:, 0]  # P(promoter or enhancer)
        rho, pval = spearmanr(p_reg, y_lfc)

        results[m_name] = {
            "n_samples": int(len(y_active)),
            "active_auroc": round(float(roc_auc_score(y_active, p_reg)), 4),
            "active_auprc": round(float(average_precision_score(y_active, p_reg)), 4),
            "spearman_r_vs_max_log2fc": round(float(rho), 4),
            "spearman_p_value": float(pval),
        }
        print(
            f"[MPRA Zero-Shot {m_name}] AUROC={results[m_name]['active_auroc']:.4f} "
            f"Spearman_r={results[m_name]['spearman_r_vs_max_log2fc']:.4f} (p={pval:.2e})"
        )

    out_path = ROOT / "results" / "real_mpra_eval.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset": "HuggingFaceBio/malinois-mpra-regression",
                "n_samples": int(len(y_active)),
                "active_fraction": round(float(y_active.mean()), 4),
                "models": results,
            },
            f,
            indent=2,
        )
    print(f"Saved real MPRA evaluation to {out_path}")


if __name__ == "__main__":
    main()
