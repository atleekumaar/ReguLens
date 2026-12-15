"""Variant-effect motif disruption test and zero-shot nontata promoter evaluation."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from scipy.stats import mannwhitneyu
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.explainability.attributions import integrated_gradients, nucleotide_importance_scores
from src.models.registry import build_sequence_model
from src.motifs.jaspar import extract_important_regions
from src.preprocessing.sequence import (
    batch_one_hot_encode,
    center_crop_or_pad,
    one_hot_encode,
    validate_dna_sequence,
)
from src.utils.device import load_config, resolve_device, set_seed

_BASES = "ACGT"


def _ablate_span(seq: str, start: int, end: int, rng: np.random.Generator) -> str:
    chars = list(seq)
    for i in range(start, end):
        choices = [b for b in _BASES if b != chars[i]]
        chars[i] = str(rng.choice(choices))
    return "".join(chars)


@torch.no_grad()
def _score_class(model, seqs: list[str], cls_id: int, seq_len: int, device: torch.device) -> np.ndarray:
    X = batch_one_hot_encode(seqs, seq_len)
    probs = []
    for i in range(0, len(X), 256):
        xb = torch.from_numpy(X[i : i + 256]).to(device)
        probs.append(torch.softmax(model(xb), dim=1)[:, cls_id].cpu().numpy())
    return np.concatenate(probs, axis=0)


def main() -> None:
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/local_cpu.yaml")
    ap.add_argument("--model", default="hybrid_transformer")
    ap.add_argument("--n-variant-seqs", type=int, default=60)
    ap.add_argument("--n-nontata-samples", type=int, default=2000)
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg.get("seed", 42)))
    device = resolve_device(cfg)
    seq_len = int(cfg["data"]["seq_length"])

    model = build_sequence_model(args.model, n_classes=3, seq_length=seq_len).to(device)
    ckpt_p = Path(cfg["training"]["checkpoint_dir"]) / args.model / "best.pt"
    if not ckpt_p.exists():
        alt_p = ROOT / "results" / "kaggle_run" / "ReguLens" / "results" / "checkpoints" / "kaggle_gpu" / args.model / "best.pt"
        ckpt_p = alt_p if alt_p.exists() else ckpt_p
    st = torch.load(ckpt_p, map_location=device, weights_only=True)
    model.load_state_dict(st["model_state_dict"])
    model.eval()

    # 1. Motif-disruption variant effect test (top IG span vs random flank span)
    test_npz = np.load(ROOT / "results" / "kaggle_run" / "ReguLens" / "data" / "processed" / "test.npz", allow_pickle=True)
    seqs, labels = list(test_npz["sequences"]), test_npz["labels"]
    rng = np.random.default_rng(42)

    motif_deltas, random_deltas = [], []
    for cls_id in (1, 2):  # promoter and enhancer
        idxs = np.nonzero(labels == cls_id)[0][: args.n_variant_seqs // 2]
        for idx in idxs:
            seq = str(seqs[int(idx)])
            x = torch.from_numpy(one_hot_encode(seq, seq_len)).unsqueeze(0).to(device)
            p_wt = float(_score_class(model, [seq], cls_id, seq_len, device)[0])

            ig = integrated_gradients(model, x, target_class=cls_id, steps=16)[0]
            top_reg = extract_important_regions(seq, nucleotide_importance_scores(ig), window=10, top_k=1)[0]
            s_top, e_top = top_reg["start"], top_reg["end"]

            # Pick a non-overlapping random control span of the same width
            s_rand = int(rng.integers(0, seq_len - 10))
            while abs(s_rand - s_top) < 15:
                s_rand = int(rng.integers(0, seq_len - 10))

            seq_top_mut = _ablate_span(seq, s_top, e_top, rng)
            seq_rand_mut = _ablate_span(seq, s_rand, s_rand + 10, rng)
            p_top = float(_score_class(model, [seq_top_mut], cls_id, seq_len, device)[0])
            p_rand = float(_score_class(model, [seq_rand_mut], cls_id, seq_len, device)[0])

            motif_deltas.append(p_top - p_wt)
            random_deltas.append(p_rand - p_wt)

    u_stat, p_val = mannwhitneyu(motif_deltas, random_deltas, alternative="less")

    # 2. Zero-shot evaluation on Genomic_Benchmarks_human_nontata_promoters
    ds = load_dataset("katarinagresova/Genomic_Benchmarks_human_nontata_promoters", split="test", streaming=True)
    max_per_cls = args.n_nontata_samples // 2
    by_cls = {0: [], 1: []}
    for row in ds:
        lbl = int(row["label"])
        if lbl not in (0, 1) or len(by_cls[lbl]) >= max_per_cls:
            continue
        try:
            by_cls[lbl].append(center_crop_or_pad(validate_dna_sequence(row["seq"], min_len=20), seq_len))
        except ValueError:
            continue
        if len(by_cls[0]) >= max_per_cls and len(by_cls[1]) >= max_per_cls:
            break

    nt_seqs = by_cls[0] + by_cls[1]
    nt_labels = np.array([0] * len(by_cls[0]) + [1] * len(by_cls[1]), dtype=np.int64)
    p_prom = _score_class(model, nt_seqs, 1, seq_len, device)

    out = {
        "model": args.model,
        "variant_disruption_test": {
            "n_sequences": len(motif_deltas),
            "mean_delta_top_motif_span": round(float(np.mean(motif_deltas)), 4),
            "mean_delta_random_flank_span": round(float(np.mean(random_deltas)), 4),
            "mann_whitney_u": round(float(u_stat), 2),
            "p_value_one_sided": float(p_val),
        },
        "zero_shot_human_nontata_promoters": {
            "dataset": "katarinagresova/Genomic_Benchmarks_human_nontata_promoters",
            "n_samples": int(len(nt_labels)),
            "auroc": round(float(roc_auc_score(nt_labels, p_prom)), 4),
            "auprc": round(float(average_precision_score(nt_labels, p_prom)), 4),
        },
    }
    out_path = ROOT / "results" / "variant_and_motif_ablation.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
