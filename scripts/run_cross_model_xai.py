"""Cross-model attribution consistency and class-specific JASPAR motif enrichment."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.hf_stream import CLASS_NAMES, build_streaming_dataset
from src.explainability.attributions import integrated_gradients, nucleotide_importance_scores
from src.models.registry import build_sequence_model
from src.motifs.jaspar import extract_important_regions, match_subsequence_to_jaspar
from src.preprocessing.sequence import one_hot_encode
from src.utils.device import load_config, resolve_device, set_seed


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a0 = a - a.mean()
    b0 = b - b.mean()
    denom = float(np.linalg.norm(a0) * np.linalg.norm(b0))
    return float(np.dot(a0, b0) / denom) if denom > 1e-8 else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/kaggle_gpu.yaml")
    ap.add_argument("--models", nargs="+", default=["scgram_cnn", "lightweight_cnn", "hybrid_transformer"])
    ap.add_argument("--n-samples", type=int, default=60)
    ap.add_argument("--ig-steps", type=int, default=24)
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg.get("seed", 42)))
    device = resolve_device(cfg)

    processed_dir = Path(cfg["data"]["processed_dir"])
    if not (processed_dir / "test.npz").exists():
        build_streaming_dataset(cfg, force=False)
    test_npz = np.load(processed_dir / "test.npz", allow_pickle=True)
    seqs = list(test_npz["sequences"])
    labels = test_npz["labels"]
    seq_len = int(cfg["data"]["seq_length"])

    # Load all models
    loaded_models = {}
    ckpt_root = Path(cfg["training"]["checkpoint_dir"])
    for m_name in args.models:
        m = build_sequence_model(m_name, n_classes=len(CLASS_NAMES), seq_length=seq_len).to(device)
        ckpt_p = ckpt_root / m_name / "best.pt"
        if ckpt_p.exists():
            st = torch.load(ckpt_p, map_location=device, weights_only=True)
            m.load_state_dict(st["model_state_dict"])
        m.eval()
        loaded_models[m_name] = m

    # Sample evenly across classes
    per_cls = max(1, args.n_samples // len(CLASS_NAMES))
    sample_idxs = []
    for c in range(len(CLASS_NAMES)):
        sample_idxs.extend(np.nonzero(labels == c)[0][:per_cls].tolist())

    attr_maps = {m: [] for m in args.models}
    motif_counts = {m: {c: Counter() for c in CLASS_NAMES} for m in args.models}

    for idx in sample_idxs:
        seq = str(seqs[idx])
        true_cls = CLASS_NAMES[int(labels[idx])]
        x = torch.from_numpy(one_hot_encode(seq, seq_len)).unsqueeze(0).to(device)

        for m_name, model in loaded_models.items():
            with torch.no_grad():
                pred_id = int(model(x).argmax(dim=1).item())
            ig = integrated_gradients(model, x, target_class=pred_id, steps=args.ig_steps)[0]
            pos_scores = nucleotide_importance_scores(ig)
            attr_maps[m_name].append(pos_scores)

            regions = extract_important_regions(seq, pos_scores, window=10, top_k=2)
            for reg in regions:
                top_match = match_subsequence_to_jaspar(reg["subsequence"], top_n=1)[0]
                motif_counts[m_name][true_cls][top_match["tf_name"]] += 1

    # Pairwise attribution correlation across models
    pairwise_corr = {}
    for i, m1 in enumerate(args.models):
        for m2 in args.models[i + 1 :]:
            corrs = [_pearson(a, b) for a, b in zip(attr_maps[m1], attr_maps[m2])]
            pairwise_corr[f"{m1}_vs_{m2}"] = {
                "mean_pearson_r": round(float(np.mean(corrs)), 4),
                "std_pearson_r": round(float(np.std(corrs)), 4),
            }

    enrichment_out = {
        m: {cls: dict(cnt.most_common(5)) for cls, cnt in cls_map.items()}
        for m, cls_map in motif_counts.items()
    }

    out = {
        "n_samples": len(sample_idxs),
        "device": str(device),
        "pairwise_attribution_consistency": pairwise_corr,
        "class_motif_counts": enrichment_out,
    }
    out_path = Path("results/cross_model_xai.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved cross-model XAI summary to {out_path}")


if __name__ == "__main__":
    main()
