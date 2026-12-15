"""TF-MoDISco-style seqlet clustering and de novo PWM discovery on ReguLens."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.hf_stream import CLASS_NAMES
from src.explainability.attributions import integrated_gradients
from src.models.registry import build_sequence_model
from src.motifs.jaspar import BUILTIN_JASPAR_CORE, load_meme_motifs
from src.motifs.seqlet_clustering import (
    cluster_seqlets_to_pwms,
    extract_seqlets,
    match_pwm_to_jaspar,
)
from src.preprocessing.sequence import one_hot_encode
from src.utils.device import load_config, resolve_device, set_seed
from src.visualization.logos import plot_attribution_logo


def _consensus(pwm: np.ndarray) -> str:
    bases = "ACGT"
    return "".join(bases[int(i)] for i in np.argmax(pwm, axis=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/local_cpu.yaml")
    ap.add_argument("--model", default="hybrid_transformer")
    ap.add_argument("--n-per-class", type=int, default=60)
    ap.add_argument("--ig-steps", type=int, default=16)
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg.get("seed", 42)))
    device = resolve_device(cfg)
    seq_len = int(cfg["data"]["seq_length"])

    # Prefer full test.npz + checkpoint from Kaggle run if present
    kaggle_root = ROOT / "results" / "kaggle_run" / "ReguLens"
    test_path = kaggle_root / "data" / "processed" / "test.npz"
    if not test_path.exists():
        test_path = Path(cfg["data"]["processed_dir"]) / "test.npz"
    test_npz = np.load(test_path, allow_pickle=True)
    seqs, labels = list(test_npz["sequences"]), test_npz["labels"]

    ckpt_p = kaggle_root / "results" / "checkpoints" / "kaggle_gpu" / args.model / "best.pt"
    if not ckpt_p.exists():
        ckpt_p = Path(cfg["training"]["checkpoint_dir"]) / args.model / "best.pt"
    model = build_sequence_model(args.model, n_classes=len(CLASS_NAMES), seq_length=seq_len).to(device)
    st = torch.load(ckpt_p, map_location=device, weights_only=True)
    model.load_state_dict(st["model_state_dict"])
    model.eval()

    meme_path = kaggle_root / "data" / "jaspar2024_vertebrates.meme"
    motif_db = load_meme_motifs(meme_path) if meme_path.exists() else BUILTIN_JASPAR_CORE
    print(f"Using {len(motif_db)} JASPAR motif PFMs for de novo PWM matching.")

    logo_dir = ROOT / "results" / "figures" / "seqlet_clusters"
    logo_dir.mkdir(parents=True, exist_ok=True)

    summary = {"model": args.model, "n_jaspar_motifs": len(motif_db), "classes": {}}
    for cls_id, cls_name in ((1, "promoter"), (2, "enhancer")):
        idxs = np.nonzero(labels == cls_id)[0][: args.n_per_class]
        all_seqlets = []
        for idx in idxs:
            seq = str(seqs[int(idx)])
            x = torch.from_numpy(one_hot_encode(seq, seq_len)).unsqueeze(0).to(device)
            ig = integrated_gradients(model, x, target_class=cls_id, steps=args.ig_steps)[0]
            all_seqlets.extend(extract_seqlets(seq, ig, window=10, z_thresh=1.5, max_per_seq=3))

        clusters = cluster_seqlets_to_pwms(all_seqlets, sim_threshold=0.55, min_cluster_size=3)
        top_clusters = []
        for ci, cl in enumerate(clusters[:5]):
            matches = match_pwm_to_jaspar(cl["pwm"], motif_db, top_n=2)
            # Information-content weighted logo
            ic = np.maximum(2.0 + np.sum(np.clip(cl["pwm"], 1e-4, 1.0) * np.log2(np.clip(cl["pwm"], 1e-4, 1.0)), axis=1, keepdims=True), 0.0)
            plot_attribution_logo(
                cl["pwm"] * ic,
                title=f"{cls_name} Cluster {ci+1} (n={len(cl['members'])}) -> {matches[0]['tf_name']} (r={matches[0]['pearson_r']})",
                save_path=logo_dir / f"{cls_name}_cluster_{ci+1}.png",
            )
            top_clusters.append(
                {
                    "cluster_id": ci + 1,
                    "n_seqlets": len(cl["members"]),
                    "consensus": _consensus(cl["pwm"]),
                    "jaspar_matches": matches,
                }
            )
        summary["classes"][cls_name] = {
            "n_seqlets_extracted": len(all_seqlets),
            "n_clusters": len(clusters),
            "top_clusters": top_clusters,
        }

    out_path = ROOT / "results" / "seqlet_clusters.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved seqlet clustering summary to {out_path}")


if __name__ == "__main__":
    main()
