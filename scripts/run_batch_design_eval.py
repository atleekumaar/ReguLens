"""Batch evaluation of Single-Oracle vs Ensemble-Oracle NL DNA design.

Evaluates designed sequences using a strictly held-out 3rd model (scgram_cnn)
to measure cross-oracle generalization and dinucleotide JSD realism.
"""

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

from src.design.nl_designer import design_sequence_with_oracle, score_sequence_ensemble
from src.models.registry import build_sequence_model
from src.utils.device import load_config, resolve_device, set_seed


def _load_ckpt(name: str, ckpt_path: Path, seq_len: int, device: torch.device):
    m = build_sequence_model(name, n_classes=3, seq_length=seq_len).to(device)
    st = torch.load(ckpt_path, map_location=device, weights_only=True)
    m.load_state_dict(st["model_state_dict"])
    m.eval()
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/local_cpu.yaml")
    ap.add_argument("--n-seqs", type=int, default=30)
    ap.add_argument("--prompt", default="Design an enhancer sequence with AP-1 and ETS1 motifs without promoter activity around 50% GC")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg.get("seed", 42)))
    device = resolve_device(cfg)
    seq_len = int(cfg["data"]["seq_length"])

    kaggle_root = ROOT / "results" / "kaggle_run" / "ReguLens"
    ckpt_root = kaggle_root / "results" / "checkpoints" / "kaggle_gpu"
    if not ckpt_root.exists():
        ckpt_root = Path(cfg["training"]["checkpoint_dir"])

    m_light = _load_ckpt("lightweight_cnn", ckpt_root / "lightweight_cnn" / "best.pt", seq_len, device)
    m_hyb = _load_ckpt("hybrid_transformer", ckpt_root / "hybrid_transformer" / "best.pt", seq_len, device)
    m_heldout = _load_ckpt("scgram_cnn", ckpt_root / "scgram_cnn" / "best.pt", seq_len, device)

    test_path = kaggle_root / "data" / "processed" / "test.npz"
    if not test_path.exists():
        test_path = Path(cfg["data"]["processed_dir"]) / "test.npz"
    d = np.load(test_path, allow_pickle=True)
    bg_idxs = np.nonzero(d["labels"] == 0)[0][: args.n_seqs]
    seeds = [str(d["sequences"][int(i)]) for i in bg_idxs]

    out_modes = {}
    for mode, oracle_models, temps in (
        ("single_lightweight_cnn", [m_light], [0.5353]),
        ("ensemble_hyb_plus_light", [m_hyb, m_light], [0.7443, 0.5353]),
    ):
        heldout_deltas, jsds, ig_enrich, oracle_deltas = [], [], [], []
        for s in seeds:
            p0_held = float(score_sequence_ensemble([m_heldout], s, device, seq_len, [1.2173])[2])
            res = design_sequence_with_oracle(
                model=oracle_models,
                seed_sequence=s,
                nl_prompt=args.prompt,
                device=device,
                seq_length=seq_len,
                temperature=temps,
                n_ism_steps=6,
                candidate_positions=30,
                ig_steps=12,
            )
            p1_held = float(score_sequence_ensemble([m_heldout], res["designed_sequence"], device, seq_len, [1.2173])[2])
            heldout_deltas.append(p1_held - p0_held)
            oracle_deltas.append(res["delta_target_prob"])
            jsds.append(res["dinucleotide_jsd_from_seed"])
            ig_enrich.append(res["ig_verification"]["fold_enrichment_over_uniform"])

        out_modes[mode] = {
            "n_sequences": len(seeds),
            "mean_oracle_delta_p": round(float(np.mean(oracle_deltas)), 4),
            "mean_heldout_scgram_delta_p": round(float(np.mean(heldout_deltas)), 4),
            "std_heldout_scgram_delta_p": round(float(np.std(heldout_deltas)), 4),
            "mean_dinucleotide_jsd": round(float(np.mean(jsds)), 5),
            "mean_ig_motif_enrichment": round(float(np.mean(ig_enrich)), 2),
        }
        print(f"[{mode}] Held-out scGRAM dP={out_modes[mode]['mean_heldout_scgram_delta_p']:+.4f} | JSD={out_modes[mode]['mean_dinucleotide_jsd']:.5f} | IG enrich={out_modes[mode]['mean_ig_motif_enrichment']:.2f}x")

    out_path = ROOT / "results" / "batch_design_eval.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"prompt": args.prompt, "modes": out_modes}, f, indent=2)
    print(f"Saved batch NL design evaluation to {out_path}")


if __name__ == "__main__":
    main()
