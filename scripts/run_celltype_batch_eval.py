"""Batch evaluation of cell-type-specific NL design with held-out MPRA critic verification."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.design.nl_designer import (
    MPRA_CELL_TYPES,
    design_cell_type_sequence_with_oracle,
)
from src.models.registry import build_sequence_model
from src.preprocessing.sequence import one_hot_encode, validate_dna_sequence
from src.utils.device import load_config, resolve_device, set_seed


@torch.no_grad()
def eval_mpra_model(model: torch.nn.Module, seq: str, device: torch.device, seq_len: int) -> np.ndarray:
    x = torch.from_numpy(one_hot_encode(seq, seq_len)).unsqueeze(0).to(device)
    x_rc = torch.flip(x, dims=[1, 2])
    return (0.5 * (model(x) + model(x_rc)))[0].cpu().numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/local_cpu.yaml")
    ap.add_argument(
        "--prompt",
        default="Design a HepG2-specific enhancer with HNF4A and ETS1 motifs, low K562 activity, around 50% GC",
    )
    ap.add_argument("--n-seqs", type=int, default=20)
    ap.add_argument("--n-ism-steps", type=int, default=25)
    args = ap.parse_args()

    cfg = load_config(args.config) if Path(args.config).exists() else {"device": "auto", "seed": 42}
    set_seed(int(cfg.get("seed", 42)))
    device = resolve_device(cfg)

    hyb_ckpt = torch.load(ROOT / "results/checkpoints/mpra_hybrid_transformer/best.pt", map_location=device, weights_only=True)
    scg_ckpt = torch.load(ROOT / "results/checkpoints/mpra_scgram_cnn/best.pt", map_location=device, weights_only=True)
    seq_len = int(hyb_ckpt.get("seq_length", 200))

    designer_model = build_sequence_model("hybrid_transformer", n_classes=3, seq_length=seq_len).to(device)
    designer_model.load_state_dict(hyb_ckpt["model_state_dict"])
    designer_model.eval()

    heldout_critic = build_sequence_model("scgram_cnn", n_classes=3, seq_length=seq_len).to(device)
    heldout_critic.load_state_dict(scg_ckpt["model_state_dict"])
    heldout_critic.eval()

    ds = load_dataset("HuggingFaceBio/malinois-mpra-regression", split="test", streaming=True)
    seeds: List[str] = []
    for row in ds:
        if float(row["HepG2_log2FC"]) < 0.0 and float(row["K562_log2FC"]) < 0.0 and float(row["SKNSH_log2FC"]) < 0.0:
            try:
                seeds.append(validate_dna_sequence(row["sequence"], min_len=50))
            except ValueError:
                continue
        if len(seeds) >= args.n_seqs:
            break

    deltas_hepg2_oracle, margins_oracle = [], []
    deltas_hepg2_critic, margins_critic = [], []
    jsds, ig_enrichments, final_gcs = [], [], []

    for i, seed_seq in enumerate(seeds):
        res = design_cell_type_sequence_with_oracle(
            model=designer_model,
            seed_sequence=seed_seq,
            nl_prompt=args.prompt,
            device=device,
            seq_length=seq_len,
            n_ism_steps=args.n_ism_steps,
            seed=42 + i,
        )
        deltas_hepg2_oracle.append(res["delta_target_log2fc"])
        margins_oracle.append(res["specificity_margin"])
        jsds.append(res["dinucleotide_jsd_from_seed"])
        ig_enrichments.append(res["ig_verification"]["fold_enrichment_over_uniform"])
        final_gcs.append(res["final_gc"])

        # Held-out scgram_cnn MPRA critic evaluation
        seed_cropped = seed_seq[:seq_len]
        p_init = eval_mpra_model(heldout_critic, seed_cropped, device, seq_len)
        p_fin = eval_mpra_model(heldout_critic, res["designed_sequence"], device, seq_len)
        # HepG2=1, K562=0, SKNSH=2
        deltas_hepg2_critic.append(float(p_fin[1] - p_init[1]))
        margins_critic.append(float(p_fin[1] - max(p_fin[0], p_fin[2])))

    summary: Dict[str, object] = {
        "prompt": args.prompt,
        "n_sequences": len(seeds),
        "designer_oracle": "mpra_hybrid_transformer",
        "heldout_critic": "mpra_scgram_cnn",
        "oracle_mean_delta_hepg2": round(float(np.mean(deltas_hepg2_oracle)), 4),
        "oracle_mean_specificity_margin": round(float(np.mean(margins_oracle)), 4),
        "heldout_critic_mean_delta_hepg2": round(float(np.mean(deltas_hepg2_critic)), 4),
        "heldout_critic_std_delta_hepg2": round(float(np.std(deltas_hepg2_critic)), 4),
        "heldout_critic_mean_specificity_margin": round(float(np.mean(margins_critic)), 4),
        "mean_final_gc": round(float(np.mean(final_gcs)), 4),
        "mean_dinucleotide_jsd": round(float(np.mean(jsds)), 5),
        "mean_ig_motif_enrichment": round(float(np.mean(ig_enrichments)), 2),
    }

    out_path = ROOT / "results" / "metrics" / "celltype_batch_design_eval.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
