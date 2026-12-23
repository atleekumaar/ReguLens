"""Cell-type-specific NL-guided regulatory DNA design using MPRA-finetuned oracle."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.design.nl_designer import design_cell_type_sequence_with_oracle
from src.models.registry import build_sequence_model
from src.preprocessing.sequence import validate_dna_sequence
from src.utils.device import load_config, resolve_device, set_seed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/local_cpu.yaml")
    ap.add_argument(
        "--prompt",
        default="Design a HepG2-specific enhancer with HNF4A and ETS1 motifs, low K562 activity, around 50% GC",
    )
    ap.add_argument("--checkpoint", default="results/checkpoints/mpra_hybrid_transformer/best.pt")
    ap.add_argument("--n-ism-steps", type=int, default=10)
    args = ap.parse_args()

    cfg = load_config(args.config) if Path(args.config).exists() else {"device": "auto", "seed": 42}
    set_seed(int(cfg.get("seed", 42)))
    device = resolve_device(cfg)

    ckpt_path = ROOT / args.checkpoint
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    seq_len = int(ckpt.get("seq_length", 200))
    model_name = str(ckpt.get("model_name", "hybrid_transformer"))

    model = build_sequence_model(model_name, n_classes=3, seq_length=seq_len).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Pick a low-activity real sequence from malinois-mpra test split as seed
    ds = load_dataset("HuggingFaceBio/malinois-mpra-regression", split="test", streaming=True)
    seed_seq = None
    for row in ds:
        if float(row["HepG2_log2FC"]) < 0.0 and float(row["K562_log2FC"]) < 0.0:
            try:
                seed_seq = validate_dna_sequence(row["sequence"], min_len=50)
                break
            except ValueError:
                continue
    if seed_seq is None:
        raise RuntimeError("Could not find a low-activity seed sequence in malinois-mpra test split.")

    result = design_cell_type_sequence_with_oracle(
        model=model,
        seed_sequence=seed_seq,
        nl_prompt=args.prompt,
        device=device,
        seq_length=seq_len,
        n_ism_steps=args.n_ism_steps,
    )

    out_path = ROOT / "results" / "metrics" / "celltype_nl_design_example.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(f"[Cell-Type NL Design] Prompt: {args.prompt}")
    print(f"  Initial log2FC: {result['initial_log2fc']}")
    print(f"  Final log2FC:   {result['final_log2fc']}")
    print(f"  Margin (Target - Suppress): {result['specificity_margin']}")
    print(f"  GC: {result['initial_gc']} -> {result['final_gc']} | JSD: {result['dinucleotide_jsd_from_seed']}")
    print(f"  IG Motif Attribution: {result['ig_verification']}")
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
