"""CLI for natural-language-guided regulatory DNA sequence design using ReguLens."""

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

from src.design.nl_designer import design_sequence_with_oracle
from src.models.registry import build_sequence_model
from src.utils.device import load_config, resolve_device, set_seed


def _load_ckpt_model(name: str, ckpt_path: Path, seq_len: int, device: torch.device):
    m = build_sequence_model(name, n_classes=3, seq_length=seq_len).to(device)
    st = torch.load(ckpt_path, map_location=device, weights_only=True)
    m.load_state_dict(st["model_state_dict"])
    m.eval()
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/local_cpu.yaml")
    ap.add_argument("--model", default="hybrid_transformer")
    ap.add_argument("--ensemble", action="store_true", help="Use hybrid_transformer + lightweight_cnn ensemble")
    ap.add_argument(
        "--prompt",
        default="Design an enhancer sequence with AP-1 and ETS1 motifs without promoter activity around 50% GC",
    )
    ap.add_argument("--n-ism-steps", type=int, default=8)
    ap.add_argument("--out", default="results/nl_design_example.json")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg.get("seed", 42)))
    device = resolve_device(cfg)
    seq_len = int(cfg["data"]["seq_length"])

    ckpt_root = ROOT / "results" / "kaggle_run" / "ReguLens" / "results" / "checkpoints" / "kaggle_gpu"
    if args.ensemble:
        models = [
            _load_ckpt_model("hybrid_transformer", ckpt_root / "hybrid_transformer" / "best.pt", seq_len, device),
            _load_ckpt_model("lightweight_cnn", ckpt_root / "lightweight_cnn" / "best.pt", seq_len, device),
        ]
        temps = [0.7443, 0.5353]
    else:
        models = _load_ckpt_model(args.model, ckpt_root / args.model / "best.pt", seq_len, device)
        temps = 0.7443 if args.model == "hybrid_transformer" else 0.5353

    test_path = Path(cfg["data"]["processed_dir"]) / "test.npz"
    if test_path.exists():
        d = np.load(test_path, allow_pickle=True)
        bg_idx = int(np.nonzero(d["labels"] == 0)[0][0])
        seed_seq = str(d["sequences"][bg_idx])
    else:
        seed_seq = ("ACGT" * 75)[:seq_len]

    result = design_sequence_with_oracle(
        model=models,
        seed_sequence=seed_seq,
        nl_prompt=args.prompt,
        device=device,
        seq_length=seq_len,
        temperature=temps,
        n_ism_steps=args.n_ism_steps,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(f"Prompt         : {args.prompt}")
    print(f"Oracle models  : {result['n_oracle_models']}")
    print(f"Initial probs  : {result['initial_probs']} (GC={result['initial_gc']:.3f})")
    print(f"Final probs    : {result['final_probs']} (GC={result['final_gc']:.3f})")
    print(f"Delta target   : {result['delta_target_prob']:+.4f} over {result['n_edits']} edits")
    print(f"IG verification: {result['ig_verification']}")
    print(f"Saved design result to {out_path}")


if __name__ == "__main__":
    main()
