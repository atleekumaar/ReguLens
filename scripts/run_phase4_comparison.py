"""Phase 4 runner: compare scGRAM CNN, Lightweight CNN, and Hybrid CNN-Transformer."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.hf_stream import build_streaming_dataset
from src.training.trainer import train_and_evaluate
from src.utils.device import load_config, resolve_device, set_seed


def check_dnabert2_compatibility() -> dict:
    """Audit DNABERT-2 runtime compatibility without downloading pretrained weights."""
    has_triton = importlib.util.find_spec("triton") is not None
    has_einops = importlib.util.find_spec("einops") is not None
    has_transformers = importlib.util.find_spec("transformers") is not None
    return {
        "model_id": "zhihan1996/DNABERT-2-117M",
        "approx_params": 117_000_000,
        "transformers_installed": has_transformers,
        "triton_installed": has_triton,
        "einops_installed": has_einops,
        "notes": (
            "DNABERT-2 (~117M params) requires ~470MB weights and either triton "
            "or scGRAM's SDPA patch (benchmarks/run_deep.py). Suitable for Kaggle GPU, "
            "not local CPU."
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/local_cpu.yaml")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument(
        "--models",
        nargs="+",
        default=["scgram_cnn", "lightweight_cnn", "hybrid_transformer"],
    )
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg.get("seed", 42)))
    device = resolve_device(cfg)

    build_streaming_dataset(cfg, force=False)
    processed_dir = Path(cfg["data"]["processed_dir"])

    results = {}
    for m_name in args.models:
        print(f"\n--- Training & Evaluating: {m_name} ---")
        results[m_name] = train_and_evaluate(
            model_name=m_name,
            cfg=cfg,
            device=device,
            processed_dir=processed_dir,
            epochs_override=args.epochs,
            resume=args.resume,
        )

    summary = {
        "config": args.config,
        "device": str(device),
        "dnabert2_audit": check_dnabert2_compatibility(),
        "models": results,
    }

    out_path = Path("results/phase4_model_comparison.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== Phase 4 Model Comparison Summary (Test Split) ===")
    for m_name, r in results.items():
        te = r["test"]
        print(
            f"{m_name:20s} | params={r['n_params']:8d} | time={r['train_time_sec']:6.2f}s "
            f"| mem={r['peak_memory_mb']:6.1f}MB | Macro-F1={te['macro_f1']:.4f} "
            f"| AUROC={te['auroc_macro']:.4f} | AUPRC={te['auprc_macro']:.4f}"
        )
    print(f"Saved comparison to {out_path}")


if __name__ == "__main__":
    main()
