"""Phase 5 runner: Kaggle GPU batch explainability, motif extraction & JASPAR matching."""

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

from src.data.hf_stream import CLASS_NAMES, build_streaming_dataset
from src.explainability.attributions import explain_sequence
from src.models.registry import build_sequence_model
from src.motifs.jaspar import extract_important_regions, match_subsequence_to_jaspar
from src.preprocessing.sequence import one_hot_encode
from src.utils.device import load_config, resolve_device, set_seed
from src.visualization.logos import plot_attribution_logo


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/kaggle_gpu.yaml")
    ap.add_argument("--model", default="lightweight_cnn")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--n-samples", type=int, default=30)
    ap.add_argument("--ig-steps", type=int, default=32)
    ap.add_argument("--run-ism", action="store_true")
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
    model = build_sequence_model(args.model, n_classes=len(CLASS_NAMES), seq_length=seq_len).to(device)
    ckpt_path = (
        Path(args.checkpoint)
        if args.checkpoint
        else Path(cfg["training"]["checkpoint_dir"]) / args.model / "best.pt"
    )
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state["model_state_dict"])
    model.eval()

    out_dir = Path("results/xai") / args.model
    out_dir.mkdir(parents=True, exist_ok=True)

    # Sample evenly across classes from test split
    selected_idx = []
    per_cls = max(1, args.n_samples // len(CLASS_NAMES))
    for cls_id in range(len(CLASS_NAMES)):
        cls_idxs = np.nonzero(labels == cls_id)[0][:per_cls]
        selected_idx.extend(cls_idxs.tolist())

    records = []
    for idx in selected_idx:
        seq = str(seqs[idx])
        true_cls = CLASS_NAMES[int(labels[idx])]
        x = torch.from_numpy(one_hot_encode(seq, seq_len)).unsqueeze(0).to(device)
        with torch.no_grad():
            probs = torch.softmax(model(x), dim=1)[0].cpu().numpy()
        pred_id = int(probs.argmax())
        pred_cls = CLASS_NAMES[pred_id]

        exp = explain_sequence(model, x, target_class=pred_id, ig_steps=args.ig_steps, run_ism=args.run_ism)
        regions = extract_important_regions(seq, exp["ig_pos"], window=10, top_k=3)
        for r in regions:
            r["jaspar_matches"] = match_subsequence_to_jaspar(r["subsequence"], top_n=2)

        if len(records) < 6 and regions:
            s = max(0, regions[0]["start"] - 10)
            e = min(seq_len, regions[0]["end"] + 10)
            plot_attribution_logo(
                exp["ig"][s:e],
                title=f"{args.model} | True={true_cls} Pred={pred_cls} ({probs[pred_id]:.2f}) [{s}:{e}]",
                save_path=out_dir / f"logo_sample_{idx}.png",
            )

        records.append(
            {
                "test_index": int(idx),
                "true_class": true_cls,
                "predicted_class": pred_cls,
                "confidence": round(float(probs[pred_id]), 4),
                "top_regions": regions,
            }
        )

    out_json = out_dir / "xai_summary.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model": args.model,
                "device": str(device),
                "n_explained": len(records),
                "scientific_note": (
                    "High attribution and JASPAR motif similarity represent model-generated "
                    "hypotheses, not experimentally validated biological function."
                ),
                "samples": records,
            },
            f,
            indent=2,
        )
    print(f"Saved Phase 5 XAI summary for {len(records)} samples to {out_json}")


if __name__ == "__main__":
    main()
