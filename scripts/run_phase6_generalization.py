"""Phase 6 runner: per-chromosome generalization, calibration, and optional LOCO-CV."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.generalization import (
    apply_temperature_scaling,
    expected_calibration_error,
    fit_temperature_scaling,
    get_loco_fold_split,
    per_chromosome_metrics,
)
from src.utils.device import load_config


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/local_cpu.yaml")
    ap.add_argument("--preds-dir", default=None, help="Directory with model subfolders containing preds.npz")
    args = ap.parse_args()

    cfg = load_config(args.config)
    processed_dir = Path(cfg["data"]["processed_dir"])
    test_npz = np.load(processed_dir / "test.npz", allow_pickle=True)
    test_chroms = test_npz["chroms"]

    ckpt_root = Path(args.preds_dir) if args.preds_dir else Path(cfg["training"]["checkpoint_dir"])
    summary = {
        "loco_cv_folds_preview": {
            f"fold_{k}": {
                "train_n_chroms": len(get_loco_fold_split(k)[0]),
                "val_chroms": get_loco_fold_split(k)[1],
                "test_chroms": get_loco_fold_split(k)[2],
            }
            for k in range(3)
        },
        "models": {},
    }

    for model_dir in sorted(ckpt_root.iterdir()):
        preds_path = model_dir / "preds.npz"
        if not model_dir.is_dir() or not preds_path.exists():
            continue
        p = np.load(preds_path)
        val_prob, val_labels = p["val_prob"], p["val_labels"]
        test_prob, test_labels = p["test_prob"], p["test_labels"]

        temp = fit_temperature_scaling(val_prob, val_labels)
        cal_test_prob = apply_temperature_scaling(test_prob, temp)

        ece_before = expected_calibration_error(test_prob, test_labels)
        ece_after = expected_calibration_error(cal_test_prob, test_labels)
        by_chrom = per_chromosome_metrics(cal_test_prob, test_labels, test_chroms)

        summary["models"][model_dir.name] = {
            "fitted_temperature": round(temp, 4),
            "test_ece_before": round(ece_before, 4),
            "test_ece_after": round(ece_after, 4),
            "per_chromosome": by_chrom,
        }

    out_path = Path("results/phase6_generalization.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved Phase 6 generalization & calibration summary to {out_path}")


if __name__ == "__main__":
    main()
