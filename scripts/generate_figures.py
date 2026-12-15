"""Generate all publication-grade figures from downloaded Kaggle GPU results."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.visualization.research_plots import (
    plot_architecture_delta,
    plot_confusion_and_per_class,
    plot_cross_model_motif_enrichment,
    plot_generalization_and_calibration,
    plot_model_efficiency_pareto,
    plot_nl_design_trajectory,
)


def main() -> None:
    res_dir = ROOT / "results" / "metrics"
    if not (res_dir / "phase4_model_comparison.json").exists():
        res_dir = ROOT / "results" / "kaggle_run" / "ReguLens" / "results"
    fig_dir = ROOT / "results" / "figures"

    plot_model_efficiency_pareto(
        res_dir / "phase4_model_comparison.json",
        fig_dir / "01_model_efficiency_pareto.png",
    )
    plot_generalization_and_calibration(
        res_dir / "phase6_generalization.json",
        res_dir / "loco_ablation_summary.json",
        fig_dir / "02_chromosome_generalization_and_calibration.png",
    )
    plot_cross_model_motif_enrichment(
        res_dir / "cross_model_xai.json",
        fig_dir / "03_cross_model_motif_enrichment.png",
    )
    plot_confusion_and_per_class(
        res_dir / "phase4_model_comparison.json",
        fig_dir / "04_confusion_matrices_and_per_class_f1.png",
    )
    plot_nl_design_trajectory(
        ROOT / "results" / "metrics" / "nl_design_example.json",
        fig_dir / "05_nl_design_before_after.png",
    )
    plot_architecture_delta(
        fig_dir / "06_architecture_delta_overview.png",
    )
    print(f"Generated 6 research figures in {fig_dir}")


if __name__ == "__main__":
    main()
