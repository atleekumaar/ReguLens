# ReguLens — AI for Regulatory DNA Sequence Analysis (Built on scGRAM)

[![Interactive Dashboard](https://img.shields.io/badge/Interactive_Report-GitHub_Pages-2ea44f)](https://atleekumaar.github.io/ReguLens/)
[![Kaggle GPU Notebook](https://img.shields.io/badge/Kaggle-GPU_Training_Notebook-20BEFF?logo=kaggle)](https://www.kaggle.com/code/atulshukla2072/regulens-kaggle-gpu-training)

ReguLens is an explainable computational genomics research platform built on **[GudaLab/scGRAM](https://github.com/GudaLab/scGRAM)** (GPL-3.0). It classifies 300-bp human (`GRCh38`) DNA sequences into **Background**, **Promoter**, and **Enhancer** elements under strict chromosome-disjoint splits, benchmarks lightweight sequence models against a fine-tuned DNA foundation model (`NT-v2-50M`), and provides sanity-checked nucleotide-level explainability, JASPAR 2024 motif discovery, wet-lab MPRA zero-shot validation, and constrained ensemble sequence design.

> **Interactive visualizations, chromosome generalization, and sequence design diffs:** [https://atleekumaar.github.io/ReguLens/](https://atleekumaar.github.io/ReguLens/) (`docs/index.html`)

## Original scGRAM vs. ReguLens (What's New)

| Dimension | Original scGRAM (`GudaLab/scGRAM`) | ReguLens (This Work) |
|---|---|---|
| **Input & Data Scale** | Multi-modal (512-bp DNA + 879 TF footprints + 5 tabular); ~2 TB BICCN snATAC-seq | **Sequence-only 300-bp `GRCh38`** streamed from HF Hub (`63,507` non-overlapping, length-controlled seqs) |
| **Model Efficiency** | 897,859-param 3-layer CNN / Hybrid | **`51,203`-param `lightweight_cnn`** (17.5× smaller) & **`212,579`-param `hybrid_transformer`** (`0.6892 ± 0.0120` 3-seed Macro-F1, beating `NT-v2-50M`) |
| **Generalization & Calibration** | Fixed split / LOCO-CV without validation calibration | **10-fold LOCO-CV (`0.6671 ± 0.0088`)**, validation temperature scaling, plus **zero-shot `GenomicBenchmarks` & wet-lab `malinois-mpra`** |
| **Explainability & Motifs** | Dataset-level TF enrichment only | **Nucleotide IG / Saliency / ISM**, weight-randomization sanity check, **879-PFM JASPAR 2024 FDR enrichment**, & *de novo* seqlet clustering |
| **Sequence Design** | Annotation only | **Constrained NL-guided ensemble design** (`5.17×` IG motif enrichment, `0.00288` dinucleotide JSD) |

![Research Delta Overview](results/figures/06_architecture_delta_overview.png)

## Key Verified Results (`GRCh38`, Held-Out `chr20/21/X/Y`, `n=7,737`)

| Model | Params | Peak VRAM (MB) | Test Macro-F1 | Test AUROC |
|---|---:|---:|---:|---:|
| `scgram_cnn` (seq-only) | `897,859` | `135.14` | `0.6569` | `0.8416` |
| `lightweight_cnn` | `51,203` | **`97.91`** | `0.6507` (`0.6694 ± 0.0010` 3-seed) | `0.8345` |
| **`hybrid_transformer`** | `212,579` | `156.21` | **`0.6685`** (`0.6892 ± 0.0120` 3-seed) | `0.8367` |
| `NT-v2-50M` (frozen + MLP) | `53.67M` | `466.46` | `0.6624` | `0.8452` |
| `NT-v2-50M` (fine-tuned last 2) | `53.67M` (`8.53M` train) | `551.84` | `0.6660` | **`0.8493`** |

- **10-Fold LOCO-CV (`lightweight_cnn`, `chr1–22 + chrX`):** Macro-F1 **`0.6671 ± 0.0088`**, AUROC **`0.8360 ± 0.0069`**.
- **Zero-Shot External Generalization:** `GenomicBenchmarks` non-TATA promoters (**AUROC `0.8407`**), enhancers (`0.7076–0.7174` AUROC), and wet-lab `malinois-mpra-regression` (`n=3,000`, Spearman `r = 0.2262`, `p = 4.11e-36`).
- **Explainability & JASPAR 2024 (`879` PFMs):** Weight-randomization IG sanity check (`r = 0.0341`), motif-disruption drop (`p = 0.0327`), FDR-significant promoter enrichment (`Ahr::Arnt` `fdr_q = 0.0041`, `SP5` `fdr_q = 0.0079`), and *de novo* seqlet clustering.
- **Constrained NL-Guided Design:** Calibrated 2-model ensemble achieves **`5.17×` IG motif enrichment** with lower dinucleotide JSD (`0.00288`) on held-out `scgram_cnn` evaluation.

## Key Visuals

![Model Efficiency Pareto](results/figures/01_model_efficiency_pareto.png)
![Confusion Matrices & Per-Class F1](results/figures/04_confusion_matrices_and_per_class_f1.png)
![Chromosome Generalization & Calibration](results/figures/02_chromosome_generalization_and_calibration.png)
![Cross-Model Motif Enrichment](results/figures/03_cross_model_motif_enrichment.png)
![NL-Guided DNA Design Trajectory](results/figures/05_nl_design_before_after.png)

## Attribution & License

- **Upstream Foundation:** [GudaLab/scGRAM](https://github.com/GudaLab/scGRAM) is preserved unmodified in `original_scgram/` and reused for `ConvBlock`, `FocalLoss`, `PositionalEncoding`, and `10_loco_cv_folds.py`.
- **License:** Distributed under **GNU General Public License v3.0** (`original_scgram/LICENSE`). Vendored third-party code in `original_scgram/benchmarks/sei_src/` retains its upstream license.

## Hardware Policy

- **Local machine:** Strictly CPU-only (`torch.device("cpu")`). Local CUDA / NVIDIA GPU is never initialized or used (`configs/local_cpu.yaml`).
- **Kaggle GPU / CPU:** Deep learning training and large-scale XAI run remotely on Kaggle via `notebooks/regulens_kaggle_train.ipynb` (`configs/kaggle_gpu.yaml` with fallback to `configs/kaggle_cpu.yaml`).

## Quickstart

```bash
# 1. Install dependencies & run unit tests (local CPU)
pip install -r requirements.txt
python -m pytest -v

# 2. Local CPU baseline, seqlet clustering, MPRA eval & NL-guided design
python scripts/run_phase2_baseline.py --config configs/local_cpu.yaml
python scripts/run_seqlet_clustering.py --config configs/local_cpu.yaml
python scripts/run_real_mpra_eval.py --config configs/local_cpu.yaml
python scripts/design_sequence.py --ensemble
```

See [reports/research_report.md](reports/research_report.md) and [reports/methodology.md](reports/methodology.md) for full details.
