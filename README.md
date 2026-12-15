# ReguLens — AI for Regulatory DNA Sequence Analysis (Built on scGRAM)

[![Interactive Dashboard](https://img.shields.io/badge/Interactive_Report-GitHub_Pages-2ea44f)](https://atleekumaar.github.io/ReguLens/)
[![Kaggle GPU Notebook](https://img.shields.io/badge/Kaggle-GPU_Training_Notebook-20BEFF?logo=kaggle)](https://www.kaggle.com/code/atulshukla2072/regulens-kaggle-gpu-training)
[![1-Page Abstract](https://img.shields.io/badge/PDF-1--Page_Abstract-red)](reports/ReguLens_1Page_Abstract.pdf)

ReguLens is an explainable computational genomics research platform built on **[GudaLab/scGRAM](https://github.com/GudaLab/scGRAM)** (GPL-3.0). It classifies 300-bp human (`GRCh38`) DNA sequences into **Background**, **Promoter**, and **Enhancer** elements under strict chromosome-disjoint splits, benchmarks lightweight sequence models against a 53.67M-parameter DNA foundation model (`NT-v2-50M`), and provides sanity-checked nucleotide-level explainability, JASPAR 2024 motif discovery, wet-lab MPRA zero-shot validation, and constrained ensemble sequence design.

> **Interactive visualizations, chromosome generalization, and sequence design diffs:** [https://atleekumaar.github.io/ReguLens/](https://atleekumaar.github.io/ReguLens/) ([docs/index.html](docs/index.html))

---

## 1. Original scGRAM vs. ReguLens (What's New)

| Dimension | Original scGRAM (`GudaLab/scGRAM`) | ReguLens (This Work) |
|---|---|---|
| **Input & Data Scale** | Multi-modal (512-bp DNA + 879 TF footprints + 5 tabular); ~2 TB BICCN snATAC-seq | **Sequence-only 300-bp `GRCh38`** streamed from HF Hub (`63,507` non-overlapping, length-controlled seqs) |
| **Model Efficiency** | 897,859-param 3-layer CNN / Hybrid | **`51,203`-param `lightweight_cnn`** (17.5× smaller) & **`212,579`-param `hybrid_transformer`** (`0.6892 ± 0.0120` 3-seed Macro-F1, matching/beating `NT-v2-50M`) |
| **Generalization & Calibration** | Fixed split / LOCO-CV without validation calibration | **10-fold LOCO-CV (`0.6671 ± 0.0088`)**, validation temperature scaling, plus **zero-shot `GenomicBenchmarks` & wet-lab `malinois-mpra`** |
| **Explainability & Motifs** | Dataset-level TF enrichment only | **Nucleotide IG / Saliency / ISM**, weight-randomization sanity check, **879-PFM JASPAR 2024 FDR enrichment**, & *de novo* seqlet clustering |
| **Sequence Design** | Annotation only | **Constrained NL-guided ensemble design** (`5.17×` IG motif enrichment, `0.00288` dinucleotide JSD) |

![Research Delta Overview](results/figures/06_architecture_delta_overview.png)

---

## 2. Dataset & Leakage-Resistant Splits (`GRCh38`, `300 bp`)

Streamed from `InstaDeepAI/nucleotide_transformer_downstream_tasks_revised` (`promoter_all` and `enhancers`), center-cropped to a uniform **300 bp** (removing the 300-bp vs. 400-bp length artifact), exact/reverse-complement deduplicated, and filtered for overlapping genomic intervals (`63,507` total sequences):

| Split | Chromosomes | Total | Background | Promoter | Enhancer |
|---|---|---:|---:|---:|---:|
| **Train** | `chr1`–`chr17` | `52,270` | `25,794` | `12,819` | `13,657` |
| **Validation** | `chr18`–`chr19` | `3,500` | `1,388` | `1,328` | `784` |
| **Test (Held-Out)** | `chr20, chr21, chrX, chrY` | `7,737` | `4,436` | `1,383` | `1,918` |

---

## 3. Model Efficiency vs. DNA Foundation Models (`NT-v2-50M`)

| Model | Params | Peak VRAM (MB) | Test Macro-F1 | 95% Bootstrap CI | Test AUROC |
|---|---:|---:|---:|---:|---:|
| `scgram_cnn` (seq-only) | `897,859` | `135.14` | `0.6569` | `[0.6610, 0.6832]` *(calib.)* | `0.8416` |
| `lightweight_cnn` | **`51,203`** | **`97.91`** | `0.6507` (`0.6694 ± 0.0010` 3-seed) | `[0.6418, 0.6627]` | `0.8345` |
| **`hybrid_transformer`** | `212,579` | `156.21` | **`0.6685`** (`0.6892 ± 0.0120` 3-seed) | `[0.6503, 0.6711]` | `0.8367` |
| `NT-v2-50M` (frozen + MLP) | `53.67M` | `466.46` | `0.6624` | — | `0.8452` |
| `NT-v2-50M` (fine-tuned last 2) | `53.67M` (`8.53M` train) | `551.84` | `0.6660` | — | **`0.8493`** |

- **Statistical Significance (McNemar's test):** `hybrid_transformer` significantly outperforms `lightweight_cnn` (`p = 0.0187`), while `hybrid_transformer` vs. `scgram_cnn` (`p = 0.6993`) is statistically comparable at **4.2× fewer parameters**.
- **Error Analysis:** Promoters achieve `F1 ~ 0.70`, whereas Enhancers (`F1 = 0.4801–0.5339`) account for most confusion against Background in sequence-only models without chromatin/TF footprinting.

![Model Efficiency Pareto](results/figures/01_model_efficiency_pareto.png)
![Confusion Matrices & Per-Class F1](results/figures/04_confusion_matrices_and_per_class_f1.png)

---

## 4. Chromosome Generalization, 10-Fold LOCO-CV & Calibration

| Experiment | Setting / Scope | Result |
|---|---|---|
| **10-Fold LOCO-CV (`lightweight_cnn`)** | All `chr1–22 + chrX` rotations | Macro-F1 **`0.6671 ± 0.0088`**, AUROC **`0.8360 ± 0.0069`** |
| **Calibration (Temp. Scaling on `val`)** | `hybrid_transformer` Test ECE (Before → After) | `0.1013` → **`0.0520`** (`T = 0.7443`) |
| **Calibration (Temp. Scaling on `val`)** | `lightweight_cnn` Test ECE (Before → After) | `0.1400` → **`0.0551`** (`T = 0.5353`) |
| **Honest Failure Mode (`chrY`)** | Held-out `chrY` (`n=446`) | Macro-F1 drops to `0.3263` (`hybrid_transformer`), illustrating sex-chromosome distribution shift |

![Chromosome Generalization & Calibration](results/figures/02_chromosome_generalization_and_calibration.png)

---

## 5. Zero-Shot External & Wet-Lab MPRA Generalization

| External Benchmark (Zero-Shot, No Retraining) | `scgram_cnn` | `lightweight_cnn` | `hybrid_transformer` |
|---|---:|---:|---:|
| **`GenomicBenchmarks` Human Enhancers** (`n=4,000`, `enh_vs_bg` AUROC) | `0.6489` | **`0.7281`** | `0.7015` |
| **`GenomicBenchmarks` Non-TATA Promoters** | — | **AUROC `0.8407`** | — |
| **Wet-Lab `malinois-mpra-regression`** (`n=3,000`, Active AUROC) | **`0.6231`** | `0.6061` | `0.5968` |
| **Wet-Lab `malinois-mpra-regression`** (Spearman `r` vs. max log2FC) | **`0.2262`** (`p = 4.11e-36`) | `0.1942` (`p = 7.03e-27`) | `0.1747` (`p = 5.36e-22`) |

---

## 6. Explainability Sanity Checks & JASPAR 2024 Motif Discovery

- **Weight-Randomization Sanity Check (`n=20`):** Trained vs. randomized-weight Integrated Gradients correlation is near zero (`r = 0.0341 ± 0.0514`), confirming attributions reflect learned sequence grammar rather than edge/input artifacts.
- **Motif-Disruption Perturbation:** Ablating top-attributed windows causes a significant drop in predicted class probability (`p = 0.0327`).
- **JASPAR 2024 FDR Enrichment (`879` PFMs):** Benjamini–Hochberg FDR-significant promoter motifs include `Ahr::Arnt` (`fdr_q = 0.0041`) and `SP5` (`fdr_q = 0.0079`), alongside *de novo* seqlet clusters (`results/figures/seqlet_clusters/`).
- **Scientific Caveat:** Model-attributed motif matches are computational hypotheses and require independent experimental validation (e.g., MPRA/CRISPR) to establish *in-vivo* causality.

![Cross-Model Motif Enrichment](results/figures/03_cross_model_motif_enrichment.png)

---

## 7. Constrained Natural-Language-Guided Sequence Design

Batch evaluation (`n=20` sequences; prompt: *"Design an enhancer sequence with AP-1 and ETS1 motifs without promoter activity around 50% GC"*):

| Design Mode | Mean Oracle `ΔP(enh)` | Held-Out `scgram_cnn` `ΔP(enh)` | Dinucleotide JSD (lower=better) | IG Motif Enrichment |
|---|---:|---:|---:|---:|
| Single Oracle (`lightweight_cnn`) | `+0.2797` | `+0.0782 ± 0.0307` | `0.00330` | `2.43×` |
| **Calibrated Ensemble (`hybrid + lightweight`)** | `+0.2782` | `+0.0751 ± 0.0367` | **`0.00288`** | **`5.17×`** |

![NL-Guided DNA Design Trajectory](results/figures/05_nl_design_before_after.png)

---

## 8. Hardware Policy, Quickstart & Attribution

- **Local Machine:** Strictly CPU-only (`torch.device("cpu")`). Local CUDA / NVIDIA GPU is never initialized or used (`configs/local_cpu.yaml`).
- **Kaggle GPU / CPU:** Deep learning training, `NT-v2-50M` fine-tuning, and large-scale XAI run remotely via [notebooks/regulens_kaggle_train.ipynb](notebooks/regulens_kaggle_train.ipynb) (`configs/kaggle_gpu.yaml`).

```bash
# 1. Clone with scGRAM submodule
git clone --recursive https://github.com/atleekumaar/ReguLens.git
cd ReguLens

# 2. Install dependencies & run unit tests (21 tests, local CPU)
pip install -r requirements.txt
python -m pytest -v

# 3. Local CPU baseline, seqlet clustering, MPRA eval & NL-guided design
python scripts/run_phase2_baseline.py --config configs/local_cpu.yaml
python scripts/run_seqlet_clustering.py --config configs/local_cpu.yaml
python scripts/run_real_mpra_eval.py --config configs/local_cpu.yaml
python scripts/design_sequence.py --ensemble
```

- **Upstream Foundation:** [GudaLab/scGRAM](https://github.com/GudaLab/scGRAM) is preserved unmodified in `original_scgram/` and reused for `ConvBlock`, `FocalLoss`, `PositionalEncoding`, and `10_loco_cv_folds.py`.
- **License & Citation:** Released under **GNU General Public License v3.0** (`original_scgram/LICENSE`). See [CITATION.cff](CITATION.cff), [reports/research_report.md](reports/research_report.md), and [reports/methodology.md](reports/methodology.md).
