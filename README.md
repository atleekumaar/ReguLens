# ReguLens — AI for Regulatory DNA Sequence Analysis (Built on scGRAM)

[![Interactive Dashboard](https://img.shields.io/badge/Interactive_Report-docs%2Findex.html-2ea44f)](https://atleekumaar.github.io/ReguLens/)
[![Kaggle GPU Notebook](https://img.shields.io/badge/Kaggle-GPU_Training_Notebook-20BEFF?logo=kaggle)](https://www.kaggle.com/code/atulshukla2072/regulens-kaggle-gpu-training)

ReguLens is an explainable computational genomics research platform built on **[GudaLab/scGRAM](https://github.com/GudaLab/scGRAM)** (GPL-3.0). It classifies 300-bp human (`GRCh38`) DNA sequences into **Background**, **Promoter**, and **Enhancer** elements under strict chromosome-disjoint splits, compares classical, CNN, and Hybrid CNN-Transformer models, and provides nucleotide-level explainability, JASPAR motif matching, and natural-language-guided sequence design.

![Research Delta Overview](results/figures/06_architecture_delta_overview.png)

---

## Key Research Findings

1. **17.5× Parameter Efficiency with Minimal Accuracy Loss:** `lightweight_cnn` (`51,203` params, `97.91 MB` peak VRAM) achieves `0.6507` Test Macro-F1 — within `0.0062` of the sequence-adapted `scgram_cnn` (`897,859` params, `0.6569` Macro-F1).
2. **Hybrid CNN-Transformer Leads Overall & Enhancer Discrimination:** `hybrid_transformer` (`212,579` params) achieves the highest held-out **Test Macro-F1 (`0.6685`)** and strongest enhancer F1 (`0.5339` vs. `0.5047` for `scgram_cnn`).
3. **Consistent Unseen-Chromosome Generalization:** Across 3-fold Leave-One-Chromosome-Group-Out CV (`lightweight_cnn`, 10 epochs/fold), Macro-F1 is **`0.6621 ± 0.0092`** and AUROC is **`0.8304 ± 0.0029`**. On `chrY` (`n=446`), Macro-F1 drops (`0.3263`), highlighting sex-chromosome distribution shift.
4. **Calibration & Motif Hypotheses:** Validation-fitted temperature scaling reduces Test ECE from `0.1013` to `0.0520` (`hybrid_transformer`) and from `0.1400` to `0.0551` (`lightweight_cnn`). Integrated Gradients + JASPAR matching recovers `SP1 (GC-box)` in Promoters and `ETS1` / `AP-1 (FOS::JUN)` in Enhancers *(model-generated hypotheses requiring experimental validation)*.

---

## Dataset & Leakage-Resistant Splits (`GRCh38`, `300 bp`)

Streamed directly from `InstaDeepAI/nucleotide_transformer_downstream_tasks_revised` (`promoter_all` and `enhancers` shards), center-cropped to a uniform **300 bp** (preventing length leakage), exact/reverse-complement deduplicated, and filtered for overlapping genomic intervals (`63,507` total sequences):

| Split | Chromosomes | Total | Background | Promoter | Enhancer |
|---|---|---:|---:|---:|---:|
| **Train** | `chr1`–`chr17` | `52,270` | `25,794` | `12,819` | `13,657` |
| **Validation** | `chr18`–`chr19` | `3,500` | `1,388` | `1,328` | `784` |
| **Test (Held-Out)** | `chr20, chr21, chrX, chrY` | `7,737` | `4,436` | `1,383` | `1,918` |

---

## Model Comparison (Kaggle GPU, 25 Epochs, AMP)

| Model | Params | Time (s) | Peak VRAM (MB) | Test Acc | Test Macro-F1 | Test AUROC | Test AUPRC |
|---|---:|---:|---:|---:|---:|---:|---:|
| `scgram_cnn` (Model A) | `897,859` | `138.32` | `135.14` | `0.6827` | `0.6569` | `0.8416` | `0.7201` |
| `lightweight_cnn` (Model B) | `51,203` | `112.36` | `97.91` | `0.6802` | `0.6507` | `0.8345` | `0.7014` |
| `hybrid_transformer` (Model C) | `212,579` | `155.18` | `156.21` | `0.6850` | **`0.6685`** | `0.8367` | `0.7080` |

*(Local CPU 5-mer Logistic Regression baseline on `n=3,000` test subset: `512` canonical features, Macro-F1 `0.6445`, AUROC `0.8185`, AUPRC `0.6886`.)*

![Model Efficiency vs Performance](results/figures/01_model_efficiency_pareto.png)

![Confusion Matrices and Per-Class F1](results/figures/04_confusion_matrices_and_per_class_f1.png)

---

## Chromosome Generalization, LOCO-CV & Calibration

| Experiment | Metric / Setting | Result |
|---|---|---|
| **3-Fold LOCO-CV (`lightweight_cnn`)** | Mean ± Std across folds 0–2 (`chr1,10,20` / `chr2,11,21` / `chr3,12,22`) | Macro-F1 **`0.6621 ± 0.0092`**, AUROC **`0.8304 ± 0.0029`** |
| **RC-Augmentation Ablation (Fold 0)** | With RC vs. Without RC | `0.6607` (`44.59s`) vs. `0.6599` (`22.67s`) |
| **Calibration (Temperature Scaling)** | `hybrid_transformer` Test ECE (Before → After) | `0.1013` → **`0.0520`** (`T = 0.7443`) |
| **Calibration (Temperature Scaling)** | `lightweight_cnn` Test ECE (Before → After) | `0.1400` → **`0.0551`** (`T = 0.5353`) |

![Chromosome Generalization and Calibration](results/figures/02_chromosome_generalization_and_calibration.png)

---

## Explainability & Cross-Model Motif Hypotheses

- **Pairwise IG Attribution Correlation (`n=60` test sequences):** `lightweight_cnn` vs. `hybrid_transformer` (`r = 0.1623 ± 0.1981`), `scgram_cnn` vs. `hybrid_transformer` (`r = 0.0952 ± 0.1606`), `scgram_cnn` vs. `lightweight_cnn` (`r = 0.0866 ± 0.1809`).
- **Natural-Language-Guided Sequence Design Demo (`scripts/design_sequence.py`):**
  - Prompt: `"Design an enhancer sequence with AP-1 and ETS1 motifs"`
  - `hybrid_transformer` calibrated score: `P(enhancer)` increased from `0.5456` → **`0.8274`** (**`+0.2818`** over `10` edits).

![Cross-Model Motif Enrichment](results/figures/03_cross_model_motif_enrichment.png)

![NL-Guided DNA Design Trajectory](results/figures/05_nl_design_before_after.png)

---

## Hardware Policy & Quickstart

- **Local machine:** Strictly CPU-only (`torch.device("cpu")`). Local CUDA / NVIDIA GPU is never initialized or used (`configs/local_cpu.yaml`).
- **Kaggle GPU / CPU:** Deep learning training, LOCO-CV, and batch XAI run remotely via `notebooks/regulens_kaggle_train.ipynb` (`configs/kaggle_gpu.yaml`).

```bash
# 1. Clone with scGRAM submodule
git clone --recursive https://github.com/atleekumaar/ReguLens.git
cd ReguLens

# 2. Install dependencies & run unit tests (16 tests, local CPU)
pip install -r requirements.txt
python -m pytest -v

# 3. Run NL-guided DNA design demo (local CPU)
python scripts/design_sequence.py --prompt "Design an enhancer sequence with AP-1 and ETS1 motifs"
```

## Attribution & License

- **Upstream Foundation:** [GudaLab/scGRAM](https://github.com/GudaLab/scGRAM) is preserved unmodified in `original_scgram/` and reused for `ConvBlock`, `FocalLoss`, `PositionalEncoding`, and `10_loco_cv_folds.py`.
- **License:** Released under **GNU General Public License v3.0** (`original_scgram/LICENSE`).
