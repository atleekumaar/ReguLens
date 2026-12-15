# scGRAM Codebase Audit (`GudaLab/scGRAM`)

**Audit Date:** 2026-12-15  
**Source Repository:** https://github.com/GudaLab/scGRAM (cloned into `original_scgram/`)  
**License:** GNU General Public License v3.0 (`original_scgram/LICENSE`). Vendored `benchmarks/sei_src/` retains its own upstream FunctionLab license.  
**Purpose:** Evaluate what is already implemented and reusable in `scGRAM`, what requires modification, and what must be newly built for **ReguLens**.

---

## 1. Executive Summary

`scGRAM` (*single-cell Genomic Regulatory Annotation Model*) is a multi-modal, multi-label deep learning pipeline designed to classify 512-bp open-chromatin peaks from single-nucleus ATAC-seq (BICCN whole human brain) into regulatory categories (`enhancer`, `promoter`, `genic`, `silencer`, or 5/7-class schemes) using **DNA sequence + 879-dim TF footprint profiles + 5-dim tabular peak statistics**.

For **ReguLens** (sequence-driven regulatory DNA classification of **Promoter vs. Enhancer vs. Background** with nucleotide-level XAI, lightweight Kaggle/CPU execution, and a Streamlit research dashboard):
- **Strong reusable foundation:** Chromosome-disjoint splits (`chr1–17` / `chr18–20` / `chr21,22,X`), 10-fold LOCO-CV fold generator, `FocalLoss`, 1D CNN / Transformer / Hybrid CNN-Transformer architectural patterns, 6-mer classical baseline logic, and post-hoc prior calibration math.
- **Requires modification:** Decoupling the PyTorch models from mandatory 879-d TF-footprint + 5-d tabular inputs so they can operate in **sequence-only** mode; replacing hardcoded `/path/to/scgram` paths, SLURM/DDP assumptions, and TB-scale DuckDB/mmap pipelines with lightweight, YAML-configured (`local_cpu`, `kaggle_cpu`, `kaggle_gpu`) data loaders.
- **Missing (core ReguLens contributions):** Nucleotide-level explainability (Integrated Gradients, Saliency, In-Silico Mutagenesis, CAM/SHAP), high-attribution motif extraction, Logomaker sequence logos, JASPAR motif comparison, a public sequence-only dataset builder (ENCODE cCREs / FANTOM5 + GRCh38), unit tests, and the Streamlit scientific dashboard.

---

## 2. Feature-by-Feature Classification

| Component | Status | Location in `original_scgram/` | Assessment & ReguLens Action |
|---|---|---|---|
| **1. Repository Architecture & Config** | Partially implemented / needs modification | `config.sh`, `apply_config.sh`, `run_pipeline.sh`, `environment.yml`, `requirements.txt` | Uses bash `sed` placeholder replacement (`/path/to/scgram`), Conda + SLURM `.sbatch` templates. Replace in ReguLens with `configs/{local_cpu,kaggle_cpu,kaggle_gpu}.yaml` and Python CLI args. |
| **2. Model Implementations (CNN, Transformer, Hybrid)** | Partially implemented / requires modification | `pipeline/03_model.py` (`RegulatoryClassifier`, `TransformerClassifier`, `HybridCNNTransformer`, `FocalLoss`) | Clean PyTorch modules, **but `forward(seq, tf_feat, tab_feat)` strictly requires TF + tabular branches**. Adapt/wrap for sequence-only `(B, L, 4)` input and add a lightweight CNN tailored for 3-class sequence classification. |
| **3. Classical ML Baselines** | Partially implemented / requires modification | `benchmarks/run_classical.py` (`logistic-tf`, `logistic-kmer`, `xgboost`) | `kmer_counts()` (6-mer L1-normalized) and `SGDClassifier`/`XGBoost` logic are reusable, but hardcoded to mmap `seq8_*.npy` and multi-label `lab4`. Refactor for 3-class Promoter/Enhancer/Background + TF-IDF k-mer option. |
| **4. DNA Foundation Model Benchmarks** | Partially implemented / requires modification | `benchmarks/run_deep.py` (`basset`, `sei`, `dnabert2`, `hyenadna`, `nt`, `caduceus`) | Useful reference for DNABERT-2 SDPA patching and frozen-embedding probing. Requires older pinned stack (`torch==2.0.1`, `transformers==4.29`, `triton==2.0.0`, `mamba_ssm`). Only investigate DNABERT/DNABERT-2 if compatible with Kaggle GPU limits. |
| **5. Data Preprocessing & Dataset Pipeline** | Partially implemented / incompatible scale | `pipeline/01_derive_uncharacterized.py`, `02_aggregate_training_data.py`, `02b..02f`, `03_model.py` (`RegulomeDataset`) | Built for ~2 TB BICCN snATAC-seq overlap CSVs using DuckDB + custom uint8/bitpacked mmap chunks. Input accessions in `data/README.md` are marked `TODO`. Build a lightweight sequence-only dataset pipeline (e.g., ENCODE cCREs + GRCh38) with deduplication and non-overlapping interval checks. |
| **6. Training & Inference Scripts** | Partially implemented / requires modification | `pipeline/04_train.py`, `05_predict_uncharacterized.py` | Assumes multi-GPU `torchrun` DDP and CUDA. Needs device-policy enforcement (`torch.device("cpu")` locally, Kaggle GPU/CPU remotely), checkpoint resume, and runtime/memory logging. |
| **7. Chromosome-Based Splits & LOCO-CV** | **Already implemented and reusable** | `pipeline/04_train.py` (`TRAIN_CHROMS`, `VAL_CHROMS`, `TEST_CHROMS`), `evaluation/10_loco_cv_folds.py` | `TRAIN = chr1–17`, `VAL = chr18–20`, `TEST = {chr21, chr22, chrX}`, plus size-balanced 10-fold LOCO-CV (`10_loco_cv_folds.py`). Directly reusable! |
| **8. Evaluation Metrics & Calibration** | **Already implemented and reusable** | `pipeline/04_train.py`, `evaluation/07_calibrate_predictions.py`, `11_aggregate_loco.py`, `13_compute_f1_at_best.py` | Computes Macro-F1, Weighted-F1, AUROC (OvR), AUPRC, confusion matrix, per-class report, and Bayes prior-shift correction. Reusable with minor extensions for calibration curves and runtime/VRAM tracking. |
| **9. Nucleotide-Level Explainability (XAI)** | **Missing** | *(None — only dataset-level TF enrichment in `evaluation/09_tf_enrichment_heatmap.py`)* | No Integrated Gradients, Saliency, In-Silico Mutagenesis (ISM), CAM, or SHAP on DNA sequences. **Core new ReguLens module.** |
| **10. Motif Extraction, Logos & JASPAR** | **Missing** | *(None)* | No high-attribution span extraction, no PFM construction, no Logomaker sequence logos, no JASPAR motif database comparison. **Core new ReguLens module.** |
| **11. Interactive Dashboard (Streamlit)** | **Missing** | *(External web portal only; no app code in repo)* | No local/research UI for DNA/FASTA input, validation, prediction comparison, nucleotide attribution, sequence logos, or research metrics. **Core new ReguLens module.** |
| **12. Unit Tests & Provenance Tracking** | **Missing** | *(None — no `tests/` directory)* | No automated tests for preprocessing, model I/O, inference, or explainability; no config/provenance manifest. **New ReguLens requirement.** |

---

## 3. Detailed Technical Findings

### 3.1 Architecture & Dependencies
- **Main environment (`requirements.txt`):** `torch>=2.1.0`, `numpy>=1.24.0`, `pandas>=2.0.0`, `pysam>=0.22.0`, `scikit-learn>=1.3.0`, `matplotlib>=3.7.0`, `seaborn>=0.12.0` (plus `duckdb` used in `02_aggregate_training_data.py` and `xgboost` in `benchmarks/run_classical.py`).
- **Windows compatibility note:** `pysam` can be difficult to build on Windows without WSL/conda; `pyfaidx` or `biopython` provides clean cross-platform FASTA parsing on Windows 11.
- **Model parameter & input structure (`pipeline/03_model.py`):**
  - `RegulatoryClassifier`: 3x `ConvBlock` (`channels=(320, 256, 128)`, `kernels=(8, 8, 4)`, `pools=(4, 4, 4)`), global avg+max pooling (`256-d`) -> `Linear(256, 256)`, fused with `tf_branch` (`879 + 5 -> 256 -> 128`).
  - `TransformerClassifier`: `Linear(4, 128)` + sinusoidal `PositionalEncoding` + `[CLS]` + 4-layer `TransformerEncoder` (`nhead=8`, `dim_feedforward=512`), fused with `tf_branch`.
  - `HybridCNNTransformer`: 2-layer CNN front-end (`4 -> 128 -> 128`, `MaxPool1d(2)` x2 reducing `512 -> 128` tokens) + 2-layer `TransformerEncoder`, fused with `tf_branch`.

### 3.2 Existing Limitations & Reproducibility Issues in `scGRAM`
1. **Unresolved Data/Weight Links:** `original_scgram/README.md` and `data/README.md` list `TODO` for BICCN/Siletti accessions, Zenodo DOI, and paper citation. The ~2 TB raw overlap dataset is not directly downloadable from the repo.
2. **Hardcoded Paths:** `benchmarks/run_classical.py`, `benchmarks/run_deep.py`, and `evaluation/09_tf_enrichment_heatmap.py` hardcode `BASE = "/path/to/scgram"` unless `apply_config.sh` (a bash `sed` script) is run.
3. **Prior-Shift / Thresholding Caveat:** As explicitly noted in `evaluation/07_calibrate_predictions.py`, `04_train.py` uses `DistributedWeightedRandomSampler` (uniform class prior) without saving validation probabilities, so threshold tuning in `07_calibrate_predictions.py` notes test-set overfitting risk. ReguLens must save **validation** probabilities for threshold/calibration tuning and keep **test** strictly untouched until final evaluation.
4. **No Sequence-Only Inference Path:** None of the models in `03_model.py` can score a raw DNA sequence without providing an 879-d TF vector and 5-d tabular vector.

---

## 4. Attribution & Licensing Compliance

- `original_scgram/` is preserved unmodified inside `ReguLens/original_scgram/`.
- ReguLens will cite GudaLab/scGRAM (`https://github.com/GudaLab/scGRAM`) and respect its **GPL-3.0** license.
- `benchmarks/sei_src/` will not be redistributed as GPL-3.0 code; if referenced, its upstream FunctionLab license will be preserved.
