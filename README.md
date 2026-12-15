# ReguLens — AI for Regulatory DNA Sequence Analysis (Built on scGRAM)

ReguLens is an explainable computational genomics research platform built on **[GudaLab/scGRAM](https://github.com/GudaLab/scGRAM)** (GPL-3.0). It classifies 300-bp human (`GRCh38`) DNA sequences into **Background**, **Promoter**, and **Enhancer** elements under strict chromosome-disjoint splits, compares classical, CNN, and Hybrid CNN-Transformer models, and provides nucleotide-level explainability with motif extraction and JASPAR comparison as an interpretable sequence-oracle foundation for regulatory DNA analysis and sequence design.

## Attribution & License

- **Upstream Foundation:** [GudaLab/scGRAM](https://github.com/GudaLab/scGRAM) is preserved unmodified in `original_scgram/` and reused for `ConvBlock`, `FocalLoss`, `PositionalEncoding`, and `10_loco_cv_folds.py`.
- **License:** Distributed under **GNU General Public License v3.0** (`original_scgram/LICENSE`). Vendored third-party code in `original_scgram/benchmarks/sei_src/` retains its upstream license.

## Hardware Policy

- **Local machine:** Strictly CPU-only (`torch.device("cpu")`). Local CUDA / NVIDIA GPU is never initialized or used (`configs/local_cpu.yaml`).
- **Kaggle GPU / CPU:** Deep learning training, multi-model comparison, and batch XAI run remotely on Kaggle via `notebooks/regulens_kaggle_train.ipynb` (`configs/kaggle_gpu.yaml` with fallback to `configs/kaggle_cpu.yaml`).

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run unit tests (local CPU)
python -m pytest -v

# 3. Stream HF dataset & run Phase 2 baselines (local CPU)
python scripts/run_phase2_baseline.py --config configs/local_cpu.yaml
```

## Key Results & Visuals

![Model Efficiency Pareto](results/figures/01_model_efficiency_pareto.png)
![Chromosome Generalization & Calibration](results/figures/02_chromosome_generalization_and_calibration.png)
![Cross-Model Motif Enrichment](results/figures/03_cross_model_motif_enrichment.png)

## Kaggle GPU Execution

```bash
kaggle kernels push -p notebooks
kaggle kernels status atulshukla2072/regulens-kaggle-gpu-training
kaggle kernels output atulshukla2072/regulens-kaggle-gpu-training -p results/kaggle_run
```
