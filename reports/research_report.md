# ReguLens Research Report

## 1. Research Objective
Investigate whether lightweight, sequence-only regulatory DNA classifiers inspired by **scGRAM** (`GudaLab/scGRAM`) can distinguish **Promoter**, **Enhancer**, and **Background** sequences under **chromosome-level distribution shift**, while recovering interpretable transcription factor motif hypotheses.

## 2. Dataset Provenance (`results/kaggle_run/ReguLens/data/processed/provenance.json`)
- **Source:** `InstaDeepAI/nucleotide_transformer_downstream_tasks_revised` (`Homo sapiens`, `GRCh38`), streaming `promoter_all` and `enhancers` parquet shards.
- **Leakage Controls:** Uniform **300 bp** center-cropping (removing 300 bp vs. 400 bp length artifact), exact + reverse-complement deduplication, and same-chromosome interval overlap removal.
- **Full Kaggle Split Sizes (`63,507` total sequences):**
  - **Train (`chr1`–`chr17`):** `52,270` (`25,794` background, `12,819` promoter, `13,657` enhancer)
  - **Val (`chr18`–`chr19`):** `3,500` (`1,388` background, `1,328` promoter, `784` enhancer)
  - **Test (`chr20`, `chr21`, `chrX`, `chrY`):** `7,737` (`4,436` background, `1,383` promoter, `1,918` enhancer)

## 3. Model Comparison on Kaggle GPU (`results/kaggle_run/ReguLens/results/phase4_model_comparison.json`)

All deep models were trained on **Kaggle GPU (`cuda`, AMP enabled, 25 epochs)**; the classical 5-mer baseline was evaluated on the 3,000-sample local CPU test subset.

| Model | Params / Feats | Device | Time (s) | Peak Mem (MB) | Test Acc | Test Macro-F1 | Test AUROC | Test AUPRC |
|---|---|---|---|---|---|---|---|---|
| `scgram_cnn` (Model A) | `897,859` | Kaggle GPU | `138.32` | `135.14` | `0.6827` | `0.6569` | `0.8416` | `0.7201` |
| `lightweight_cnn` (Model B) | `51,203` | Kaggle GPU | `112.36` | `97.91` | `0.6802` | `0.6507` | `0.8345` | `0.7014` |
| `hybrid_transformer` (Model C) | `212,579` | Kaggle GPU | `155.18` | `156.21` | `0.6850` | `0.6685` | `0.8367` | `0.7080` |

### Key Findings
1. **Parameter Efficiency:** `lightweight_cnn` uses **17.5× fewer parameters** (`51,203` vs. `897,859`) and **27.5% less peak VRAM** (`97.91 MB` vs. `135.14 MB`) than `scgram_cnn` while staying within `0.0062` Macro-F1 (`0.6507` vs. `0.6569`).
2. **Enhancer Discrimination:** `hybrid_transformer` achieved the highest overall **Test Macro-F1 (`0.6685`)** and strongest enhancer F1 (`0.5339` vs. `0.5047` for `scgram_cnn` and `0.4801` for `lightweight_cnn`), whereas enhancers remain harder to separate than promoters (`F1 ~ 0.70` across all models) from sequence alone without chromatin/TF footprinting data.

## 4. Chromosome-Level Generalization, LOCO-CV & Ablation (`phase6_generalization.json`, `loco_ablation_summary.json`)
- **Temperature Scaling (fitted on `val`):** Reduced Test ECE from `0.1013` to `0.0520` (`hybrid_transformer`) and from `0.1400` to `0.0551` (`lightweight_cnn`).
- **Per-Chromosome Consistency:** On unseen `chr20` (`n=2,841`), `chr21` (`n=1,603`), and `chrX` (`n=2,847`), `hybrid_transformer` maintained Macro-F1 between `0.6516` and `0.6739` (`AUROC 0.8285–0.8485`). On `chrY` (`n=446`), Macro-F1 dropped (`0.3263`, `AUROC=NaN` due to class absence/imbalance), illustrating sex-chromosome distribution shift.
- **3-Fold LOCO-CV (`lightweight_cnn`, 10 epochs/fold):**
  - `fold_0` (`chr1, chr10, chr20`): Macro-F1 `0.6607`, AUROC `0.8283`, AUPRC `0.7084`
  - `fold_1` (`chr2, chr11, chr21`): Macro-F1 `0.6515`, AUROC `0.8285`, AUPRC `0.7098`
  - `fold_2` (`chr3, chr12, chr22`): Macro-F1 `0.6740`, AUROC `0.8345`, AUPRC `0.7185`
  - **Mean ± Std:** Macro-F1 **`0.6621 ± 0.0092`**, AUROC **`0.8304 ± 0.0029`**.
- **RC-Augmentation Ablation (`fold_0`):** With RC augmentation (`Macro-F1=0.6607`, `AUROC=0.8283`, `44.59s`) vs. without (`Macro-F1=0.6599`, `AUROC=0.8245`, `22.67s`).

## 5. Explainability, Cross-Model Consistency & Limitations (`xai_summary.json`, `cross_model_xai.json`)
- **Cross-Model Attribution Consistency (`n=60` test sequences):** `lightweight_cnn` vs. `hybrid_transformer` showed the highest nucleotide-level IG correlation (`r = 0.1623 ± 0.1981`), compared to `scgram_cnn` vs. `hybrid_transformer` (`0.0952 ± 0.1606`) and `scgram_cnn` vs. `lightweight_cnn` (`0.0866 ± 0.1809`).
- **Class-Specific Motif Hypotheses:** Both `lightweight_cnn` and `hybrid_transformer` most frequently matched **`SP1 (GC-box)`** in Promoters (`12` and `11` hits) and **`ETS1` / `AP-1 (FOS::JUN)`** in Enhancers (`ETS1: 12–13`, `AP-1: 8–11`).
- **Limitation:** Sequence-only classification omits cell-type-specific chromatin accessibility and TF occupancy (which `scGRAM` uses), and model-attributed motif matches are hypotheses requiring experimental validation.

## 6. Constrained Natural-Language-Guided Regulatory DNA Design (`src/design/nl_designer.py`, `results/nl_design_example.json`)
- **Multi-Objective Oracle Optimization:** Parses natural-language specifications into target class, counter-target suppression, GC-content target, and JASPAR motif constraints, then optimizes candidate sequences using a **calibrated 2-model ensemble** (`hybrid_transformer` + `lightweight_cnn`, temperature-scaled) via motif-aware placement and directed In-Silico Mutagenesis (`ISM`).
- **Verified Local CPU Demo (`scripts/design_sequence.py --ensemble`):**
  - *Prompt:* `"Design an enhancer sequence with AP-1 and ETS1 motifs without promoter activity around 50% GC"`
  - *Result:* `P(enhancer)` increased from `0.5007` to `0.8364` (`+0.3357` over `10` edits), `P(promoter)` remained low (`0.0511`), and GC converged from `0.463` to `0.487`.
  - *Post-Design Integrated Gradients Verification:* The inserted `AP-1 + ETS1` motifs captured `24.42%` of total positive IG attribution (**`5.23×` enrichment over uniform**).
- **Caveat:** Designed sequences are *in-silico* oracle optimizations and require experimental validation (e.g., MPRA/STARR-seq) before biological claims.
