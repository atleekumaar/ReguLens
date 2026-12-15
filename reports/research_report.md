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

![Model Efficiency Pareto](../results/figures/01_model_efficiency_pareto.png)

All deep models were trained on **Kaggle GPU (`cuda`, AMP enabled, 25 epochs)**; the classical 5-mer baseline was evaluated on the 3,000-sample local CPU test subset.

| Model | Params / Feats | Device | Time (s) | Peak Mem (MB) | Test Acc | Test Macro-F1 | Test AUROC | Test AUPRC |
|---|---|---|---|---|---|---|---|---|
| `scgram_cnn` (Model A) | `897,859` | Kaggle GPU | `138.32` | `135.14` | `0.6827` | `0.6569` | `0.8416` | `0.7201` |
| `lightweight_cnn` (Model B) | `51,203` | Kaggle GPU | `112.36` | `97.91` | `0.6802` | `0.6507` | `0.8345` | `0.7014` |
| `hybrid_transformer` (Model C) | `212,579` | Kaggle GPU | `155.18` | `156.21` | `0.6850` | **`0.6685`** | `0.8367` | `0.7080` |
| `NT-v2-50M` (frozen + MLP) | `53,534,401` + `132,099` | Kaggle GPU | `99.43` | `466.46` | `0.6682` | `0.6624` | `0.8452` | `0.7157` |
| `NT-v2-50M` (fine-tuned last 2) | `53.67M` (`8.53M` train) | Kaggle GPU | `315.41` | `551.84` | `0.6832` | `0.6660` | **`0.8493`** | **`0.7217`** |

### Key Findings
1. **Parameter & VRAM Efficiency vs. Foundation Model:** `lightweight_cnn` uses **17.5× fewer parameters** than `scgram_cnn` (`51,203` vs. `897,859`) and **1,048× fewer parameters** than `NT-v2-50M` (`53.67M` total) with **4.8× less peak VRAM** (`97.91 MB` vs. `466.46 MB`), while staying within `0.0117` Macro-F1 of `NT-v2-50M`.
2. **Enhancer Discrimination:** `hybrid_transformer` (`212,579` params) achieved the highest overall **Test Macro-F1 (`0.6685`)** and strongest enhancer F1 (`0.5339` vs. `0.5330` for `NT-v2-50M`, `0.5047` for `scgram_cnn`, and `0.4801` for `lightweight_cnn`), whereas enhancers remain harder to separate than promoters (`F1 ~ 0.70–0.72`) from sequence alone without chromatin/TF footprinting data.

## 4. Chromosome-Level Generalization, LOCO-CV & Ablation (`phase6_generalization.json`, `loco_ablation_summary.json`)
- **Temperature Scaling (fitted on `val`):** Reduced Test ECE from `0.1013` to `0.0520` (`hybrid_transformer`) and from `0.1400` to `0.0551` (`lightweight_cnn`).
- **Per-Chromosome Consistency:** On unseen `chr20` (`n=2,841`), `chr21` (`n=1,603`), and `chrX` (`n=2,847`), `hybrid_transformer` maintained Macro-F1 between `0.6516` and `0.6739` (`AUROC 0.8285–0.8485`). On `chrY` (`n=446`), Macro-F1 dropped (`0.3263`, `AUROC=NaN` due to class absence/imbalance), illustrating sex-chromosome distribution shift.
- **10-Fold LOCO-CV (`lightweight_cnn`, 10 epochs/fold across all `chr1–22 + chrX`):**
  - **Mean ± Std across all 10 folds:** Macro-F1 **`0.6671 ± 0.0088`** (range `0.6566–0.6869`), AUROC **`0.8360 ± 0.0069`** (range `0.8247–0.8462`).
- **Bootstrap 95% CIs (`n=500`, `7,737` test sequences) & McNemar's Tests (`results/stats_and_sanity.json`):**
  - `scgram_cnn`: Macro-F1 `0.6721` `[0.6610, 0.6832]`, AUROC `0.8415` `[0.8346, 0.8487]`
  - `hybrid_transformer`: Macro-F1 `0.6608` `[0.6503, 0.6711]`, AUROC `0.8311` `[0.8231, 0.8378]` (vs. `scgram_cnn` McNemar `p = 0.6993`; vs. `lightweight_cnn` `p = 0.0187`)
  - `lightweight_cnn`: Macro-F1 `0.6521` `[0.6418, 0.6627]`, AUROC `0.8332` `[0.8259, 0.8403]`
- **RC-Augmentation Ablation (`fold_0`):** With RC augmentation (`Macro-F1=0.6595`, `AUROC=0.8271`, `45.16s`) vs. without (`Macro-F1=0.6618`, `AUROC=0.8275`, `22.87s`).
- **3-Seed Stability (`seeds 42, 43, 44`, 15 epochs on Kaggle GPU, `multiseed_and_context_ablation.json`):**
  - `lightweight_cnn`: Macro-F1 **`0.6694 ± 0.0010`**, AUROC **`0.8362 ± 0.0074`**
  - `hybrid_transformer`: Macro-F1 **`0.6892 ± 0.0120`** (up to `0.7020`), AUROC **`0.8501 ± 0.0069`** (up to `0.8597`)
- **Context-Length Ablation (`lightweight_cnn`, unpadded real DNA):** `100 bp` (`Macro-F1=0.6131`, `AUROC=0.7897`) → `200 bp` (**`Macro-F1=0.6771`**, **`AUROC=0.8435`**) → `300 bp` (`Macro-F1=0.6675`, `AUROC=0.8312`). (*Note: `512/1000 bp` requires raw `GRCh38` FASTA extraction since `promoter_all` in `NT-revised` is 300 bp max.*)

- **Calibration & Generalization Figure:** ![Chromosome Generalization & Calibration](../results/figures/02_chromosome_generalization_and_calibration.png)

## 5. Explainability, Cross-Model Consistency & Limitations (`xai_summary.json`, `cross_model_xai.json`)
- **Cross-Model Attribution Consistency (`n=60` test sequences):** `lightweight_cnn` vs. `hybrid_transformer` showed the highest nucleotide-level IG correlation (`r = 0.1623 ± 0.1981`), compared to `scgram_cnn` vs. `hybrid_transformer` (`0.0952 ± 0.1606`) and `scgram_cnn` vs. `lightweight_cnn` (`0.0866 ± 0.1809`).
- **XAI Weight-Randomization Sanity Check (`lightweight_cnn`, `n=20`):** Trained vs. weight-randomized IG correlation collapsed to `r = 0.0341 ± 0.0514` (`passed_sanity_check: true`).
- **Full JASPAR 2024 CORE Vertebrates (`879` PFMs, `1,000` top-IG windows/class, `results/kaggle_run_v10/ReguLens/results/jaspar_fdr_enrichment.json`):** Statistically significant promoter enrichment after 879-way BH-FDR correction for **`Ahr::Arnt`** (`66` vs. `26` hits, `OR=2.65`, `fdr_q = 0.0041`) and **`SP5`** (`25` vs. `4` hits, `OR=6.38`, **`fdr_q = 0.0079`**).
- **Motif-Disruption Variant Test (`hybrid_transformer`, `n=40`):** Disrupting the top-1 IG-attributed 10-bp motif span caused a larger probability drop (`mean_delta = -0.0112`) than matched random flank spans (`-0.0008`, one-sided Mann-Whitney `U = 608.0`, `p = 0.0327`).
- **TF-MoDISco-Style Seqlet Clustering (`results/seqlet_clusters.json`):** Extracted `166` promoter seqlets (`21` clusters) and `155` enhancer seqlets (`13` clusters) from `hybrid_transformer` IG maps, recovering consolidated PWMs matching `ZNF417` (`r=0.7064`), `MAZ/SP5` (`r=0.7742/0.7402`), `HAND2` (`r=0.9277`) in promoters and `MYB` (`r=0.8294`) in enhancers.
- **Limitation:** Sequence-only classification omits cell-type-specific chromatin accessibility and TF occupancy (which `scGRAM` uses), and model-attributed motif matches are hypotheses requiring experimental validation.

![Cross-Model Motif Enrichment](../results/figures/03_cross_model_motif_enrichment.png)

## 6. Constrained Natural-Language-Guided Regulatory DNA Design (`src/design/nl_designer.py`, `results/nl_design_example.json`)
- **Multi-Objective Oracle Optimization:** Parses natural-language specifications into target class, counter-target suppression, GC-content target, and JASPAR motif constraints, then optimizes candidate sequences using a **calibrated 2-model ensemble** (`hybrid_transformer` + `lightweight_cnn`, temperature-scaled) via motif-aware placement and directed In-Silico Mutagenesis (`ISM`).
- **Verified Local CPU Demo (`scripts/design_sequence.py --ensemble`):**
  - *Prompt:* `"Design an enhancer sequence with AP-1 and ETS1 motifs without promoter activity around 50% GC"`
  - *Result:* `P(enhancer)` increased from `0.5007` to `0.8364` (`+0.3357` over `10` edits), `P(promoter)` remained low (`0.0511`), and GC converged from `0.463` to `0.487`.
  - *Post-Design Integrated Gradients Verification:* The inserted `AP-1 + ETS1` motifs captured `24.42%` of total positive IG attribution (**`5.23×` enrichment over uniform**).
- **Batch Single- vs. Ensemble-Oracle Benchmark (`n=20` real background sequences, held-out 3rd evaluator `scgram_cnn`, `results/batch_design_eval.json`):**
  - `single_lightweight_cnn`: Held-out `scgram_cnn` `ΔP = +0.0782`, `JSD = 0.00330`, `IG motif enrichment = 2.43×`
  - `ensemble_hyb_plus_light`: Held-out `scgram_cnn` `ΔP = +0.0751`, **`JSD = 0.00288` (lower compositional drift)**, **`IG motif enrichment = 5.17×` (>2× stronger motif focus)**
- **Caveat:** Designed sequences are *in-silico* oracle optimizations and require experimental validation (e.g., MPRA/STARR-seq) before biological claims.

## 7. Zero-Shot Cross-Dataset & Wet-Lab MPRA Generalization (`cross_dataset_eval.json`, `variant_and_motif_ablation.json`, `real_mpra_eval.json`)
- **Enhancers (`Genomic_Benchmarks_human_enhancers_ensembl`, balanced `n=4,000`):**
  - Kaggle GPU eval: `scgram_cnn` AUROC `0.7174` (`AUPRC 0.6869`), `hybrid_transformer` AUROC `0.7114` (`0.6862`), `lightweight_cnn` AUROC `0.7076` (`0.6625`).
- **Non-TATA Promoters (`Genomic_Benchmarks_human_nontata_promoters`, balanced `n=2,000`):**
  - `hybrid_transformer` zero-shot: **AUROC `0.8407`**, **AUPRC `0.8701`**.
- **Experimental Wet-Lab MPRA (`HuggingFaceBio/malinois-mpra-regression`, `test` split `n=3,000`, zero retraining):**
  - `scgram_cnn`: **AUROC `0.6231`**, **Spearman `r = 0.2262`** (`p = 4.11e-36`) vs. `max(K562, HepG2, SKNSH) log2FC`
  - `lightweight_cnn`: **AUROC `0.6061`**, **Spearman `r = 0.1942`** (`p = 7.03e-27`)
  - `hybrid_transformer`: **AUROC `0.5968`**, **Spearman `r = 0.1747`** (`p = 5.36e-22`)
