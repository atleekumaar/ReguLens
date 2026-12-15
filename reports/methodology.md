# ReguLens Methodology

## 1. Dataset & Leakage Prevention (`src/data/hf_stream.py`)
- **Source:** `InstaDeepAI/nucleotide_transformer_downstream_tasks_revised` (`Homo sapiens`, `GRCh38`), streaming only the `promoter_all` and `enhancers` parquet shards via Hugging Face Hub.
- **Length-Artifact Removal:** `enhancers` (400 bp) and `promoter_all` (300 bp) are center-cropped to a uniform **300 bp** window so sequence length cannot leak class identity.
- **Deduplication & Overlap Filtering:** Exact and reverse-complement duplicate sequences are removed; overlapping genomic intervals on the same chromosome are dropped before splitting.
- **Chromosome-Disjoint Splits:** `Train` (`chr1`–`chr17`), `Validation` (`chr18`–`chr19`, used for model selection & temperature-scaling calibration), and `Test` (`chr20`, `chr21`, `chrX`, `chrY`), supplemented by 10-fold Leave-One-Chromosome-Group-Out CV (`original_scgram/evaluation/10_loco_cv_folds.py`).

## 2. Models (`src/models/`, `scripts/run_nt_finetune.py`)
- **Classical Baseline:** L1-normalized canonical 5-mer frequencies (`512` features) + balanced Logistic Regression.
- **Model A (`scgram_cnn`):** Sequence-only adaptation of `scGRAM`'s 3-layer `ConvBlock` (`(320, 256, 128)`) + `FocalLoss`.
- **Model B (`lightweight_cnn`):** 15-bp motif-scanning stem (`96` channels) + 2 dilated depthwise-separable residual blocks + global avg/max pooling (`51,203` params).
- **Model C (`hybrid_transformer`):** 2-layer CNN front-end + sinusoidal `PositionalEncoding` + `[CLS]` + 2-layer `TransformerEncoder` (`212,579` params).
- **Foundation Model Baseline (`NT-v2-50M`):** `InstaDeepAI/nucleotide-transformer-v2-50m-multi-species` evaluated both as frozen embeddings + MLP and fine-tuned on the last 2 encoder blocks.

## 3. Explainable AI, Seqlet Discovery & Variant Validation
- **Nucleotide Attributions (`src/explainability/`):** Integrated Gradients, Input × Gradient Saliency, and In-Silico Mutagenesis (`ISM`), verified via weight-randomization sanity checks (`scripts/run_stats_and_xai_sanity.py`).
- **JASPAR 2024 & Seqlet Clustering (`src/motifs/`):** Full `879`-motif JASPAR 2024 CORE Vertebrates `.meme` enrichment with one-sided Fisher's exact test + Benjamini-Hochberg FDR (`scripts/run_jaspar_fdr_enrichment.py`), plus TF-MoDISco-style RC-aware seqlet clustering (`src/motifs/seqlet_clustering.py`).
- **Cross-Dataset & Experimental Validation:** Zero-shot evaluation on `Genomic_Benchmarks_human_enhancers_ensembl`, `Genomic_Benchmarks_human_nontata_promoters`, and wet-lab `HuggingFaceBio/malinois-mpra-regression` (`scripts/run_real_mpra_eval.py`).
- **Constrained NL-Guided Design (`src/design/nl_designer.py`):** Multi-objective parser (class, counter-target suppression, GC%, motifs) + calibrated 2-model ensemble oracle + dinucleotide JSD realism penalty + post-design IG verification.
