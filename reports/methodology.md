# ReguLens Methodology

## 1. Dataset & Leakage Prevention (`src/data/hf_stream.py`)
- **Source:** `InstaDeepAI/nucleotide_transformer_downstream_tasks_revised` (`Homo sapiens`, `GRCh38`), streaming only the `promoter_all` and `enhancers` parquet shards via Hugging Face Hub.
- **Length-Artifact Removal:** `enhancers` (400 bp) and `promoter_all` (300 bp) are center-cropped to a uniform **300 bp** window so sequence length cannot leak class identity.
- **Deduplication & Overlap Filtering:** Exact and reverse-complement duplicate sequences are removed; overlapping genomic intervals on the same chromosome are dropped before splitting.
- **Chromosome-Disjoint Splits:**
  - **Train:** `chr1`–`chr17`
  - **Validation:** `chr18`–`chr19` (model selection & temperature-scaling calibration)
  - **Test:** `chr20`, `chr21`, `chr22`, `chrX`, `chrY` (held-out evaluation)

## 2. Models (`src/models/`)
- **Classical Baseline:** L1-normalized canonical 5-mer frequencies (`512` features) + balanced Logistic Regression.
- **Model A (`scgram_cnn`):** Sequence-only adaptation of `scGRAM`'s 3-layer `ConvBlock` (`(320, 256, 128)`) + `FocalLoss`.
- **Model B (`lightweight_cnn`):** 15-bp motif-scanning stem (`96` channels) + 2 dilated depthwise-separable residual blocks + global avg/max pooling.
- **Model C (`hybrid_transformer`):** 2-layer CNN front-end + sinusoidal `PositionalEncoding` + `[CLS]` + 2-layer `TransformerEncoder`.

## 3. Explainable AI & Motif Analysis (`src/explainability/`, `src/motifs/`)
- Nucleotide-level attributions via **Integrated Gradients**, **Input x Gradient Saliency**, and **In-Silico Mutagenesis (ISM)**.
- Top non-overlapping high-attribution windows are extracted and matched (forward + reverse-complement Pearson correlation) against JASPAR CORE vertebrate PFMs.
- **Scientific Caveat:** High attribution and motif similarity are model-generated hypotheses, not proof of *in-vivo* regulatory function without experimental validation.
