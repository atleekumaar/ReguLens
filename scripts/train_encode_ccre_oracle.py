"""Train and evaluate ReguLens models on ENCODE GRCh38 cCREs (500 bp / 1 kb).

Downloads/streams ENCODE SCREEN GRCh38 cCREs BED (PLS, pELS, dELS, CTCF-only, DNase-H3K4me3),
extracts 500-bp or 1,000-bp windows from GRCh38 FASTA under strict chromosome-disjoint splits
(chr1-17 train, chr18-19 val, chr20/21/X/Y test), and benchmarks lightweight_cnn / hybrid_transformer.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.grch38_fasta import FastaSequenceExtractor, download_ucsc_hg38_fasta, expand_interval, is_valid_dna
from src.data.hf_stream import _drop_overlapping_intervals
from src.evaluation.metrics import compute_classification_metrics
from src.models.registry import build_sequence_model
from src.models.scgram_adapter import FocalLoss
from src.preprocessing.sequence import batch_one_hot_encode
from src.utils.device import load_config, resolve_device, set_seed

ENCODE_CCRE_URL = "https://downloads.wenglab.org/V3/GRCh38-cCREs.bed"
CCRE_CLASSES = ["PLS", "pELS", "dELS", "CTCF-only", "DNase-H3K4me3"]
CCRE_TO_ID = {name: i for i, name in enumerate(CCRE_CLASSES)}
VAL_CHROMS = {"chr18", "chr19"}
TEST_CHROMS = {"chr20", "chr21", "chrX", "chrY"}


def _assign_split(chrom: str) -> str:
    """Assign GRCh38 chromosome to train/val/test disjointly."""
    if chrom in VAL_CHROMS:
        return "val"
    if chrom in TEST_CHROMS:
        return "test"
    if chrom.startswith("chr") and chrom[3:].isdigit() and 1 <= int(chrom[3:]) <= 22:
        return "train"
    return "other"


def load_encode_ccre_splits(
    bed_path: Path,
    fasta_path: Path,
    seq_len: int = 500,
    max_per_class: int = 12000,
    seed: int = 42,
) -> Dict[str, Tuple[List[str], np.ndarray]]:
    """Parse ENCODE cCRE BED, extract seq_len windows from GRCh38 FASTA, and split by chromosome."""
    rng = np.random.default_rng(seed)
    by_class: Dict[str, List[dict]] = {c: [] for c in CCRE_CLASSES}

    opener = gzip.open if bed_path.suffix == ".gz" else open
    with opener(bed_path, "rt", encoding="utf-8") as f:
        for line in f:
            if not line or line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 6:
                continue
            chrom, start, end = parts[0], int(parts[1]), int(parts[2])
            raw_cls = parts[5].split(",")[0].strip()
            if raw_cls not in CCRE_TO_ID:
                continue
            c, ns, ne = expand_interval(chrom, start, end, seq_len)
            by_class[raw_cls].append({"chrom": c, "start": ns, "end": ne, "label": CCRE_TO_ID[raw_cls]})

    all_records: List[dict] = []
    for cls_name, recs in by_class.items():
        if len(recs) > max_per_class:
            idx = rng.choice(len(recs), size=max_per_class, replace=False)
            recs = [recs[i] for i in idx]
        all_records.extend(recs)

    kept, _ = _drop_overlapping_intervals(all_records)
    extractor = FastaSequenceExtractor(fasta_path)

    split_lists: Dict[str, Tuple[List[str], List[int]]] = {
        "train": ([], []),
        "val": ([], []),
        "test": ([], []),
    }
    for rec in kept:
        sp = _assign_split(rec["chrom"])
        if sp not in split_lists:
            continue
        seq = extractor.fetch(rec["chrom"], rec["start"], rec["end"])
        if not is_valid_dna(seq):
            continue
        assert seq is not None
        split_lists[sp][0].append(seq)
        split_lists[sp][1].append(rec["label"])

    return {k: (seqs, np.array(lbs, dtype=np.int64)) for k, (seqs, lbs) in split_lists.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/kaggle_gpu.yaml")
    ap.add_argument("--bed-path", default="data/raw/GRCh38-cCREs.bed")
    ap.add_argument("--fasta-path", default="")
    ap.add_argument("--download-ccre", action="store_true")
    ap.add_argument("--download-hg38", action="store_true")
    ap.add_argument("--seq-len", type=int, default=500)
    ap.add_argument("--max-per-class", type=int, default=12000)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--model", default="hybrid_transformer", choices=["lightweight_cnn", "hybrid_transformer", "scgram_cnn"])
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(args.seed)
    device = resolve_device(cfg)

    bed_path = Path(args.bed_path)
    if not bed_path.exists():
        if not args.download_ccre:
            raise FileNotFoundError(f"Missing ENCODE cCRE BED: {bed_path} (pass --download-ccre to fetch)")
        bed_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(ENCODE_CCRE_URL, bed_path)

    fasta_path = Path(args.fasta_path) if args.fasta_path else ROOT / "data" / "raw" / "hg38.fa"
    if not fasta_path.exists():
        if not args.download_hg38:
            raise FileNotFoundError(f"Missing GRCh38 FASTA: {fasta_path} (pass --download-hg38 to fetch)")
        fasta_path = download_ucsc_hg38_fasta(fasta_path.parent)

    splits = load_encode_ccre_splits(bed_path, fasta_path, seq_len=args.seq_len, max_per_class=args.max_per_class, seed=args.seed)
    s_tr, y_tr = splits["train"]
    s_va, y_va = splits["val"]
    s_te, y_te = splits["test"]
    print(f"[ENCODE cCREs {args.seq_len}bp] train={len(s_tr)} val={len(s_va)} test={len(s_te)}")

    X_tr = batch_one_hot_encode(s_tr, args.seq_len)
    X_va = batch_one_hot_encode(s_va, args.seq_len)
    X_te = batch_one_hot_encode(s_te, args.seq_len)

    tr_loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)), batch_size=128, shuffle=True)
    model = build_sequence_model(args.model, n_classes=len(CCRE_CLASSES), seq_length=args.seq_len).to(device)
    counts = np.bincount(y_tr, minlength=len(CCRE_CLASSES)).astype(np.float32)
    alpha = counts.sum() / (len(CCRE_CLASSES) * np.maximum(counts, 1.0))
    alpha = torch.tensor(alpha / alpha.sum() * len(CCRE_CLASSES), dtype=torch.float32, device=device)

    criterion = FocalLoss(alpha=alpha, gamma=2.0)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    best_f1, best_state = -1.0, None
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            va_p = torch.softmax(model(torch.from_numpy(X_va).to(device)), dim=1).cpu().numpy()
        va_m = compute_classification_metrics(y_va, va_p.argmax(1), va_p, CCRE_CLASSES)
        if va_m["macro_f1"] > best_f1:
            best_f1 = va_m["macro_f1"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        print(f"Epoch {ep:02d}/{args.epochs} | val_macro_f1={va_m['macro_f1']:.4f} | val_auroc={va_m['auroc_macro']:.4f}")

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    with torch.no_grad():
        te_p = torch.softmax(model(torch.from_numpy(X_te).to(device)), dim=1).cpu().numpy()
    te_m = compute_classification_metrics(y_te, te_p.argmax(1), te_p, CCRE_CLASSES)

    out = {
        "dataset": "ENCODE-GRCh38-cCREs-V3",
        "model": args.model,
        "seq_len": args.seq_len,
        "train_time_sec": round(time.time() - t0, 2),
        "n_train": len(s_tr),
        "n_val": len(s_va),
        "n_test": len(s_te),
        "test_metrics": te_m,
    }
    out_path = ROOT / "results" / "metrics" / f"encode_ccre_{args.model}_{args.seq_len}bp.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved ENCODE cCRE results to {out_path} | Test Macro-F1={te_m['macro_f1']:.4f} AUROC={te_m['auroc_macro']:.4f}")


if __name__ == "__main__":
    main()
