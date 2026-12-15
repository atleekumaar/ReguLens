"""Streaming dataset builder from Hugging Face Hub with chromosome-disjoint splits."""

from __future__ import annotations

import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from datasets import load_dataset
from torch.utils.data import Dataset

from src.preprocessing.sequence import (
    center_crop_or_pad,
    one_hot_encode,
    reverse_complement,
    validate_dna_sequence,
)

CLASS_NAMES = ["background", "promoter", "enhancer"]
CLASS_TO_ID = {name: idx for idx, name in enumerate(CLASS_NAMES)}
_COORD_RE = re.compile(r"^(chr[0-9XYM]+):(\d+)-(\d+)")


def parse_genomic_coords(name: str, target_len: int = 300) -> Tuple[str, int, int]:
    """Parse chromosome and center-cropped [start, end) from NT `name` field."""
    m = _COORD_RE.match(name.strip())
    if not m:
        raise ValueError(f"Cannot parse genomic coordinates from name: {name!r}")
    chrom = m.group(1)
    start = int(m.group(2))
    end = int(m.group(3))
    span = end - start
    if span > target_len:
        offset = (span - target_len) // 2
        start = start + offset
        end = start + target_len
    return chrom, start, end


def _drop_overlapping_intervals(
    records: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], int]:
    """Remove any interval overlapping a previously retained interval on the same chrom."""
    by_chrom: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_chrom[rec["chrom"]].append(rec)

    kept: List[Dict[str, Any]] = []
    dropped = 0
    for chrom in sorted(by_chrom.keys()):
        chrom_recs = sorted(by_chrom[chrom], key=lambda r: (r["start"], r["end"]))
        last_end = -1
        for rec in chrom_recs:
            if rec["start"] < last_end:
                dropped += 1
                continue
            kept.append(rec)
            last_end = rec["end"]
    return kept, dropped


def _cap_per_class(
    records: List[Dict[str, Any]],
    max_per_class: int | None,
    seed: int,
) -> List[Dict[str, Any]]:
    """Deterministically subsample up to max_per_class records per class."""
    if max_per_class is None:
        return records
    rng = np.random.default_rng(seed)
    by_cls: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_cls[r["label"]].append(r)

    out: List[Dict[str, Any]] = []
    for cls_id in sorted(by_cls.keys()):
        cls_recs = by_cls[cls_id]
        if len(cls_recs) > max_per_class:
            idxs = rng.choice(len(cls_recs), size=max_per_class, replace=False)
            cls_recs = [cls_recs[int(i)] for i in sorted(idxs)]
        out.extend(cls_recs)
    return out


def _save_split_npz(path: Path, records: List[Dict[str, Any]]) -> None:
    seqs = np.array([r["sequence"] for r in records], dtype=object)
    labels = np.array([r["label"] for r in records], dtype=np.int64)
    chroms = np.array([r["chrom"] for r in records], dtype=object)
    starts = np.array([r["start"] for r in records], dtype=np.int64)
    ends = np.array([r["end"] for r in records], dtype=np.int64)
    np.savez_compressed(
        path,
        sequences=seqs,
        labels=labels,
        chroms=chroms,
        starts=starts,
        ends=ends,
    )


def build_streaming_dataset(cfg: Dict[str, Any], force: bool = False) -> Dict[str, Any]:
    """Stream promoter_all & enhancers from HF Hub and build leakage-free splits."""
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    data_cfg = cfg["data"]
    out_dir = Path(data_cfg["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    prov_path = out_dir / "provenance.json"

    if prov_path.exists() and not force:
        with open(prov_path, "r", encoding="utf-8") as f:
            return json.load(f)

    hf_dataset = data_cfg["hf_dataset"]
    target_tasks = set(data_cfg["tasks"])
    seq_len = int(data_cfg["seq_length"])
    val_chroms = set(data_cfg["val_chroms"])
    test_chroms = set(data_cfg["test_chroms"])
    seed = int(cfg.get("seed", 42))

    raw_records: List[Dict[str, Any]] = []
    stats = Counter()

    for hf_split in ("train", "test"):
        task_files = [f"{t}/{hf_split}.parquet" for t in sorted(target_tasks)]
        ds = load_dataset(
            hf_dataset,
            data_files={hf_split: task_files},
            split=hf_split,
            streaming=True,
        )
        for row in ds:
            task = row["task"]
            if task not in target_tasks:
                continue
            stats["streamed_rows"] += 1

            raw_label = int(row["label"])
            if raw_label == 0:
                cls_id = CLASS_TO_ID["background"]
            elif task == "promoter_all" and raw_label == 1:
                cls_id = CLASS_TO_ID["promoter"]
            elif task == "enhancers" and raw_label == 1:
                cls_id = CLASS_TO_ID["enhancer"]
            else:
                stats["skipped_other_label"] += 1
                continue

            try:
                seq_clean = validate_dna_sequence(row["sequence"], min_len=seq_len)
                seq_crop = center_crop_or_pad(seq_clean, target_len=seq_len)
                chrom, start, end = parse_genomic_coords(row["name"], target_len=seq_len)
            except ValueError:
                stats["skipped_invalid"] += 1
                continue

            raw_records.append(
                {
                    "sequence": seq_crop,
                    "label": cls_id,
                    "chrom": chrom,
                    "start": start,
                    "end": end,
                    "task": task,
                }
            )

    # Deduplicate by canonical sequence (exact + reverse complement).
    # Prioritize regulatory classes (1=promoter, 2=enhancer) over background (0),
    # and drop any sequence that appears with conflicting regulatory labels.
    seen: Dict[str, Dict[str, Any]] = {}
    conflicting_seqs: set[str] = set()
    for rec in raw_records:
        s = rec["sequence"]
        canon = min(s, reverse_complement(s))
        if canon in conflicting_seqs:
            stats["dropped_conflict"] += 1
            continue
        if canon not in seen:
            seen[canon] = rec
        else:
            prev = seen[canon]
            if prev["label"] == rec["label"]:
                stats["dropped_duplicate"] += 1
            elif prev["label"] == 0 and rec["label"] in (1, 2):
                seen[canon] = rec
                stats["dropped_duplicate"] += 1
            elif rec["label"] == 0 and prev["label"] in (1, 2):
                stats["dropped_duplicate"] += 1
            else:
                # Promoter vs Enhancer exact sequence collision -> exclude
                conflicting_seqs.add(canon)
                del seen[canon]
                stats["dropped_conflict"] += 2

    deduped = list(seen.values())
    non_overlapping, overlap_dropped = _drop_overlapping_intervals(deduped)
    stats["dropped_overlap"] = overlap_dropped

    splits: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for rec in non_overlapping:
        c = rec["chrom"]
        if c in test_chroms:
            splits["test"].append(rec)
        elif c in val_chroms:
            splits["val"].append(rec)
        else:
            splits["train"].append(rec)

    splits["train"] = _cap_per_class(
        splits["train"], data_cfg.get("max_samples_per_class_train"), seed=seed
    )
    splits["val"] = _cap_per_class(
        splits["val"], data_cfg.get("max_samples_per_class_val"), seed=seed + 1
    )
    splits["test"] = _cap_per_class(
        splits["test"], data_cfg.get("max_samples_per_class_test"), seed=seed + 2
    )

    split_summary = {}
    for split_name, recs in splits.items():
        _save_split_npz(out_dir / f"{split_name}.npz", recs)
        cls_counts = Counter(CLASS_NAMES[r["label"]] for r in recs)
        chroms = sorted({r["chrom"] for r in recs})
        split_summary[split_name] = {
            "n_samples": len(recs),
            "class_counts": dict(cls_counts),
            "chromosomes": chroms,
        }

    provenance = {
        "hf_dataset": hf_dataset,
        "tasks": sorted(target_tasks),
        "organism": "Homo sapiens",
        "genome_assembly": "GRCh38",
        "seq_length": seq_len,
        "class_names": CLASS_NAMES,
        "filtering_stats": dict(stats),
        "splits": split_summary,
    }
    with open(prov_path, "w", encoding="utf-8") as f:
        json.dump(provenance, f, indent=2)
    return provenance


class SequenceDataset(Dataset):
    """PyTorch Dataset backed by processed .npz splits with optional RC augmentation."""

    def __init__(self, npz_path: str | Path, seq_length: int = 300, augment_rc: bool = False):
        data = np.load(npz_path, allow_pickle=True)
        self.sequences = list(data["sequences"])
        self.labels = torch.from_numpy(data["labels"].astype(np.int64))
        self.seq_length = int(seq_length)
        self.augment_rc = bool(augment_rc)

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int):
        seq = str(self.sequences[idx])
        if self.augment_rc and np.random.random() < 0.5:
            seq = reverse_complement(seq)
        x = torch.from_numpy(one_hot_encode(seq, self.seq_length))  # (L, 4)
        y = self.labels[idx]
        return x, y
