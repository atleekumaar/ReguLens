"""Tests for Phase 1 context-length scaling (GRCh38 FASTA expansion & ENCODE cCREs)."""

from __future__ import annotations

import numpy as np
import pytest

from src.data.grch38_fasta import expand_interval, extract_expanded_splits


def test_expand_interval_centered_and_clamped():
    c, s, e = expand_interval("chr1", 1000, 1300, 500)
    assert (c, s, e) == ("chr1", 900, 1400)
    assert e - s == 500

    c2, s2, e2 = expand_interval("chr1", 10, 110, 1000)
    assert (c2, s2, e2) == ("chr1", 0, 1000)


def test_extract_expanded_splits_from_synthetic_fasta(tmp_path):
    pytest.importorskip("pyfaidx")

    # Build a synthetic 3000-bp chr1 and chr20 FASTA
    fa_path = tmp_path / "hg38.fa"
    seq_chr1 = ("ACGT" * 750)[:3000]
    seq_chr20 = ("TGCA" * 750)[:3000]
    fa_path.write_text(f">chr1\n{seq_chr1}\n>chr20\n{seq_chr20}\n", encoding="utf-8")

    proc_dir = tmp_path / "processed"
    proc_dir.mkdir()
    # Two intervals on chr1 that are non-overlapping at 300 bp (400..700, 800..1100),
    # but WILL overlap when expanded to 1000 bp -> second should be dropped!
    np.savez(
        proc_dir / "train.npz",
        chroms=np.array(["chr1", "chr1"]),
        starts=np.array([400, 800]),
        ends=np.array([700, 1100]),
        labels=np.array([1, 2]),
    )
    np.savez(
        proc_dir / "val.npz",
        chroms=np.array(["chr20"]),
        starts=np.array([1000]),
        ends=np.array([1300]),
        labels=np.array([0]),
    )
    np.savez(
        proc_dir / "test.npz",
        chroms=np.array(["chr20"]),
        starts=np.array([1200]),
        ends=np.array([1500]),
        labels=np.array([1]),
    )

    splits_500 = extract_expanded_splits(proc_dir, fa_path, target_len=500)
    assert len(splits_500["train"][0]) == 1  # 500bp around 550 -> 300..800, around 950 -> 700..1200 (overlaps 800)
    assert len(splits_500["train"][0][0]) == 500
    assert len(splits_500["test"][0][0]) == 500

    splits_1000 = extract_expanded_splits(proc_dir, fa_path, target_len=1000)
    assert len(splits_1000["train"][0]) == 1
    assert len(splits_1000["train"][0][0]) == 1000
