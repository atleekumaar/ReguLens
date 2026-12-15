"""Unit tests for Phase 2 preprocessing, splits, device policy, and scGRAM adapter."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.data.hf_stream import _drop_overlapping_intervals, parse_genomic_coords
from src.models.scgram_adapter import SequenceOnlyScGRAMCNN
from src.preprocessing.sequence import (
    center_crop_or_pad,
    compute_kmer_frequencies,
    one_hot_encode,
    reverse_complement,
    validate_dna_sequence,
)
from src.utils.device import resolve_device


def test_validate_dna_sequence():
    assert validate_dna_sequence(" " + "acgt" * 5 + "N ") == "ACGT" * 5 + "N"
    with pytest.raises(ValueError):
        validate_dna_sequence("ACGTX")
    with pytest.raises(ValueError):
        validate_dna_sequence("ANNNNNNNNN", max_n_frac=0.05)


def test_center_crop_and_one_hot():
    seq = "A" * 50 + "C" * 300 + "G" * 50
    cropped = center_crop_or_pad(seq, target_len=300)
    assert len(cropped) == 300
    assert cropped == "C" * 300
    arr = one_hot_encode("ACGTN")
    assert arr.shape == (5, 4)
    assert np.allclose(arr[0], [1, 0, 0, 0])
    assert np.allclose(arr[4], [0, 0, 0, 0])


def test_canonical_kmer_rc_invariance():
    seq = "ACGTACGTACGT"
    rc = reverse_complement(seq)
    f1 = compute_kmer_frequencies([seq], k=4, canonical=True)
    f2 = compute_kmer_frequencies([rc], k=4, canonical=True)
    assert np.allclose(f1, f2)
    assert np.isclose(f1.sum(), 1.0)


def test_parse_coords_and_overlap_removal():
    chrom, s, e = parse_genomic_coords("chr21:1000-1400|1", target_len=300)
    assert (chrom, s, e) == ("chr21", 1050, 1350)

    recs = [
        {"chrom": "chr1", "start": 100, "end": 400},
        {"chrom": "chr1", "start": 250, "end": 550},  # overlaps first
        {"chrom": "chr1", "start": 400, "end": 700},  # adjacent, non-overlapping
    ]
    kept, dropped = _drop_overlapping_intervals(recs)
    assert len(kept) == 2
    assert dropped == 1


def test_strict_local_cpu_policy():
    dev = resolve_device({"environment": "local", "device": "cpu", "allow_cuda": False})
    assert dev == torch.device("cpu")
    with pytest.raises(RuntimeError):
        resolve_device({"environment": "local", "device": "cuda", "allow_cuda": True})


def test_scgram_cnn_forward_cpu():
    model = SequenceOnlyScGRAMCNN(n_classes=3, seq_length=300)
    x = torch.zeros((4, 300, 4), dtype=torch.float32)
    logits = model(x)
    assert logits.shape == (4, 3)
