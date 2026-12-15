"""DNA sequence validation, center-cropping, one-hot encoding, and k-mer features."""

from __future__ import annotations

import numpy as np

VALID_BASES = set("ACGTN")
_COMPLEMENT = str.maketrans("ACGTNacgtn", "TGCANtgcan")
_BASE_TO_IDX = {
    "A": 0,
    "C": 1,
    "G": 2,
    "T": 3,
    "a": 0,
    "c": 1,
    "g": 2,
    "t": 3,
}


def validate_dna_sequence(seq: str, min_len: int = 1, max_n_frac: float = 0.05) -> str:
    """Normalize and validate a DNA sequence string.

    Raises ValueError if invalid characters or excessive N bases are present.
    """
    cleaned = "".join(seq.split()).upper()
    if len(cleaned) < min_len:
        raise ValueError(f"Sequence length {len(cleaned)} is shorter than minimum {min_len}.")
    invalid = set(cleaned) - VALID_BASES
    if invalid:
        raise ValueError(f"Invalid nucleotide characters found: {sorted(invalid)}")
    n_frac = cleaned.count("N") / len(cleaned)
    if n_frac > max_n_frac:
        raise ValueError(f"Sequence N-fraction {n_frac:.3f} exceeds limit {max_n_frac:.3f}.")
    return cleaned


def reverse_complement(seq: str) -> str:
    """Return the reverse complement of a DNA sequence."""
    return seq.translate(_COMPLEMENT)[::-1]


def center_crop_or_pad(seq: str, target_len: int = 300) -> str:
    """Center-crop longer sequences or N-pad shorter sequences to target_len."""
    n = len(seq)
    if n == target_len:
        return seq
    if n > target_len:
        start = (n - target_len) // 2
        return seq[start : start + target_len]
    pad_left = (target_len - n) // 2
    pad_right = target_len - n - pad_left
    return ("N" * pad_left) + seq + ("N" * pad_right)


def one_hot_encode(seq: str, seq_length: int | None = None) -> np.ndarray:
    """Encode a DNA sequence into a (L, 4) float32 one-hot array (A, C, G, T).

    Ambiguous 'N' bases are encoded as [0.25, 0.25, 0.25, 0.25] or [0, 0, 0, 0];
    here we use [0, 0, 0, 0] to match scGRAM's encoding convention.
    """
    if seq_length is not None:
        seq = center_crop_or_pad(seq, seq_length)
    arr = np.zeros((len(seq), 4), dtype=np.float32)
    for i, ch in enumerate(seq):
        idx = _BASE_TO_IDX.get(ch)
        if idx is not None:
            arr[i, idx] = 1.0
    return arr


def batch_one_hot_encode(sequences: list[str], seq_length: int = 300) -> np.ndarray:
    """Encode a list of DNA strings into (N, seq_length, 4) float32."""
    out = np.zeros((len(sequences), seq_length, 4), dtype=np.float32)
    for row_i, seq in enumerate(sequences):
        cropped = center_crop_or_pad(seq, seq_length)
        for pos, ch in enumerate(cropped):
            idx = _BASE_TO_IDX.get(ch)
            if idx is not None:
                out[row_i, pos, idx] = 1.0
    return out


def compute_kmer_frequencies(
    sequences: list[str],
    k: int = 5,
    canonical: bool = True,
) -> np.ndarray:
    """Compute L1-normalized k-mer frequencies for a list of DNA sequences.

    When canonical=True, each k-mer and its reverse complement are collapsed
    into the lexicographically smaller k-mer (halving feature dimensionality
    and enforcing strand invariance).
    """
    bases = "ACGT"
    vocab: dict[str, int] = {}

    def _gen(prefix: str, depth: int) -> None:
        if depth == 0:
            key = min(prefix, reverse_complement(prefix)) if canonical else prefix
            if key not in vocab:
                vocab[key] = len(vocab)
            return
        for b in bases:
            _gen(prefix + b, depth - 1)

    _gen("", k)
    n_feats = len(vocab)
    mat = np.zeros((len(sequences), n_feats), dtype=np.float32)

    for i, seq in enumerate(sequences):
        s = seq.upper()
        total = 0
        for j in range(len(s) - k + 1):
            kmer = s[j : j + k]
            if "N" in kmer:
                continue
            key = min(kmer, reverse_complement(kmer)) if canonical else kmer
            idx = vocab.get(key)
            if idx is not None:
                mat[i, idx] += 1.0
                total += 1
        if total > 0:
            mat[i] /= float(total)
    return mat
