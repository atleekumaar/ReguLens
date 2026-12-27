"""GRCh38 FASTA window extraction for 500-bp and 1-kb context-length scaling."""

from __future__ import annotations

import gzip
import shutil
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.data.hf_stream import _drop_overlapping_intervals
from src.preprocessing.sequence import validate_dna_sequence

UCSC_HG38_FA_GZ = "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.fa.gz"


def is_valid_dna(seq: Optional[str], max_n_frac: float = 0.05) -> bool:
    """Return True if seq is valid ACGTN DNA within the N-fraction threshold."""
    if not seq:
        return False
    try:
        validate_dna_sequence(seq, max_n_frac=max_n_frac)
        return True
    except ValueError:
        return False


def expand_interval(chrom: str, start: int, end: int, target_len: int) -> Tuple[str, int, int]:
    """Expand or center-crop a genomic interval [start, end) around its midpoint."""
    if target_len <= 0:
        raise ValueError(f"target_len must be positive, got {target_len}")
    mid = (int(start) + int(end)) // 2
    new_start = mid - target_len // 2
    new_end = new_start + target_len
    if new_start < 0:
        new_start = 0
        new_end = target_len
    return chrom, new_start, new_end


def download_ucsc_hg38_fasta(dest_dir: Path, force: bool = False) -> Path:
    """Download and decompress UCSC hg38.fa.gz into dest_dir/hg38.fa."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    fa_path = dest_dir / "hg38.fa"
    if fa_path.exists() and not force:
        return fa_path

    gz_path = dest_dir / "hg38.fa.gz"
    if not gz_path.exists() or force:
        urllib.request.urlretrieve(UCSC_HG38_FA_GZ, gz_path)

    with gzip.open(gz_path, "rb") as f_in, open(fa_path, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)
    return fa_path


class FastaSequenceExtractor:
    """Extract uppercase GRCh38 DNA sequences from a local FASTA file via pyfaidx or pure-Python index."""

    def __init__(self, fasta_path: str | Path) -> None:
        self.fasta_path = Path(fasta_path)
        if not self.fasta_path.exists():
            raise FileNotFoundError(f"GRCh38 FASTA not found: {self.fasta_path}")
        try:
            import pyfaidx  # type: ignore

            self._fa = pyfaidx.Fasta(str(self.fasta_path), as_raw=True, sequence_always_upper=True)
        except ImportError as exc:
            raise ImportError(
                "pyfaidx is required for fast GRCh38 FASTA indexing. Install with `pip install pyfaidx`."
            ) from exc

    def fetch(self, chrom: str, start: int, end: int) -> Optional[str]:
        """Fetch [start, end) (0-based half-open) from FASTA, returning None if out of bounds."""
        if chrom not in self._fa:
            return None
        chrom_len = len(self._fa[chrom])
        if start < 0 or end > chrom_len:
            return None
        seq = str(self._fa[chrom][start:end]).upper()
        if len(seq) != (end - start):
            return None
        return seq


def extract_expanded_splits(
    processed_dir: Path,
    fasta_path: str | Path,
    target_len: int,
    max_n_frac: float = 0.05,
) -> Dict[str, Tuple[List[str], np.ndarray]]:
    """Expand train/val/test intervals from processed_dir to target_len using raw GRCh38 FASTA.

    Re-applies same-chromosome overlap filtering at target_len so expanded 500 bp / 1 kb
    windows remain strictly non-overlapping and chromosome-disjoint.
    """
    extractor = FastaSequenceExtractor(fasta_path)
    splits: Dict[str, Tuple[List[str], np.ndarray]] = {}

    for split_name in ("train", "val", "test"):
        npz_path = processed_dir / f"{split_name}.npz"
        if not npz_path.exists():
            raise FileNotFoundError(f"Missing processed split: {npz_path}")
        data = np.load(npz_path, allow_pickle=True)
        chroms = data["chroms"]
        starts = data["starts"]
        ends = data["ends"]
        labels = data["labels"].astype(np.int64)

        records: List[Dict[str, Any]] = []
        for ch, st, en, lb in zip(chroms, starts, ends, labels):
            c, ns, ne = expand_interval(str(ch), int(st), int(en), target_len)
            records.append({"chrom": c, "start": ns, "end": ne, "label": int(lb)})

        kept_records, _ = _drop_overlapping_intervals(records)
        seqs: List[str] = []
        kept_labels: List[int] = []
        for rec in kept_records:
            seq = extractor.fetch(rec["chrom"], rec["start"], rec["end"])
            if not is_valid_dna(seq, max_n_frac=max_n_frac):
                continue
            assert seq is not None
            seqs.append(seq)
            kept_labels.append(rec["label"])

        splits[split_name] = (seqs, np.array(kept_labels, dtype=np.int64))
    return splits
