"""High-attribution motif extraction and JASPAR-style PFM comparison.

Scientific note:
  High attribution + motif similarity is a *model-generated hypothesis*, NOT
  proof of in-vivo transcription factor binding or regulatory causality.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from src.preprocessing.sequence import one_hot_encode

# Canonical vertebrate TF binding PFMs (A, C, G, T) for offline reference matching
# when a full JASPAR .meme file is not supplied.
BUILTIN_JASPAR_CORE: Dict[str, Dict[str, Any]] = {
    "MA0108.2_TBP_TATA": {
        "tf": "TBP (TATA-box)",
        "pfm": np.array([
            [0.05, 0.05, 0.05, 0.85],  # T
            [0.85, 0.05, 0.05, 0.05],  # A
            [0.05, 0.05, 0.05, 0.85],  # T
            [0.85, 0.05, 0.05, 0.05],  # A
            [0.50, 0.05, 0.05, 0.40],  # A/T
            [0.85, 0.05, 0.05, 0.05],  # A
            [0.50, 0.05, 0.05, 0.40],  # A/T
            [0.20, 0.15, 0.45, 0.20],  # G
        ], dtype=np.float32),
    },
    "MA0079.5_SP1": {
        "tf": "SP1 (GC-box)",
        "pfm": np.array([
            [0.05, 0.05, 0.85, 0.05],  # G
            [0.05, 0.05, 0.85, 0.05],  # G
            [0.05, 0.05, 0.85, 0.05],  # G
            [0.05, 0.85, 0.05, 0.05],  # C
            [0.05, 0.05, 0.85, 0.05],  # G
            [0.05, 0.05, 0.85, 0.05],  # G
            [0.05, 0.05, 0.85, 0.05],  # G
            [0.05, 0.85, 0.05, 0.05],  # C
        ], dtype=np.float32),
    },
    "MA0095.3_YY1": {
        "tf": "YY1",
        "pfm": np.array([
            [0.10, 0.70, 0.10, 0.10],  # C
            [0.10, 0.70, 0.10, 0.10],  # C
            [0.85, 0.05, 0.05, 0.05],  # A
            [0.05, 0.05, 0.05, 0.85],  # T
            [0.05, 0.05, 0.05, 0.85],  # T
            [0.05, 0.05, 0.85, 0.05],  # G
            [0.05, 0.05, 0.05, 0.85],  # T
            [0.10, 0.60, 0.10, 0.20],  # C
        ], dtype=np.float32),
    },
    "MA0139.1_CTCF": {
        "tf": "CTCF",
        "pfm": np.array([
            [0.05, 0.80, 0.10, 0.05],  # C
            [0.05, 0.80, 0.10, 0.05],  # C
            [0.80, 0.05, 0.10, 0.05],  # A
            [0.05, 0.80, 0.10, 0.05],  # C
            [0.05, 0.10, 0.80, 0.05],  # G
            [0.05, 0.05, 0.85, 0.05],  # G
            [0.05, 0.10, 0.10, 0.75],  # T
            [0.05, 0.10, 0.80, 0.05],  # G
            [0.05, 0.80, 0.10, 0.05],  # C
            [0.05, 0.05, 0.85, 0.05],  # G
        ], dtype=np.float32),
    },
    "MA0099.3_AP1": {
        "tf": "AP-1 (FOS::JUN)",
        "pfm": np.array([
            [0.05, 0.05, 0.05, 0.85],  # T
            [0.05, 0.05, 0.85, 0.05],  # G
            [0.85, 0.05, 0.05, 0.05],  # A
            [0.10, 0.40, 0.40, 0.10],  # C/G
            [0.05, 0.05, 0.05, 0.85],  # T
            [0.05, 0.85, 0.05, 0.05],  # C
            [0.85, 0.05, 0.05, 0.05],  # A
        ], dtype=np.float32),
    },
    "MA0098.3_ETS1": {
        "tf": "ETS1",
        "pfm": np.array([
            [0.10, 0.70, 0.10, 0.10],  # C
            [0.05, 0.85, 0.05, 0.05],  # C
            [0.05, 0.05, 0.85, 0.05],  # G
            [0.05, 0.05, 0.85, 0.05],  # G
            [0.85, 0.05, 0.05, 0.05],  # A
            [0.80, 0.05, 0.05, 0.10],  # A
            [0.10, 0.10, 0.10, 0.70],  # T
        ], dtype=np.float32),
    },
    "MA0506.2_NRF1": {
        "tf": "NRF1",
        "pfm": np.array([
            [0.05, 0.80, 0.10, 0.05],  # C
            [0.05, 0.05, 0.85, 0.05],  # G
            [0.05, 0.80, 0.10, 0.05],  # C
            [0.80, 0.05, 0.10, 0.05],  # A
            [0.05, 0.05, 0.05, 0.85],  # T
            [0.05, 0.80, 0.10, 0.05],  # C
            [0.05, 0.05, 0.85, 0.05],  # G
            [0.05, 0.80, 0.10, 0.05],  # C
        ], dtype=np.float32),
    },
    "MA0114.4_HNF4A": {
        "tf": "HNF4A (Hepatocyte / HepG2)",
        "pfm": np.array([
            [0.80, 0.05, 0.10, 0.05],  # A
            [0.05, 0.05, 0.85, 0.05],  # G
            [0.05, 0.05, 0.85, 0.05],  # G
            [0.05, 0.05, 0.05, 0.85],  # T
            [0.05, 0.80, 0.10, 0.05],  # C
            [0.85, 0.05, 0.05, 0.05],  # A
            [0.85, 0.05, 0.05, 0.05],  # A
            [0.05, 0.05, 0.85, 0.05],  # G
            [0.05, 0.05, 0.05, 0.85],  # T
            [0.05, 0.80, 0.10, 0.05],  # C
            [0.85, 0.05, 0.05, 0.05],  # A
        ], dtype=np.float32),
    },
    "MA0148.4_FOXA1": {
        "tf": "FOXA1 (Pioneer / HepG2)",
        "pfm": np.array([
            [0.05, 0.05, 0.05, 0.85],  # T
            [0.85, 0.05, 0.05, 0.05],  # A
            [0.80, 0.05, 0.10, 0.05],  # A
            [0.80, 0.05, 0.10, 0.05],  # A
            [0.05, 0.05, 0.85, 0.05],  # G
            [0.05, 0.05, 0.05, 0.85],  # T
            [0.85, 0.05, 0.05, 0.05],  # A
            [0.85, 0.05, 0.05, 0.05],  # A
            [0.85, 0.05, 0.05, 0.05],  # A
            [0.05, 0.80, 0.10, 0.05],  # C
        ], dtype=np.float32),
    },
    "MA0035.4_GATA1": {
        "tf": "GATA1 (Erythroid / K562)",
        "pfm": np.array([
            [0.05, 0.80, 0.10, 0.05],  # C
            [0.05, 0.05, 0.05, 0.85],  # T
            [0.05, 0.05, 0.05, 0.85],  # T
            [0.85, 0.05, 0.05, 0.05],  # A
            [0.05, 0.05, 0.05, 0.85],  # T
            [0.05, 0.85, 0.05, 0.05],  # C
            [0.05, 0.05, 0.05, 0.85],  # T
            [0.05, 0.05, 0.05, 0.85],  # T
            [0.05, 0.80, 0.10, 0.05],  # C
        ], dtype=np.float32),
    },
    "MA0138.2_REST": {
        "tf": "REST (Neuronal Repressor / SK-N-SH)",
        "pfm": np.array([
            [0.05, 0.05, 0.05, 0.85],  # T
            [0.05, 0.85, 0.05, 0.05],  # C
            [0.85, 0.05, 0.05, 0.05],  # A
            [0.05, 0.05, 0.85, 0.05],  # G
            [0.05, 0.85, 0.05, 0.05],  # C
            [0.85, 0.05, 0.05, 0.05],  # A
            [0.05, 0.85, 0.05, 0.05],  # C
            [0.05, 0.85, 0.05, 0.05],  # C
            [0.05, 0.05, 0.85, 0.05],  # G
            [0.05, 0.05, 0.05, 0.85],  # T
        ], dtype=np.float32),
    },
}


def load_meme_motifs(meme_path: str | Path) -> Dict[str, Dict[str, Any]]:
    """Parse a MEME-format motif file (e.g., JASPAR CORE .meme) into PFMs."""
    motifs: Dict[str, Dict[str, Any]] = {}
    curr_id = None
    curr_tf = None
    rows: List[List[float]] = []
    reading_matrix = False

    with open(meme_path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if line.startswith("MOTIF "):
                if curr_id and rows:
                    motifs[curr_id] = {"tf": curr_tf or curr_id, "pfm": np.array(rows, dtype=np.float32)}
                parts = line.split()
                curr_id = parts[1]
                curr_tf = parts[2] if len(parts) > 2 else curr_id
                rows = []
                reading_matrix = False
            elif line.startswith("letter-probability matrix"):
                reading_matrix = True
            elif reading_matrix:
                if not line or line.startswith("URL") or line.startswith("MOTIF"):
                    reading_matrix = False
                else:
                    vals = [float(x) for x in line.split()[:4]]
                    if len(vals) == 4:
                        rows.append(vals)
    if curr_id and rows:
        motifs[curr_id] = {"tf": curr_tf or curr_id, "pfm": np.array(rows, dtype=np.float32)}
    return motifs


def extract_important_regions(
    sequence: str,
    pos_scores: np.ndarray,
    window: int = 10,
    top_k: int = 3,
    min_gap: int = 10,
) -> List[Dict[str, Any]]:
    """Extract top-k non-overlapping high-attribution sequence windows."""
    L = len(sequence)
    if L < window:
        window = L
    abs_scores = np.abs(pos_scores[:L])
    # Sliding window sum
    cumsum = np.concatenate([[0.0], np.cumsum(abs_scores)])
    win_scores = cumsum[window:] - cumsum[:-window]

    order = np.argsort(-win_scores)
    selected: List[Dict[str, Any]] = []
    for idx in order:
        start = int(idx)
        end = start + window
        if any(abs(start - r["start"]) < min_gap for r in selected):
            continue
        selected.append(
            {
                "start": start,
                "end": end,
                "subsequence": sequence[start:end],
                "score": float(win_scores[start]),
                "mean_signed_attr": float(pos_scores[start:end].mean()),
            }
        )
        if len(selected) >= top_k:
            break
    return selected


def _reverse_complement_pfm(pfm: np.ndarray) -> np.ndarray:
    """Reverse complement a (W, 4) PFM ordered (A, C, G, T) -> (T, G, C, A) reversed."""
    return pfm[::-1, ::-1].copy()


def _best_pfm_correlation(query_mat: np.ndarray, target_pfm: np.ndarray) -> Tuple[float, str]:
    """Compute max sliding Pearson correlation between query (Lq, 4) and target (Lt, 4) + RC."""
    best_corr = -1.0
    best_strand = "+"
    for strand, mat in (("+", target_pfm), ("-", _reverse_complement_pfm(target_pfm))):
        lq, lt = query_mat.shape[0], mat.shape[0]
        w = min(lq, lt)
        if w < 4:
            continue
        # Slide shorter over longer
        if lq >= lt:
            for off in range(lq - lt + 1):
                a = query_mat[off : off + lt].ravel()
                b = mat.ravel()
                corr = _pearson(a, b)
                if corr > best_corr:
                    best_corr, best_strand = corr, strand
        else:
            for off in range(lt - lq + 1):
                a = query_mat.ravel()
                b = mat[off : off + lq].ravel()
                corr = _pearson(a, b)
                if corr > best_corr:
                    best_corr, best_strand = corr, strand
    return float(best_corr), best_strand


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a0 = a - a.mean()
    b0 = b - b.mean()
    denom = float(np.linalg.norm(a0) * np.linalg.norm(b0))
    if denom < 1e-8:
        return 0.0
    return float(np.dot(a0, b0) / denom)


def match_subsequence_to_jaspar(
    subsequence: str,
    motif_db: Dict[str, Dict[str, Any]] | None = None,
    top_n: int = 3,
) -> List[Dict[str, Any]]:
    """Match an extracted high-attribution subsequence against JASPAR PFMs."""
    db = motif_db if motif_db is not None else BUILTIN_JASPAR_CORE
    q_mat = one_hot_encode(subsequence)
    matches = []
    for motif_id, entry in db.items():
        corr, strand = _best_pfm_correlation(q_mat, entry["pfm"])
        matches.append(
            {
                "motif_id": motif_id,
                "tf_name": entry["tf"],
                "pearson_r": round(corr, 4),
                "strand": strand,
                "evidence_status": "Model-attributed motif match (hypothesis; requires experimental validation)",
            }
        )
    matches.sort(key=lambda m: -m["pearson_r"])
    return matches[:top_n]


_CACHED_FULL_MOTIF_DB: Dict[str, Dict[str, Any]] | None = None


def get_motif_library() -> Dict[str, Dict[str, Any]]:
    """Return merged motif library (BUILTIN_JASPAR_CORE + 879 JASPAR 2024 vertebrates)."""
    global _CACHED_FULL_MOTIF_DB
    if _CACHED_FULL_MOTIF_DB is not None:
        return _CACHED_FULL_MOTIF_DB

    merged: Dict[str, Dict[str, Any]] = dict(BUILTIN_JASPAR_CORE)
    meme_path = Path(__file__).resolve().parents[2] / "data" / "motifs" / "jaspar2024_vertebrates.meme"
    if meme_path.exists():
        loaded = load_meme_motifs(meme_path)
        merged.update(loaded)
    _CACHED_FULL_MOTIF_DB = merged
    return _CACHED_FULL_MOTIF_DB


def resolve_motif_name(query: str, motif_db: Dict[str, Dict[str, Any]] | None = None) -> str | None:
    """Resolve a TF name or JASPAR ID (e.g. 'CEBPA', 'STAT3', 'MA0114.4') to a key in motif_db."""
    db = motif_db if motif_db is not None else get_motif_library()
    q = query.strip()
    if q in db:
        return q
    q_low = q.lower()
    # Exact TF name or prefix match (e.g. 'CEBPA' matches 'CEBPA' or 'CEBPA (..)')
    for k, entry in db.items():
        tf_low = str(entry["tf"]).lower()
        if tf_low == q_low or tf_low.split()[0] == q_low:
            return k
    # Substring match (e.g. 'hnf4a' in 'HNF4A')
    for k, entry in db.items():
        tf_low = str(entry["tf"]).lower()
        if q_low in tf_low or q_low in k.lower():
            return k
    return None
