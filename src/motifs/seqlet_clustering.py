"""TF-MoDISco-style attribution seqlet extraction, RC-aware clustering, and PWM discovery."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

from src.motifs.jaspar import _best_pfm_correlation, _reverse_complement_pfm
from src.preprocessing.sequence import one_hot_encode


def extract_seqlets(
    sequence: str,
    ig_matrix: np.ndarray,
    window: int = 10,
    z_thresh: float = 1.5,
    max_per_seq: int = 3,
) -> List[Dict[str, Any]]:
    """Extract high-attribution seqlets where sliding |IG| exceeds mean + z_thresh * std."""
    L = len(sequence)
    if L < window:
        return []
    pos_abs = np.abs(ig_matrix[:L]).sum(axis=-1)
    cumsum = np.concatenate([[0.0], np.cumsum(pos_abs)])
    win_scores = cumsum[window:] - cumsum[:-window]

    mu = float(win_scores.mean())
    sd = float(win_scores.std()) + 1e-8
    thresh = mu + z_thresh * sd

    order = np.argsort(-win_scores)
    selected: List[Dict[str, Any]] = []
    for idx in order:
        start = int(idx)
        if float(win_scores[start]) < thresh:
            break
        if any(abs(start - r["start"]) < window for r in selected):
            continue
        sub = sequence[start : start + window]
        # Attribution-weighted one-hot matrix (non-negative)
        oh = one_hot_encode(sub)
        w = np.maximum(ig_matrix[start : start + window].sum(axis=-1, keepdims=True), 0.0)
        selected.append(
            {
                "start": start,
                "end": start + window,
                "subsequence": sub,
                "score": float(win_scores[start]),
                "onehot": oh,
                "cwm": oh * (w + 1e-4),
            }
        )
        if len(selected) >= max_per_seq:
            break
    return selected


def cluster_seqlets_to_pwms(
    seqlets: List[Dict[str, Any]],
    sim_threshold: float = 0.55,
    min_cluster_size: int = 3,
) -> List[Dict[str, Any]]:
    """Greedy RC-aware seqlet clustering into consolidated de novo PWMs."""
    if not seqlets:
        return []

    clusters: List[Dict[str, Any]] = []
    for sq in seqlets:
        q = sq["onehot"]
        best_cid = None
        best_r = -1.0
        best_strand = "+"
        for cid, cl in enumerate(clusters):
            r, strand = _best_pfm_correlation(q, cl["pwm"])
            if r > best_r:
                best_r = r
                best_cid = cid
                best_strand = strand

        if best_cid is not None and best_r >= sim_threshold:
            cl = clusters[best_cid]
            aligned = q if best_strand == "+" else _reverse_complement_pfm(q)
            cl["members"].append(sq["subsequence"])
            cl["sum_oh"] += aligned
            cl["pwm"] = cl["sum_oh"] / float(len(cl["members"]))
        else:
            clusters.append(
                {
                    "members": [sq["subsequence"]],
                    "sum_oh": q.copy(),
                    "pwm": q.copy(),
                }
            )

    consolidated = [c for c in clusters if len(c["members"]) >= min_cluster_size]
    consolidated.sort(key=lambda c: -len(c["members"]))
    return consolidated


def match_pwm_to_jaspar(
    pwm: np.ndarray,
    motif_db: Dict[str, Dict[str, Any]],
    top_n: int = 2,
) -> List[Dict[str, Any]]:
    """Match a discovered de novo PWM against JASPAR PFMs."""
    matches = []
    for motif_id, entry in motif_db.items():
        r, strand = _best_pfm_correlation(pwm, entry["pfm"])
        matches.append(
            {
                "motif_id": motif_id,
                "tf_name": entry["tf"],
                "pearson_r": round(float(r), 4),
                "strand": strand,
            }
        )
    matches.sort(key=lambda m: -m["pearson_r"])
    return matches[:top_n]
