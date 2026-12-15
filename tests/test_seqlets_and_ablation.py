"""Unit tests for TF-MoDISco-style seqlet clustering."""

from __future__ import annotations

import numpy as np

from src.motifs.seqlet_clustering import cluster_seqlets_to_pwms, extract_seqlets


def test_seqlet_extraction_and_clustering():
    seq = "A" * 20 + "TATATAAAGG" + "C" * 30
    ig = np.zeros((len(seq), 4), dtype=np.float32)
    ig[20:30, :] = 1.0
    seqlets = extract_seqlets(seq, ig, window=10, z_thresh=1.0, max_per_seq=2)
    assert len(seqlets) == 1
    assert seqlets[0]["subsequence"] == "TATATAAAGG"

    clusters = cluster_seqlets_to_pwms(seqlets * 3, sim_threshold=0.55, min_cluster_size=3)
    assert len(clusters) == 1
    assert len(clusters[0]["members"]) == 3
