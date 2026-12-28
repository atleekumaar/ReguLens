"""Phase 3 (NeurIPS/ICLR): Zero-shot external published oracle validation via Enformer.

Scores seed and designed sequences from generative_baselines_sequences.json using
pretrained EleutherAI/enformer-official-rough (human ENCODE DNase/H3K27ac/CAGE
tracks for HepG2 vs. K562) as a completely independent, non-circular evaluator.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.device import load_config, resolve_device

_ENFORMER_TARGETS_URL = "https://raw.githubusercontent.com/calico/basenji/master/manuscripts/cross2020/targets_human.txt"
_ENFORMER_SEQ_LEN = 196608
_BASE_TO_IDX = {"A": 0, "C": 1, "G": 2, "T": 3}


def _load_hepg2_k562_track_indices(cache_path: Path) -> Tuple[List[int], List[int]]:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if not cache_path.exists():
        urllib.request.urlretrieve(_ENFORMER_TARGETS_URL, cache_path)
    hepg2_idx, k562_idx = [], []
    with open(cache_path, "r", encoding="utf-8") as f:
        header = f.readline().strip().split("\t")
        desc_col = header.index("description") if "description" in header else -1
        for row_i, line in enumerate(f):
            parts = line.rstrip("\n").split("\t")
            desc = parts[desc_col] if desc_col >= 0 and desc_col < len(parts) else line
            low = desc.lower()
            if ("dnase" in low or "cage" in low or "h3k27ac" in low) and "hepg2" in low:
                hepg2_idx.append(row_i)
            elif ("dnase" in low or "cage" in low or "h3k27ac" in low) and "k562" in low:
                k562_idx.append(row_i)
    return hepg2_idx, k562_idx


def _encode_for_enformer(seq: str) -> torch.Tensor:
    """Center-embed short DNA sequence into 196,608-bp uniform-N (0.25) Enformer input."""
    x = np.full((_ENFORMER_SEQ_LEN, 4), 0.25, dtype=np.float32)
    start = (_ENFORMER_SEQ_LEN - len(seq)) // 2
    for i, ch in enumerate(seq.upper()):
        idx = _BASE_TO_IDX.get(ch)
        if idx is not None:
            x[start + i] = 0.0
            x[start + i, idx] = 1.0
    return torch.from_numpy(x).unsqueeze(0)


@torch.no_grad()
def _score_sequences_enformer(
    model: torch.nn.Module,
    seqs: List[str],
    hepg2_idx: List[int],
    k562_idx: List[int],
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    hepg2_scores, k562_scores = [], []
    for s in seqs:
        x = _encode_for_enformer(s).to(device)
        out = model(x)["human"]  # (1, 896, 5313)
        center = out[0, 446:450, :].mean(dim=0)  # center 4 bins (512 bp)
        hepg2_scores.append(float(center[hepg2_idx].mean().item()))
        k562_scores.append(float(center[k562_idx].mean().item()))
    return np.array(hepg2_scores, dtype=np.float64), np.array(k562_scores, dtype=np.float64)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/kaggle_gpu.yaml")
    ap.add_argument(
        "--sequences-json",
        default="results/metrics/generative_baselines_sequences.json",
    )
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = resolve_device(cfg)

    from enformer_pytorch import from_pretrained

    seq_path = ROOT / args.sequences_json
    with open(seq_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    seeds: List[str] = data["seeds"]
    methods: Dict[str, List[str]] = data["methods"]

    hepg2_idx, k562_idx = _load_hepg2_k562_track_indices(ROOT / "data" / "raw" / "enformer_targets_human.txt")
    print(f"Loaded Enformer human tracks | HepG2={len(hepg2_idx)}, K562={len(k562_idx)}")

    model = from_pretrained("EleutherAI/enformer-official-rough", use_tf_gamma=False).to(device)
    model.eval()

    seed_hepg2, seed_k562 = _score_sequences_enformer(model, seeds, hepg2_idx, k562_idx, device)

    results: Dict[str, Dict[str, float]] = {}
    for m_name, m_seqs in methods.items():
        h_scores, k_scores = _score_sequences_enformer(model, m_seqs, hepg2_idx, k562_idx, device)
        d_hepg2 = h_scores - seed_hepg2
        d_margin = (h_scores - k_scores) - (seed_hepg2 - seed_k562)
        results[m_name] = {
            "enformer_delta_hepg2": round(float(np.mean(d_hepg2)), 4),
            "enformer_delta_k562": round(float(np.mean(k_scores - seed_k562)), 4),
            "enformer_delta_specificity_margin": round(float(np.mean(d_margin)), 4),
            "enformer_mean_hepg2": round(float(np.mean(h_scores)), 4),
            "enformer_mean_k562": round(float(np.mean(k_scores)), 4),
        }

    out_path = ROOT / "results" / "metrics" / "external_enformer_eval.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "external_oracle": "EleutherAI/enformer-official-rough",
        "n_sequences": len(seeds),
        "n_hepg2_tracks": len(hepg2_idx),
        "n_k562_tracks": len(k562_idx),
        "methods": results,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
