"""Full JASPAR 2024 CORE Vertebrates motif enrichment with Benjamini-Hochberg FDR."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.hf_stream import CLASS_NAMES, build_streaming_dataset
from src.explainability.attributions import integrated_gradients, nucleotide_importance_scores
from src.models.registry import build_sequence_model
from src.motifs.jaspar import (
    BUILTIN_JASPAR_CORE,
    extract_important_regions,
    load_meme_motifs,
    match_subsequence_to_jaspar,
)
from src.preprocessing.sequence import one_hot_encode
from src.utils.device import load_config, resolve_device, set_seed

JASPAR_2024_MEME_URL = (
    "https://jaspar.elixir.no/download/data/2024/CORE/"
    "JASPAR2024_CORE_vertebrates_non-redundant_pfms_meme.txt"
)


def benjamini_hochberg(p_values: List[float]) -> List[float]:
    """Compute Benjamini-Hochberg FDR q-values."""
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(p_values)
    q = np.zeros(m, dtype=np.float64)
    prev = 1.0
    for rank_rev in range(m - 1, -1, -1):
        idx = int(order[rank_rev])
        rank = rank_rev + 1
        val = min(prev, p_values[idx] * m / float(rank))
        q[idx] = val
        prev = val
    return [float(min(1.0, max(0.0, v))) for v in q]


def fetch_or_load_jaspar(cache_path: Path) -> Dict[str, dict]:
    """Download JASPAR 2024 CORE vertebrates .meme file if needed, else fallback."""
    if not cache_path.exists():
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            urllib.request.urlretrieve(JASPAR_2024_MEME_URL, cache_path)
        except Exception as err:
            print(f"Could not download JASPAR 2024 .meme ({err}); using built-in motifs.")
            return BUILTIN_JASPAR_CORE
    try:
        motifs = load_meme_motifs(cache_path)
        return motifs if motifs else BUILTIN_JASPAR_CORE
    except Exception:
        return BUILTIN_JASPAR_CORE


def compute_fisher_fdr(
    fg_counts: Counter,
    bg_counts: Counter,
    n_fg: int,
    n_bg: int,
) -> List[dict]:
    """Run one-sided Fisher's exact test + BH-FDR for motifs in fg vs bg."""
    all_motifs = sorted(set(fg_counts.keys()) | set(bg_counts.keys()))
    rows, pvals = [], []
    for m in all_motifs:
        a = int(fg_counts[m])
        b = max(0, n_fg - a)
        c = int(bg_counts[m])
        d = max(0, n_bg - c)
        odds, p = fisher_exact([[a, b], [c, d]], alternative="greater")
        rows.append(
            {
                "tf_name": m,
                "fg_hits": a,
                "bg_hits": c,
                "odds_ratio": round(float(odds), 4) if np.isfinite(odds) else 999.0,
                "p_value": float(p),
            }
        )
        pvals.append(float(p))

    qvals = benjamini_hochberg(pvals)
    for r, q in zip(rows, qvals):
        r["fdr_q"] = round(q, 6)
        r["p_value"] = round(r["p_value"], 6)
        r["significant_fdr_05"] = bool(q < 0.05)
    rows.sort(key=lambda r: (r["fdr_q"], -r["fg_hits"]))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/kaggle_gpu.yaml")
    ap.add_argument("--model", default="hybrid_transformer")
    ap.add_argument("--n-per-class", type=int, default=40)
    ap.add_argument("--ig-steps", type=int, default=20)
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg.get("seed", 42)))
    device = resolve_device(cfg)
    seq_len = int(cfg["data"]["seq_length"])

    processed_dir = Path(cfg["data"]["processed_dir"])
    if not (processed_dir / "test.npz").exists():
        build_streaming_dataset(cfg, force=False)
    test_npz = np.load(processed_dir / "test.npz", allow_pickle=True)
    seqs, labels = list(test_npz["sequences"]), test_npz["labels"]

    model = build_sequence_model(args.model, n_classes=len(CLASS_NAMES), seq_length=seq_len).to(device)
    ckpt_p = Path(cfg["training"]["checkpoint_dir"]) / args.model / "best.pt"
    if not ckpt_p.exists():
        alt_p = ROOT / "results" / "kaggle_run" / "ReguLens" / "results" / "checkpoints" / "kaggle_gpu" / args.model / "best.pt"
        ckpt_p = alt_p if alt_p.exists() else ckpt_p
    st = torch.load(ckpt_p, map_location=device, weights_only=True)
    model.load_state_dict(st["model_state_dict"])
    model.eval()

    motif_db = fetch_or_load_jaspar(ROOT / "data" / "jaspar2024_vertebrates.meme")
    print(f"Loaded {len(motif_db)} JASPAR motif PFMs.")

    counts = {c: Counter() for c in CLASS_NAMES}
    n_windows = {c: 0 for c in CLASS_NAMES}
    for cls_id, cls_name in enumerate(CLASS_NAMES):
        idxs = np.nonzero(labels == cls_id)[0][: args.n_per_class]
        for idx in idxs:
            seq = str(seqs[int(idx)])
            x = torch.from_numpy(one_hot_encode(seq, seq_len)).unsqueeze(0).to(device)
            ig = integrated_gradients(model, x, target_class=cls_id, steps=args.ig_steps)[0]
            pos_scores = nucleotide_importance_scores(ig)
            regions = extract_important_regions(seq, pos_scores, window=10, top_k=2)
            for reg in regions:
                top_m = match_subsequence_to_jaspar(reg["subsequence"], motif_db=motif_db, top_n=1)[0]
                counts[cls_name][top_m["tf_name"]] += 1
                n_windows[cls_name] += 1

    prom_enr = compute_fisher_fdr(counts["promoter"], counts["background"], n_windows["promoter"], n_windows["background"])
    enh_enr = compute_fisher_fdr(counts["enhancer"], counts["background"], n_windows["enhancer"], n_windows["background"])

    out = {
        "model": args.model,
        "n_jaspar_motifs": len(motif_db),
        "n_windows_per_class": n_windows,
        "promoter_vs_background_top15": prom_enr[:15],
        "enhancer_vs_background_top15": enh_enr[:15],
    }
    out_path = ROOT / "results" / "jaspar_fdr_enrichment.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved JASPAR FDR enrichment to {out_path}")


if __name__ == "__main__":
    main()
