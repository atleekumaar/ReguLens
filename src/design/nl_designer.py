"""Natural-language-guided regulatory DNA sequence design with multi-objective
specificity, GC-content constraints, ensemble oracle support, and post-design
Integrated Gradients verification.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from src.data.hf_stream import CLASS_NAMES, CLASS_TO_ID
from src.explainability.attributions import (
    integrated_gradients,
    nucleotide_importance_scores,
)
from src.motifs.jaspar import BUILTIN_JASPAR_CORE
from src.preprocessing.sequence import (
    center_crop_or_pad,
    one_hot_encode,
    validate_dna_sequence,
)

_BASES = "ACGT"

_MOTIF_ALIASES = {
    "tata": "MA0108.2_TBP_TATA",
    "tbp": "MA0108.2_TBP_TATA",
    "sp1": "MA0079.5_SP1",
    "gc-box": "MA0079.5_SP1",
    "yy1": "MA0095.3_YY1",
    "ctcf": "MA0139.1_CTCF",
    "ap-1": "MA0099.3_AP1",
    "ap1": "MA0099.3_AP1",
    "ets1": "MA0098.3_ETS1",
    "ets": "MA0098.3_ETS1",
    "nrf1": "MA0506.2_NRF1",
}


def compute_gc_fraction(seq: str) -> float:
    """Return fraction of G/C bases in a DNA sequence."""
    s = seq.upper()
    valid = [b for b in s if b in _BASES]
    if not valid:
        return 0.0
    return sum(1 for b in valid if b in ("G", "C")) / float(len(valid))


def dinucleotide_frequencies(seq: str) -> np.ndarray:
    """Compute smoothed 16-dim dinucleotide probability vector."""
    s = seq.upper()
    counts = np.full(16, 1e-3, dtype=np.float64)
    idx_map = {a + b: i * 4 + j for i, a in enumerate(_BASES) for j, b in enumerate(_BASES)}
    for k in range(len(s) - 1):
        di = s[k : k + 2]
        if di in idx_map:
            counts[idx_map[di]] += 1.0
    return counts / counts.sum()


def dinucleotide_jsd(seq_a: str, seq_b: str) -> float:
    """Compute Jensen-Shannon divergence (base 2) between dinucleotide distributions."""
    p = dinucleotide_frequencies(seq_a)
    q = dinucleotide_frequencies(seq_b)
    m = 0.5 * (p + q)
    kl_pm = np.sum(p * np.log2(p / m))
    kl_qm = np.sum(q * np.log2(q / m))
    return float(0.5 * (kl_pm + kl_qm))


def parse_nl_design_prompt(prompt: str) -> Dict[str, Any]:
    """Parse target class, counter-target suppression, GC target, and motifs."""
    lower = prompt.lower()

    target_class = "enhancer"
    if re.search(r"\bpromoter\b", lower) and not re.search(r"(?:without|avoid|no|suppress)\s+promoter", lower):
        target_class = "promoter"
    elif re.search(r"\bbackground\b|\bnon-regulatory\b", lower):
        target_class = "background"
    elif re.search(r"\benhancer\b", lower):
        target_class = "enhancer"

    # Optional counter-target class to suppress (for specificity)
    suppress_class: str | None = None
    for cls in CLASS_NAMES:
        if cls == target_class:
            continue
        if re.search(rf"(?:without|avoid|no|suppress|low)\s+{cls}", lower):
            suppress_class = cls
            break

    # Optional GC-content target
    target_gc: float | None = None
    gc_match = re.search(r"(\d{2})\s*%\s*gc|gc\s*(?:around|near|of|~)?\s*(\d{2})\s*%", lower)
    if gc_match:
        pct = int(gc_match.group(1) or gc_match.group(2))
        target_gc = min(0.85, max(0.15, pct / 100.0))
    elif "gc-rich" in lower or "high gc" in lower:
        target_gc = 0.62
    elif "at-rich" in lower or "low gc" in lower:
        target_gc = 0.35

    requested_motifs: List[str] = []
    avoid_motifs: List[str] = []
    for alias, motif_id in _MOTIF_ALIASES.items():
        if re.search(rf"(?:without|avoid|no)\s+{re.escape(alias)}", lower):
            if motif_id not in avoid_motifs:
                avoid_motifs.append(motif_id)
        elif alias in lower and motif_id not in requested_motifs:
            requested_motifs.append(motif_id)

    return {
        "prompt": prompt,
        "target_class": target_class,
        "target_class_id": CLASS_TO_ID[target_class],
        "suppress_class": suppress_class,
        "suppress_class_id": CLASS_TO_ID[suppress_class] if suppress_class else None,
        "target_gc": target_gc,
        "requested_motifs": requested_motifs,
        "avoid_motifs": avoid_motifs,
    }


def _consensus_from_pfm(pfm: np.ndarray) -> str:
    return "".join(_BASES[int(i)] for i in np.argmax(pfm, axis=1))


@torch.no_grad()
def score_sequence_ensemble(
    models: Sequence[nn.Module],
    seq: str,
    device: torch.device,
    seq_length: int = 300,
    temperatures: Sequence[float] | None = None,
) -> np.ndarray:
    """Return averaged calibrated probabilities across one or more oracle models."""
    x = torch.from_numpy(one_hot_encode(seq, seq_length)).unsqueeze(0).to(device)
    temps = temperatures if temperatures is not None else [1.0] * len(models)
    probs_sum = np.zeros(len(CLASS_NAMES), dtype=np.float64)
    for m, t in zip(models, temps):
        m.eval()
        logits = m(x) / max(float(t), 1e-4)
        probs_sum += torch.softmax(logits, dim=1)[0].cpu().numpy()
    return (probs_sum / float(len(models))).astype(np.float32)


def _objective_score(
    probs: np.ndarray,
    seq: str,
    spec: Dict[str, Any],
    seed_seq: str | None = None,
    suppress_weight: float = 0.5,
    gc_weight: float = 0.6,
    jsd_weight: float = 0.4,
) -> float:
    """Multi-objective score balancing target prob, specificity, GC, and dinucleotide realism."""
    score = float(probs[spec["target_class_id"]])
    if spec["suppress_class_id"] is not None:
        score -= suppress_weight * float(probs[spec["suppress_class_id"]])
    if spec["target_gc"] is not None:
        gc = compute_gc_fraction(seq)
        score -= gc_weight * ((gc - float(spec["target_gc"])) ** 2)
    if seed_seq is not None and jsd_weight > 0.0:
        score -= jsd_weight * dinucleotide_jsd(seed_seq, seq)
    return score


def _batch_objective_scores(
    models: Sequence[nn.Module],
    seqs: List[str],
    device: torch.device,
    seq_length: int,
    temperatures: Sequence[float],
    spec: Dict[str, Any],
    seed_seq: str | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate a batch of candidate sequences across ensemble oracles."""
    x_batch = torch.stack(
        [torch.from_numpy(one_hot_encode(s, seq_length)) for s in seqs], dim=0
    ).to(device)
    probs_sum = np.zeros((len(seqs), len(CLASS_NAMES)), dtype=np.float64)
    with torch.no_grad():
        for m, t in zip(models, temperatures):
            m.eval()
            logits = m(x_batch) / max(float(t), 1e-4)
            probs_sum += torch.softmax(logits, dim=1).cpu().numpy()
    probs_avg = (probs_sum / float(len(models))).astype(np.float32)
    scores = np.array(
        [_objective_score(p, s, spec, seed_seq=seed_seq) for p, s in zip(probs_avg, seqs)],
        dtype=np.float32,
    )
    return scores, probs_avg


def design_sequence_with_oracle(
    model: nn.Module | Sequence[nn.Module],
    seed_sequence: str,
    nl_prompt: str,
    device: torch.device,
    seq_length: int = 300,
    temperature: float | Sequence[float] = 1.0,
    n_ism_steps: int = 6,
    candidate_positions: int = 40,
    ig_steps: int = 16,
    seed: int = 42,
) -> Dict[str, Any]:
    """Constrained NL-guided sequence optimization with post-design IG verification."""
    models = list(model) if isinstance(model, (list, tuple)) else [model]
    temps = list(temperature) if isinstance(temperature, (list, tuple)) else [float(temperature)] * len(models)

    spec = parse_nl_design_prompt(nl_prompt)
    target_id = spec["target_class_id"]

    clean = validate_dna_sequence(seed_sequence, min_len=20)
    seed_cropped = center_crop_or_pad(clean, seq_length)
    curr_seq = seed_cropped
    init_probs = score_sequence_ensemble(models, curr_seq, device, seq_length, temps)
    init_gc = compute_gc_fraction(curr_seq)

    edits: List[Dict[str, Any]] = []
    used_spans: List[Tuple[int, int]] = []

    # Step 1: Motif-aware insertion for requested motifs
    for motif_id in spec["requested_motifs"]:
        consensus = _consensus_from_pfm(BUILTIN_JASPAR_CORE[motif_id]["pfm"])
        w = len(consensus)
        best_pos = None
        best_obj = -1e9
        best_prob = 0.0
        for pos in range(10, seq_length - w - 10, 15):
            if any(not (pos + w <= s or pos >= e) for s, e in used_spans):
                continue
            cand = curr_seq[:pos] + consensus + curr_seq[pos + w :]
            p = score_sequence_ensemble(models, cand, device, seq_length, temps)
            obj = _objective_score(p, cand, spec, seed_seq=seed_cropped)
            if obj > best_obj:
                best_obj = obj
                best_pos = pos
                best_prob = float(p[target_id])
        if best_pos is not None:
            curr_seq = curr_seq[:best_pos] + consensus + curr_seq[best_pos + w :]
            used_spans.append((best_pos, best_pos + w))
            edits.append(
                {
                    "type": "motif_insertion",
                    "motif_id": motif_id,
                    "tf_name": BUILTIN_JASPAR_CORE[motif_id]["tf"],
                    "pos": best_pos,
                    "inserted": consensus,
                    "target_prob": round(best_prob, 4),
                    "objective": round(best_obj, 4),
                }
            )

    # Step 2: Directed greedy ISM refinement under multi-objective constraints
    rng = np.random.default_rng(seed)
    for step in range(1, n_ism_steps + 1):
        curr_probs = score_sequence_ensemble(models, curr_seq, device, seq_length, temps)
        curr_obj = _objective_score(curr_probs, curr_seq, spec, seed_seq=seed_cropped)

        avail = [i for i in range(seq_length) if not any(s <= i < e for s, e in used_spans)]
        if not avail:
            break
        sample_pos = rng.choice(avail, size=min(candidate_positions, len(avail)), replace=False)

        cands, meta = [], []
        for pos in sample_pos:
            pos = int(pos)
            orig_b = curr_seq[pos]
            for b in _BASES:
                if b == orig_b:
                    continue
                cands.append(curr_seq[:pos] + b + curr_seq[pos + 1 :])
                meta.append((pos, orig_b, b))

        if not cands:
            break
        scores, probs_avg = _batch_objective_scores(
            models, cands, device, seq_length, temps, spec, seed_seq=seed_cropped
        )
        best_idx = int(np.argmax(scores))
        if float(scores[best_idx]) > curr_obj:
            pos, orig_b, new_b = meta[best_idx]
            curr_seq = cands[best_idx]
            edits.append(
                {
                    "type": "ism_point_mutation",
                    "step": step,
                    "pos": pos,
                    "change": f"{orig_b}->{new_b}",
                    "target_prob": round(float(probs_avg[best_idx, target_id]), 4),
                    "objective": round(float(scores[best_idx]), 4),
                }
            )
        else:
            break

    final_probs = score_sequence_ensemble(models, curr_seq, device, seq_length, temps)
    final_gc = compute_gc_fraction(curr_seq)

    # Step 3: Post-design Integrated Gradients verification on primary oracle
    x_final = torch.from_numpy(one_hot_encode(curr_seq, seq_length)).unsqueeze(0).to(device)
    ig = integrated_gradients(models[0], x_final, target_class=target_id, steps=ig_steps)[0]
    ig_pos = nucleotide_importance_scores(ig)
    pos_attr = np.maximum(ig_pos, 0.0)
    total_pos = float(pos_attr.sum())
    if used_spans and total_pos > 1e-8:
        motif_attr = sum(float(pos_attr[s:e].sum()) for s, e in used_spans)
        motif_len = sum(e - s for s, e in used_spans)
        motif_attr_share = motif_attr / total_pos
        expected_random_share = motif_len / float(seq_length)
        attribution_enrichment = motif_attr_share / max(expected_random_share, 1e-6)
    else:
        motif_attr_share = 0.0
        attribution_enrichment = 0.0

    return {
        "design_spec": spec,
        "n_oracle_models": len(models),
        "initial_probs": {c: round(float(init_probs[i]), 4) for i, c in enumerate(CLASS_NAMES)},
        "final_probs": {c: round(float(final_probs[i]), 4) for i, c in enumerate(CLASS_NAMES)},
        "delta_target_prob": round(float(final_probs[target_id] - init_probs[target_id]), 4),
        "initial_gc": round(init_gc, 4),
        "final_gc": round(final_gc, 4),
        "dinucleotide_jsd_from_seed": round(dinucleotide_jsd(clean[:seq_length], curr_seq), 5),
        "n_edits": len(edits),
        "edits": edits,
        "ig_verification": {
            "inserted_motif_pos_attr_share": round(motif_attr_share, 4),
            "fold_enrichment_over_uniform": round(attribution_enrichment, 2),
        },
        "designed_sequence": curr_seq,
        "scientific_note": (
            "Designed sequences are in-silico oracle optimizations and require "
            "experimental validation (e.g., MPRA/STARR-seq) before biological claims."
        ),
    }
