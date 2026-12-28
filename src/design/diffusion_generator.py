"""Phase 2 (NeurIPS/ICLR): Classifier-Guided Discrete Masked Diffusion DNA Generator.

Performs iterative cosine-scheduled mask-and-denoise sampling over (L, 4)
sequences, steered by ensemble oracle gradients (target cell - off-target max),
GC-content guidance, and JASPAR motif grammar preservation.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.design.nl_designer import (
    _mpra_objective_score,
    _pairwise_edit_diversity,
    _predict_mpra_ensemble,
    compute_gc_fraction,
    dinucleotide_jsd,
)
from src.design.rl_generator import _motif_consensus, _motif_presence_bonus
from src.explainability.attributions import integrated_gradients, nucleotide_importance_scores
from src.motifs.jaspar import get_motif_library
from src.preprocessing.sequence import center_crop_or_pad, one_hot_encode

_BASES = "ACGT"


def _oracle_input_gradients(
    oracles: Sequence[nn.Module],
    seq: str,
    spec: Dict[str, Any],
    device: torch.device,
    seq_length: int,
) -> np.ndarray:
    """Compute ensemble input-level gradient w.r.t. cell-type specificity objective."""
    target_id = int(spec.get("target_cell_id", 1))
    suppress_ids = [int(i) for i in spec.get("suppress_cell_ids", [0, 2]) if int(i) != target_id]

    x = torch.from_numpy(one_hot_encode(seq, seq_length)).unsqueeze(0).to(device)
    x.requires_grad_(True)

    total_obj = torch.zeros((), device=device)
    for m in oracles:
        x_rc = torch.flip(x, dims=[1, 2])
        pred = 0.5 * (m(x) + m(x_rc))[0]
        if suppress_ids:
            off_max = torch.stack([pred[sid] for sid in suppress_ids]).max()
            total_obj = total_obj + (pred[target_id] - off_max)
        else:
            total_obj = total_obj + pred[target_id]

    total_obj = total_obj / max(1, len(oracles))
    grad = torch.autograd.grad(total_obj, x, retain_graph=False)[0][0].detach().cpu().numpy()
    return grad  # (L, 4)


def design_cell_type_with_diffusion(
    oracles: Sequence[nn.Module],
    seed_sequence: str,
    spec: Dict[str, Any],
    device: torch.device,
    seq_length: int = 200,
    n_steps: int = 18,
    batch_size: int = 16,
    guidance_scale: float = 4.5,
    prior_strength: float = 2.6,
    seed: int = 42,
) -> Dict[str, Any]:
    """Guided Discrete Masked Diffusion with exact 288-evaluation budget (18 x 16)."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    requested_motifs = list(spec.get("requested_motifs", []))
    avoid_motifs = list(spec.get("avoid_motifs", []))

    current_best = center_crop_or_pad(seed_sequence, seq_length)
    n_pos = len(current_best)
    all_candidates: Dict[str, Tuple[float, np.ndarray]] = {}
    history: List[Dict[str, float]] = []

    for step in range(n_steps):
        # Cosine mask schedule: 22% -> 4% positions masked & resampled per step
        frac = 0.5 * (1.0 + np.cos(np.pi * step / max(1, n_steps - 1)))
        mask_rate = 0.04 + 0.18 * float(frac)
        n_mask = max(2, int(round(mask_rate * seq_length)))

        grad = _oracle_input_gradients(oracles, current_best, spec, device, seq_length)
        x_curr = one_hot_encode(current_best, seq_length)  # (L, 4)

        # Guided denoising logits: current sequence prior + classifier guidance
        logits = x_curr * prior_strength + guidance_scale * grad
        # Mild temperature annealing
        temp = 0.9 - 0.35 * (step / max(1, n_steps - 1))
        probs = np.exp((logits - logits.max(axis=-1, keepdims=True)) / max(temp, 0.25))
        probs /= probs.sum(axis=-1, keepdims=True)

        cand_seqs: List[str] = []
        for _ in range(batch_size):
            chars = list(current_best)
            mask_positions = rng.choice(n_pos, size=min(n_mask, n_pos), replace=False)
            for pos in mask_positions:
                p = int(pos)
                chars[p] = _BASES[int(rng.choice(4, p=probs[p]))]
            cand_seqs.append("".join(chars))

        preds = _predict_mpra_ensemble(oracles, cand_seqs, device, seq_length)
        step_rewards: List[float] = []
        for s, p in zip(cand_seqs, preds):
            obj = _mpra_objective_score(
                p,
                s,
                spec,
                seed_seq=seed_sequence,
                jsd_weight=0.5,
                gc_weight=0.8,
            ) + _motif_presence_bonus(s, requested_motifs, avoid_motifs)
            step_rewards.append(float(obj))
            if s not in all_candidates or obj > all_candidates[s][0]:
                all_candidates[s] = (float(obj), p)

        # Elitist transition for next denoising step
        best_step_idx = int(np.argmax(step_rewards))
        if step_rewards[best_step_idx] >= all_candidates.get(current_best, (-1e9, None))[0]:
            current_best = cand_seqs[best_step_idx]

        history.append(
            {
                "step": step + 1,
                "mask_rate": round(mask_rate, 4),
                "mean_reward": round(float(np.mean(step_rewards)), 4),
                "max_reward": round(float(np.max(step_rewards)), 4),
            }
        )

    ranked = sorted(all_candidates.items(), key=lambda kv: kv[1][0], reverse=True)
    top_seqs = [kv[0] for kv in ranked[:5]]
    best_seq, (best_reward, best_pred) = ranked[0]

    # Post-design Integrated Gradients verification
    target_cell_id = int(spec.get("target_cell_id", 1))
    x_best = torch.from_numpy(one_hot_encode(best_seq, seq_length)).unsqueeze(0).to(device)
    ig = integrated_gradients(oracles[0], x_best, target_class=target_cell_id, steps=16)[0]
    ig_scores = np.maximum(0.0, nucleotide_importance_scores(ig))

    lib = get_motif_library()
    motif_attr_share = 0.0
    motif_bp = 0
    for mid in requested_motifs:
        if mid in lib:
            cons = _motif_consensus(lib[mid])
            idx = best_seq.find(cons)
            if idx != -1:
                motif_attr_share += float(ig_scores[idx : idx + len(cons)].sum())
                motif_bp += len(cons)
    total_pos_ig = float(ig_scores.sum()) + 1e-8
    ig_share = motif_attr_share / total_pos_ig
    expected_share = motif_bp / float(seq_length) if motif_bp > 0 else 1.0
    ig_enrichment = round(ig_share / max(expected_share, 1e-8), 2) if motif_bp > 0 else 0.0

    return {
        "best_seq": best_seq,
        "best_pred": best_pred,
        "best_reward": round(float(best_reward), 4),
        "top_seqs": top_seqs,
        "top5_diversity": round(_pairwise_edit_diversity(top_seqs), 4),
        "final_gc": round(compute_gc_fraction(best_seq), 4),
        "dinucleotide_jsd": round(dinucleotide_jsd(seed_sequence, best_seq), 5),
        "ig_motif_enrichment": ig_enrichment,
        "n_oracle_evals": n_steps * batch_size,
        "history": history,
    }
