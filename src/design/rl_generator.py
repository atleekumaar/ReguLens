"""Phase 2 (NeurIPS/ICLR): XAI- and KL-regularized GRPO/Policy-Gradient DNA generator.

Learns a per-position nucleotide edit policy conditioned on a seed sequence and
NL-parsed regulatory constraints, regularized by:
  1. Ensemble calibrated/MPRA specificity objective
  2. Dinucleotide JSD + GC-content naturalness penalty
  3. KL-divergence anchor to the seed sequence (preventing mode collapse)
  4. Optional JASPAR PWM / IG-motif grammar reward (preventing reward hacking)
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
from src.explainability.attributions import integrated_gradients, nucleotide_importance_scores
from src.motifs.jaspar import get_motif_library
from src.preprocessing.sequence import one_hot_encode

_BASES = "ACGT"


class DNAPolicyNet(nn.Module):
    """Lightweight residual 1D-CNN policy producing per-position (L, 4) edit logits."""

    def __init__(self, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(4, hidden_dim, kernel_size=7, padding=3),
            nn.GELU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(hidden_dim, 4, kernel_size=3, padding=1),
        )
        # Initialize final layer near zero so initial policy stays close to seed prior
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, seed_onehot: torch.Tensor, prior_logits: torch.Tensor) -> torch.Tensor:
        """Args: seed_onehot (1, L, 4), prior_logits (1, L, 4) -> logits (1, L, 4)."""
        delta = self.net(seed_onehot.permute(0, 2, 1)).permute(0, 2, 1)
        return prior_logits + delta


def _motif_consensus(entry: Dict[str, Any]) -> str:
    """Derive consensus string from a motif entry's consensus or PFM matrix."""
    if "consensus" in entry:
        return str(entry["consensus"])
    pfm = np.asarray(entry["pfm"])
    return "".join(_BASES[int(i)] for i in np.argmax(pfm, axis=-1))


def _motif_presence_bonus(seq: str, requested_motifs: Sequence[str], avoid_motifs: Sequence[str]) -> float:
    """Fast deterministic motif grammar score (consensus/core k-mer check)."""
    if not requested_motifs and not avoid_motifs:
        return 0.0
    lib = get_motif_library()
    score = 0.0
    for mid in requested_motifs:
        if mid in lib:
            cons = _motif_consensus(lib[mid])
            if cons in seq:
                score += 0.25
    for mid in avoid_motifs:
        if mid in lib:
            cons = _motif_consensus(lib[mid])
            if cons in seq:
                score -= 0.35
    return float(score)


def _indices_to_seq(indices: np.ndarray) -> str:
    return "".join(_BASES[int(i)] for i in indices)


def design_cell_type_with_rl(
    oracles: Sequence[nn.Module],
    seed_sequence: str,
    spec: Dict[str, Any],
    device: torch.device,
    seq_length: int = 200,
    n_steps: int = 18,
    batch_size: int = 16,
    lr: float = 0.03,
    kl_beta: float = 0.02,
    prior_strength: float = 3.2,
    use_xai_reward: bool = True,
    seed: int = 42,
) -> Dict[str, Any]:
    """Optimize a cell-type-specific DNA sequence distribution via GRPO policy gradient.

    Total oracle evaluations = n_steps * batch_size (default 18 * 16 = 288,
    matching AdaLead/PEX budgets for fair head-to-head comparison).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Seed one-hot and reference prior logits
    x_seed = torch.from_numpy(one_hot_encode(seed_sequence, seq_length)).unsqueeze(0).to(device)  # (1, L, 4)
    prior_logits = x_seed * prior_strength  # favors seed bases initially while allowing exploration
    ref_probs = F.softmax(prior_logits, dim=-1).detach()

    policy = DNAPolicyNet(hidden_dim=48).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)

    requested_motifs = list(spec.get("requested_motifs", []))
    avoid_motifs = list(spec.get("avoid_motifs", []))

    all_candidates: Dict[str, Tuple[float, np.ndarray]] = {}
    history: List[Dict[str, float]] = []

    for step in range(n_steps):
        logits = policy(x_seed, prior_logits)  # (1, L, 4)
        probs = F.softmax(logits, dim=-1)  # (1, L, 4)
        dist = torch.distributions.Categorical(probs=probs.expand(batch_size, -1, -1))
        samples = dist.sample()  # (B, L)
        log_probs = dist.log_prob(samples).sum(dim=-1)  # (B,)

        cand_seqs = [_indices_to_seq(samples[b].detach().cpu().numpy()) for b in range(batch_size)]
        preds = _predict_mpra_ensemble(oracles, cand_seqs, device, seq_length)

        rewards = []
        for s, p in zip(cand_seqs, preds):
            obj = _mpra_objective_score(
                p,
                s,
                spec,
                seed_seq=seed_sequence,
                jsd_weight=0.5 if use_xai_reward else 0.0,
                gc_weight=0.8 if use_xai_reward else 0.2,
            )
            if use_xai_reward:
                obj += _motif_presence_bonus(s, requested_motifs, avoid_motifs)
            rewards.append(obj)
            if s not in all_candidates or obj > all_candidates[s][0]:
                all_candidates[s] = (float(obj), p)

        r_tensor = torch.tensor(rewards, dtype=torch.float32, device=device)
        # GRPO group-relative advantage normalization
        adv = (r_tensor - r_tensor.mean()) / (r_tensor.std() + 1e-6)

        kl_div = (probs * (torch.log(probs + 1e-8) - torch.log(ref_probs + 1e-8))).sum(dim=-1).mean()
        loss = -(log_probs * adv).mean() + kl_beta * kl_div

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        history.append(
            {
                "step": step + 1,
                "mean_reward": round(float(r_tensor.mean().item()), 4),
                "max_reward": round(float(r_tensor.max().item()), 4),
                "kl_div": round(float(kl_div.item()), 4),
            }
        )

    ranked = sorted(all_candidates.items(), key=lambda kv: kv[1][0], reverse=True)
    top_seqs = [kv[0] for kv in ranked[:5]]
    best_seq, (best_reward, best_pred) = ranked[0]

    # Post-design Integrated Gradients verification on best sequence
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
        "use_xai_reward": use_xai_reward,
        "history": history,
    }
