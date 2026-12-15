"""Nucleotide-level attribution methods: Integrated Gradients, Saliency, and ISM."""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch
import torch.nn as nn


def saliency_input_x_grad(
    model: nn.Module,
    x: torch.Tensor,
    target_class: int,
) -> np.ndarray:
    """Compute Input x Gradient saliency for (1, L, 4) or (B, L, 4) one-hot DNA."""
    model.eval()
    x_in = x.detach().clone().requires_grad_(True)
    logits = model(x_in)
    score = logits[:, target_class].sum()
    model.zero_grad(set_to_none=True)
    score.backward()
    attr = (x_in * x_in.grad).detach().cpu().numpy()
    return attr


def integrated_gradients(
    model: nn.Module,
    x: torch.Tensor,
    target_class: int,
    steps: int = 32,
    baseline: torch.Tensor | None = None,
) -> np.ndarray:
    """Compute Integrated Gradients attribution wrt a zero (or uniform) baseline."""
    model.eval()
    if baseline is None:
        baseline = torch.zeros_like(x)

    alphas = torch.linspace(0.0, 1.0, steps + 1, device=x.device, dtype=x.dtype)
    total_grad = torch.zeros_like(x)

    for i, alpha in enumerate(alphas):
        interp = (baseline + alpha * (x - baseline)).detach().requires_grad_(True)
        logits = model(interp)
        score = logits[:, target_class].sum()
        model.zero_grad(set_to_none=True)
        score.backward()
        weight = 0.5 if (i == 0 or i == steps) else 1.0
        total_grad += weight * interp.grad.detach()

    avg_grad = total_grad / float(steps)
    ig = ((x - baseline) * avg_grad).detach().cpu().numpy()
    return ig


@torch.no_grad()
def in_silico_mutagenesis(
    model: nn.Module,
    x: torch.Tensor,
    target_class: int,
    batch_size: int = 64,
) -> np.ndarray:
    """Compute In-Silico Mutagenesis (ISM) delta-logit matrix of shape (L, 4).

    For a single sequence x of shape (1, L, 4), evaluates every single-nucleotide
    substitution (L * 4 variants) and returns (mutated_logit - ref_logit).
    """
    if x.size(0) != 1:
        raise ValueError("ISM expects a single sequence of shape (1, L, 4).")
    model.eval()
    L = x.size(1)
    ref_logit = float(model(x)[0, target_class].item())

    variants = []
    coords = []
    for pos in range(L):
        for base_idx in range(4):
            if x[0, pos, base_idx] == 1.0:
                continue
            v = x[0].clone()
            v[pos, :] = 0.0
            v[pos, base_idx] = 1.0
            variants.append(v)
            coords.append((pos, base_idx))

    delta = np.zeros((L, 4), dtype=np.float32)
    if not variants:
        return delta

    var_tensor = torch.stack(variants, dim=0)  # (N_var, L, 4)
    preds = []
    for start in range(0, var_tensor.size(0), batch_size):
        chunk = var_tensor[start : start + batch_size]
        logits = model(chunk)[:, target_class].cpu().numpy()
        preds.append(logits)
    all_logits = np.concatenate(preds, axis=0)

    for (pos, base_idx), val in zip(coords, all_logits):
        delta[pos, base_idx] = float(val - ref_logit)
    return delta


def nucleotide_importance_scores(attr: np.ndarray) -> np.ndarray:
    """Collapse (L, 4) attribution into per-position signed importance (L,)."""
    if attr.ndim == 3:
        attr = attr[0]
    # Sum across the 4 nucleotide channels (for one-hot input, only active base is non-zero)
    return attr.sum(axis=-1)


def explain_sequence(
    model: nn.Module,
    x: torch.Tensor,
    target_class: int,
    ig_steps: int = 32,
    run_ism: bool = False,
) -> Dict[str, np.ndarray]:
    """Run Integrated Gradients, Saliency, and optional ISM on a (1, L, 4) sequence."""
    ig = integrated_gradients(model, x, target_class=target_class, steps=ig_steps)[0]
    sal = saliency_input_x_grad(model, x, target_class=target_class)[0]
    out = {
        "ig": ig,
        "ig_pos": nucleotide_importance_scores(ig),
        "saliency": sal,
        "saliency_pos": nucleotide_importance_scores(sal),
    }
    if run_ism:
        ism = in_silico_mutagenesis(model, x, target_class=target_class)
        out["ism"] = ism
        out["ism_max_drop"] = (-ism.min(axis=-1))
    return out
