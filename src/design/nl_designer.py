"""Natural-language-guided regulatory DNA sequence design with multi-objective
specificity, GC-content constraints, ensemble oracle support, and post-design
Integrated Gradients verification.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from pathlib import Path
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
    "hnf4a": "MA0114.4_HNF4A",
    "hnf4": "MA0114.4_HNF4A",
    "foxa1": "MA0148.4_FOXA1",
    "gata1": "MA0035.4_GATA1",
    "gata": "MA0035.4_GATA1",
    "rest": "MA0138.2_REST",
}

MPRA_CELL_TYPES = ["K562", "HepG2", "SKNSH"]
MPRA_CELL_TO_ID = {c: i for i, c in enumerate(MPRA_CELL_TYPES)}
_CELL_ALIASES = {
    "k562": "K562",
    "erythroid": "K562",
    "hepg2": "HepG2",
    "liver": "HepG2",
    "hepatocyte": "HepG2",
    "sknsh": "SKNSH",
    "sk-n-sh": "SKNSH",
    "neuronal": "SKNSH",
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


def parse_cell_type_design_prompt(prompt: str) -> Dict[str, Any]:
    """Parse cell-type-specific MPRA design constraints from natural language."""
    lower = prompt.lower()

    target_cell = "HepG2"
    suppress_cells: List[str] = []

    for alias, canonical in _CELL_ALIASES.items():
        if re.search(rf"(?:without|avoid|no|suppress|low)\s+{re.escape(alias)}", lower):
            if canonical not in suppress_cells:
                suppress_cells.append(canonical)
        elif alias in lower:
            target_cell = canonical

    # If "<cell>-specific" is requested, suppress all other MPRA cell types
    if "specific" in lower or "only" in lower:
        for c in MPRA_CELL_TYPES:
            if c != target_cell and c not in suppress_cells:
                suppress_cells.append(c)

    suppress_cells = [c for c in suppress_cells if c != target_cell]

    base_spec = parse_nl_design_prompt(prompt)
    return {
        "mode": "cell_type_mpra",
        "prompt": prompt,
        "target_cell": target_cell,
        "target_cell_id": MPRA_CELL_TO_ID[target_cell],
        "suppress_cell": suppress_cells[0] if suppress_cells else None,
        "suppress_cell_id": MPRA_CELL_TO_ID[suppress_cells[0]] if suppress_cells else None,
        "suppress_cells": suppress_cells,
        "suppress_cell_ids": [MPRA_CELL_TO_ID[c] for c in suppress_cells],
        "target_gc": base_spec["target_gc"],
        "requested_motifs": base_spec["requested_motifs"],
        "avoid_motifs": base_spec["avoid_motifs"],
        "parser_backend": "deterministic_rules",
    }


def _load_local_env() -> None:
    """Load key=value pairs from repo-root .env into os.environ if unset."""
    env_path = Path(__file__).resolve().parents[2] / ".env"
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def translate_nl_prompt_with_llm(prompt: str, timeout: float = 8.0) -> Dict[str, Any]:
    """Translate a free-form biological NL prompt into a validated constraint schema.

    Uses Groq (`GROQ_API_KEY`), Gemini (`GEMINI_API_KEY`), or OpenAI (`OPENAI_API_KEY`)
    in JSON mode when configured, and falls back deterministically to
    `parse_cell_type_design_prompt`.
    """
    _load_local_env()
    fallback = parse_cell_type_design_prompt(prompt)
    sys_msg = (
        "Extract regulatory DNA design constraints as strict JSON with keys: "
        'target_cell ("K562"|"HepG2"|"SKNSH"), suppress_cells (list of those), '
        "target_gc (float 0.15-0.85 or null), requested_motifs (list of motif names like HNF4A, ETS1, FOXA1, GATA1, REST, AP-1, SP1, TBP, CTCF, YY1, NRF1), "
        "avoid_motifs (list of motif names). Output JSON only."
    )
    raw_json: str | None = None
    backend = "deterministic_rules"

    groq_key = os.environ.get("GROQ_API_KEY", "").strip()
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    openai_key = os.environ.get("OPENAI_API_KEY", "").strip()

    try:
        if groq_key:
            url = "https://api.groq.com/openai/v1/chat/completions"
            groq_model = os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")
            body = json.dumps({
                "model": groq_model,
                "response_format": {"type": "json_object"},
                "temperature": 0.0,
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": prompt},
                ],
            }).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=body,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {groq_key}",
                    "User-Agent": "ReguLens/1.0",
                },
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            raw_json = data["choices"][0]["message"]["content"]
            backend = f"llm_groq:{groq_model}"
        elif gemini_key:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={gemini_key}"
            body = json.dumps({
                "contents": [{"parts": [{"text": f"{sys_msg}\n\nPrompt: {prompt}"}]}],
                "generationConfig": {"responseMimeType": "application/json", "temperature": 0.0},
            }).encode("utf-8")
            req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            raw_json = data["candidates"][0]["content"]["parts"][0]["text"]
            backend = "llm_gemini"
        elif openai_key:
            url = "https://api.openai.com/v1/chat/completions"
            body = json.dumps({
                "model": "gpt-4o-mini",
                "response_format": {"type": "json_object"},
                "temperature": 0.0,
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": prompt},
                ],
            }).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=body,
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {openai_key}"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            raw_json = data["choices"][0]["message"]["content"]
            backend = "llm_openai"
    except Exception:
        return fallback

    if not raw_json:
        return fallback

    try:
        parsed = json.loads(raw_json)
        t_cell = parsed.get("target_cell", fallback["target_cell"])
        if t_cell not in MPRA_CELL_TO_ID:
            t_cell = fallback["target_cell"]
        sup_cells = [c for c in parsed.get("suppress_cells", []) if c in MPRA_CELL_TO_ID and c != t_cell]
        if not sup_cells and fallback["suppress_cells"]:
            sup_cells = fallback["suppress_cells"]
        t_gc = parsed.get("target_gc", fallback["target_gc"])
        if t_gc is not None:
            t_gc = min(0.85, max(0.15, float(t_gc)))

        def _map_motifs(items: List[str], default: List[str]) -> List[str]:
            mapped = []
            for m in items or []:
                k = str(m).lower().strip()
                if k in _MOTIF_ALIASES and _MOTIF_ALIASES[k] not in mapped:
                    mapped.append(_MOTIF_ALIASES[k])
                elif m in BUILTIN_JASPAR_CORE and m not in mapped:
                    mapped.append(m)
            return mapped if mapped else default

        return {
            "mode": "cell_type_mpra",
            "prompt": prompt,
            "target_cell": t_cell,
            "target_cell_id": MPRA_CELL_TO_ID[t_cell],
            "suppress_cell": sup_cells[0] if sup_cells else None,
            "suppress_cell_id": MPRA_CELL_TO_ID[sup_cells[0]] if sup_cells else None,
            "suppress_cells": sup_cells,
            "suppress_cell_ids": [MPRA_CELL_TO_ID[c] for c in sup_cells],
            "target_gc": t_gc,
            "requested_motifs": _map_motifs(parsed.get("requested_motifs", []), fallback["requested_motifs"]),
            "avoid_motifs": _map_motifs(parsed.get("avoid_motifs", []), fallback["avoid_motifs"]),
            "parser_backend": backend,
        }
    except Exception:
        return fallback


def _mpra_objective_score(
    preds: np.ndarray,
    seq: str,
    spec: Dict[str, Any],
    seed_seq: str | None = None,
    suppress_weight: float = 1.25,
    offtarget_hinge_threshold: float = 0.3,
    gc_weight: float = 15.0,
    jsd_weight: float = 2.0,
) -> float:
    """Multi-objective score for cell-type-specific log2FC MPRA optimization."""
    score = float(preds[spec["target_cell_id"]])
    sup_ids = spec.get("suppress_cell_ids") or (
        [spec["suppress_cell_id"]] if spec.get("suppress_cell_id") is not None else []
    )
    for sid in sup_ids:
        val = float(preds[sid])
        hinge = max(0.0, val - offtarget_hinge_threshold)
        score -= suppress_weight * hinge + 0.35 * val
    if spec["target_gc"] is not None:
        gc = compute_gc_fraction(seq)
        score -= gc_weight * ((gc - float(spec["target_gc"])) ** 2)
    if seed_seq is not None and jsd_weight > 0.0:
        score -= jsd_weight * dinucleotide_jsd(seed_seq, seq)
    return score


@torch.no_grad()
def _predict_mpra_single(
    model: nn.Module,
    seqs: List[str],
    device: torch.device,
    seq_length: int,
) -> np.ndarray:
    x_batch = torch.stack(
        [torch.from_numpy(one_hot_encode(s, seq_length)) for s in seqs], dim=0
    ).to(device)
    model.eval()
    return model(x_batch).cpu().numpy()


def design_cell_type_sequence_with_oracle(
    model: nn.Module,
    seed_sequence: str,
    nl_prompt: str,
    device: torch.device,
    seq_length: int = 200,
    n_ism_steps: int = 25,
    candidate_positions: int = 60,
    ig_steps: int = 16,
    seed: int = 42,
) -> Dict[str, Any]:
    """Design a cell-type-specific regulatory sequence using an MPRA regression oracle."""
    spec = parse_cell_type_design_prompt(nl_prompt)
    target_id = spec["target_cell_id"]

    clean = validate_dna_sequence(seed_sequence, min_len=20)
    seed_cropped = center_crop_or_pad(clean, seq_length)
    curr_seq = seed_cropped
    init_preds = _predict_mpra_single(model, [curr_seq], device, seq_length)[0]
    init_gc = compute_gc_fraction(curr_seq)

    edits: List[Dict[str, Any]] = []
    used_spans: List[Tuple[int, int]] = []

    for motif_id in spec["requested_motifs"]:
        consensus = _consensus_from_pfm(BUILTIN_JASPAR_CORE[motif_id]["pfm"])
        w = len(consensus)
        best_pos = None
        best_obj = -1e9
        best_pred = 0.0
        for pos in range(10, seq_length - w - 10, 10):
            if any(not (pos + w <= s or pos >= e) for s, e in used_spans):
                continue
            cand = curr_seq[:pos] + consensus + curr_seq[pos + w :]
            p = _predict_mpra_single(model, [cand], device, seq_length)[0]
            obj = _mpra_objective_score(p, cand, spec, seed_seq=seed_cropped)
            if obj > best_obj:
                best_obj = obj
                best_pos = pos
                best_pred = float(p[target_id])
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
                    "target_log2fc": round(best_pred, 4),
                    "objective": round(best_obj, 4),
                }
            )

    rng = np.random.default_rng(seed)
    for step in range(1, n_ism_steps + 1):
        curr_preds = _predict_mpra_single(model, [curr_seq], device, seq_length)[0]
        curr_obj = _mpra_objective_score(curr_preds, curr_seq, spec, seed_seq=seed_cropped)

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

        preds_batch = _predict_mpra_single(model, cands, device, seq_length)
        scores = np.array(
            [_mpra_objective_score(p, s, spec, seed_seq=seed_cropped) for p, s in zip(preds_batch, cands)],
            dtype=np.float32,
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
                    "target_log2fc": round(float(preds_batch[best_idx, target_id]), 4),
                    "objective": round(float(scores[best_idx]), 4),
                }
            )
        else:
            break

    final_preds = _predict_mpra_single(model, [curr_seq], device, seq_length)[0]
    final_gc = compute_gc_fraction(curr_seq)

    x_final = torch.from_numpy(one_hot_encode(curr_seq, seq_length)).unsqueeze(0).to(device)
    ig = integrated_gradients(model, x_final, target_class=target_id, steps=ig_steps)[0]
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

    sup_ids = spec.get("suppress_cell_ids") or (
        [spec["suppress_cell_id"]] if spec.get("suppress_cell_id") is not None else []
    )
    max_other = max((float(final_preds[sid]) for sid in sup_ids), default=None)
    return {
        "design_spec": spec,
        "initial_log2fc": {c: round(float(init_preds[i]), 4) for i, c in enumerate(MPRA_CELL_TYPES)},
        "final_log2fc": {c: round(float(final_preds[i]), 4) for i, c in enumerate(MPRA_CELL_TYPES)},
        "delta_target_log2fc": round(float(final_preds[target_id] - init_preds[target_id]), 4),
        "specificity_margin": (
            round(float(final_preds[target_id] - max_other), 4)
            if max_other is not None
            else None
        ),
        "initial_gc": round(init_gc, 4),
        "final_gc": round(final_gc, 4),
        "dinucleotide_jsd_from_seed": round(dinucleotide_jsd(seed_cropped, curr_seq), 5),
        "n_edits": len(edits),
        "edits": edits,
        "ig_verification": {
            "target_cell": spec["target_cell"],
            "inserted_motif_pos_attr_share": round(motif_attr_share, 4),
            "fold_enrichment_over_uniform": round(attribution_enrichment, 2),
        },
        "designed_sequence": curr_seq,
        "scientific_note": (
            "Designed sequences are in-silico MPRA oracle optimizations and require "
            "wet-lab validation (e.g., MPRA/STARR-seq) before biological claims."
        ),
    }
