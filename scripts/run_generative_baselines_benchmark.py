"""Head-to-head benchmark of standard DNA design baselines (Random-Mut, AdaLead, PEX)
vs. ReguLens Ensemble Soft-PFM, evaluated on the independent held-out scgram_cnn MPRA critic.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.design.nl_designer import (
    _mpra_objective_score,
    _pairwise_edit_diversity,
    _predict_mpra_ensemble,
    compute_gc_fraction,
    design_cell_type_population_with_ensemble,
    dinucleotide_jsd,
    translate_nl_prompt_with_llm,
)
from src.design.diffusion_generator import design_cell_type_with_diffusion
from src.design.rl_generator import design_cell_type_with_rl
from src.explainability.attributions import integrated_gradients, nucleotide_importance_scores
from src.models.registry import build_sequence_model
from src.motifs.jaspar import get_motif_library
from src.preprocessing.sequence import one_hot_encode, validate_dna_sequence
from src.utils.device import load_config, resolve_device, set_seed

_BASES = "ACGT"


@torch.no_grad()
def eval_mpra_model(model: torch.nn.Module, seq: str, device: torch.device, seq_len: int) -> np.ndarray:
    x = torch.from_numpy(one_hot_encode(seq, seq_len)).unsqueeze(0).to(device)
    x_rc = torch.flip(x, dims=[1, 2])
    return (0.5 * (model(x) + model(x_rc)))[0].cpu().numpy()


def _mutate_seq(seq: str, n_mut: int, rng: np.random.Generator) -> str:
    chars = list(seq)
    for pos in rng.choice(len(chars), size=min(n_mut, len(chars)), replace=False):
        p = int(pos)
        others = [b for b in _BASES if b != chars[p]]
        chars[p] = others[int(rng.integers(3))]
    return "".join(chars)


def _run_random_mut(
    oracle: torch.nn.Module,
    seed_seq: str,
    spec: Dict[str, object],
    device: torch.device,
    seq_len: int,
    budget: int = 288,
    seed: int = 42,
) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    cands = [seed_seq] + [_mutate_seq(seed_seq, int(rng.integers(1, 15)), rng) for _ in range(budget - 1)]
    preds = _predict_mpra_ensemble([oracle], cands, device, seq_len)
    scores = np.array([_mpra_objective_score(p, s, spec, seed_seq=seed_seq) for p, s in zip(preds, cands)])
    top_idx = np.argsort(-scores)[:5]
    top_seqs = [cands[int(i)] for i in top_idx]
    return {"best_seq": top_seqs[0], "best_pred": preds[int(top_idx[0])], "top_seqs": top_seqs}


def _run_adalead(
    oracle: torch.nn.Module,
    seed_seq: str,
    spec: Dict[str, object],
    device: torch.device,
    seq_len: int,
    pop_size: int = 16,
    n_generations: int = 18,
    threshold: float = 0.05,
    seed: int = 42,
) -> Dict[str, object]:
    """AdaLead (Sinai et al., 2020): thresholded parent selection + recombination + local mutation."""
    rng = np.random.default_rng(seed)
    pop = [seed_seq] + [_mutate_seq(seed_seq, int(rng.integers(1, 6)), rng) for _ in range(pop_size - 1)]
    for _ in range(n_generations):
        preds = _predict_mpra_ensemble([oracle], pop, device, seq_len)
        scores = np.array([_mpra_objective_score(p, s, spec, seed_seq=seed_seq) for p, s in zip(preds, pop)])
        max_s = float(np.max(scores))
        parents = [pop[i] for i in range(len(pop)) if scores[i] >= max_s - abs(max_s) * threshold - 0.1]
        if not parents:
            parents = [pop[int(np.argmax(scores))]]
        next_pop = [pop[int(np.argmax(scores))]]
        while len(next_pop) < pop_size:
            p1 = parents[int(rng.integers(len(parents)))]
            p2 = parents[int(rng.integers(len(parents)))]
            if len(parents) > 1 and rng.random() < 0.5:
                cut = int(rng.integers(20, seq_len - 20))
                child = p1[:cut] + p2[cut:]
            else:
                child = p1
            next_pop.append(_mutate_seq(child, int(rng.integers(1, 4)), rng))
        pop = next_pop
    preds = _predict_mpra_ensemble([oracle], pop, device, seq_len)
    scores = np.array([_mpra_objective_score(p, s, spec, seed_seq=seed_seq) for p, s in zip(preds, pop)])
    top_idx = np.argsort(-scores)[:5]
    top_seqs = [pop[int(i)] for i in top_idx]
    return {"best_seq": top_seqs[0], "best_pred": preds[int(top_idx[0])], "top_seqs": top_seqs}


def _run_pex(
    oracle: torch.nn.Module,
    seed_seq: str,
    spec: Dict[str, object],
    device: torch.device,
    seq_len: int,
    pop_size: int = 16,
    n_generations: int = 18,
    seed: int = 42,
) -> Dict[str, object]:
    """PEX (Ren et al., 2022): proximal frontier prioritizing high-score / low-edit-distance sequences."""
    rng = np.random.default_rng(seed)
    archive = [seed_seq] + [_mutate_seq(seed_seq, int(rng.integers(1, 5)), rng) for _ in range(pop_size - 1)]
    for _ in range(n_generations):
        preds = _predict_mpra_ensemble([oracle], archive, device, seq_len)
        scores = np.array([_mpra_objective_score(p, s, spec, seed_seq=seed_seq) for p, s in zip(preds, archive)])
        dists = np.array([sum(a != b for a, b in zip(s, seed_seq)) for s in archive])
        # Proximal frontier: best score at each edit-distance bucket
        frontier = []
        for d_bucket in np.unique(dists // 3):
            idxs = np.where((dists // 3) == d_bucket)[0]
            frontier.append(archive[int(idxs[int(np.argmax(scores[idxs]))])])
        if len(frontier) < 4:
            for i in np.argsort(-scores)[:4]:
                if archive[int(i)] not in frontier:
                    frontier.append(archive[int(i)])
        next_pop = list(frontier[:6])
        while len(next_pop) < pop_size:
            parent = frontier[int(rng.integers(len(frontier)))]
            next_pop.append(_mutate_seq(parent, int(rng.integers(1, 4)), rng))
        archive = next_pop
    preds = _predict_mpra_ensemble([oracle], archive, device, seq_len)
    scores = np.array([_mpra_objective_score(p, s, spec, seed_seq=seed_seq) for p, s in zip(preds, archive)])
    top_idx = np.argsort(-scores)[:5]
    top_seqs = [archive[int(i)] for i in top_idx]
    return {"best_seq": top_seqs[0], "best_pred": preds[int(top_idx[0])], "top_seqs": top_seqs}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/kaggle_gpu.yaml")
    ap.add_argument(
        "--prompt",
        default="Design a HepG2-specific enhancer with HNF4A and ETS1 motifs, low K562 activity, around 50% GC",
    )
    ap.add_argument("--n-seqs", type=int, default=20)
    args = ap.parse_args()

    cfg = load_config(args.config) if Path(args.config).exists() else {"device": "auto", "seed": 42}
    set_seed(int(cfg.get("seed", 42)))
    device = resolve_device(cfg)
    spec = translate_nl_prompt_with_llm(args.prompt)

    hyb_ckpt = torch.load(ROOT / "results/checkpoints/mpra_hybrid_transformer/best.pt", map_location=device, weights_only=True)
    lgt_ckpt = torch.load(ROOT / "results/checkpoints/mpra_lightweight_cnn/best.pt", map_location=device, weights_only=True)
    scg_ckpt = torch.load(ROOT / "results/checkpoints/mpra_scgram_cnn/best.pt", map_location=device, weights_only=True)
    seq_len = int(hyb_ckpt.get("seq_length", 200))

    hyb_model = build_sequence_model("hybrid_transformer", n_classes=3, seq_length=seq_len).to(device)
    hyb_model.load_state_dict(hyb_ckpt["model_state_dict"])
    hyb_model.eval()

    lgt_model = build_sequence_model("lightweight_cnn", n_classes=3, seq_length=seq_len).to(device)
    lgt_model.load_state_dict(lgt_ckpt["model_state_dict"])
    lgt_model.eval()

    heldout_critic = build_sequence_model("scgram_cnn", n_classes=3, seq_length=seq_len).to(device)
    heldout_critic.load_state_dict(scg_ckpt["model_state_dict"])
    heldout_critic.eval()

    ds = load_dataset("HuggingFaceBio/malinois-mpra-regression", split="test", streaming=True)
    seeds: List[str] = []
    for row in ds:
        if float(row["HepG2_log2FC"]) < 0.0 and float(row["K562_log2FC"]) < 0.0 and float(row["SKNSH_log2FC"]) < 0.0:
            try:
                seeds.append(validate_dna_sequence(row["sequence"], min_len=50)[:seq_len])
            except ValueError:
                continue
        if len(seeds) >= args.n_seqs:
            break

    methods = ["Random-Mut", "AdaLead", "PEX", "ReguLens-Ensemble", "RL-Unreg", "ReguLens-RL-XAI", "ReguLens-Diffusion"]
    summary: Dict[str, Dict[str, float]] = {}
    designed_seqs_by_method: Dict[str, List[str]] = {}

    for m_name in methods:
        d_hepg2_critic, m_critic, jsds, gcs, divs = [], [], [], [], []
        method_best_seqs: List[str] = []
        for i, seed_seq in enumerate(seeds):
            if m_name == "Random-Mut":
                out = _run_random_mut(hyb_model, seed_seq, spec, device, seq_len, seed=42 + i)
            elif m_name == "AdaLead":
                out = _run_adalead(hyb_model, seed_seq, spec, device, seq_len, seed=42 + i)
            elif m_name == "PEX":
                out = _run_pex(hyb_model, seed_seq, spec, device, seq_len, seed=42 + i)
            elif m_name == "RL-Unreg":
                out = design_cell_type_with_rl(
                    oracles=[hyb_model],
                    seed_sequence=seed_seq,
                    spec=spec,
                    device=device,
                    seq_length=seq_len,
                    n_steps=18,
                    batch_size=16,
                    kl_beta=0.0,
                    use_xai_reward=False,
                    seed=42 + i,
                )
            elif m_name == "ReguLens-RL-XAI":
                out = design_cell_type_with_rl(
                    oracles=[hyb_model, lgt_model],
                    seed_sequence=seed_seq,
                    spec=spec,
                    device=device,
                    seq_length=seq_len,
                    n_steps=18,
                    batch_size=16,
                    kl_beta=0.02,
                    use_xai_reward=True,
                    seed=42 + i,
                )
            elif m_name == "ReguLens-Diffusion":
                out = design_cell_type_with_diffusion(
                    oracles=[hyb_model, lgt_model],
                    seed_sequence=seed_seq,
                    spec=spec,
                    device=device,
                    seq_length=seq_len,
                    n_steps=18,
                    batch_size=16,
                    seed=42 + i,
                )
            else:
                res = design_cell_type_population_with_ensemble(
                    model=[hyb_model, lgt_model],
                    seed_sequence=seed_seq,
                    nl_prompt=args.prompt,
                    device=device,
                    seq_length=seq_len,
                    pop_size=16,
                    n_generations=18,
                    top_k=5,
                    seed=42 + i,
                )
                out = {"best_seq": res["designed_sequence"], "top_seqs": res["top_k_sequences"]}

            best_seq = out["best_seq"]
            method_best_seqs.append(best_seq)
            p_init = eval_mpra_model(heldout_critic, seed_seq, device, seq_len)
            p_fin = eval_mpra_model(heldout_critic, best_seq, device, seq_len)
            d_hepg2_critic.append(float(p_fin[1] - p_init[1]))
            m_critic.append(float(p_fin[1] - max(p_fin[0], p_fin[2])))
            jsds.append(dinucleotide_jsd(seed_seq, best_seq))
            gcs.append(compute_gc_fraction(best_seq))
            divs.append(_pairwise_edit_diversity(out["top_seqs"]))

        designed_seqs_by_method[m_name] = method_best_seqs
        summary[m_name] = {
            "heldout_critic_delta_hepg2": round(float(np.mean(d_hepg2_critic)), 4),
            "heldout_critic_std": round(float(np.std(d_hepg2_critic)), 4),
            "heldout_critic_specificity_margin": round(float(np.mean(m_critic)), 4),
            "mean_final_gc": round(float(np.mean(gcs)), 4),
            "mean_dinucleotide_jsd": round(float(np.mean(jsds)), 5),
            "mean_top5_diversity": round(float(np.mean(divs)), 4),
        }

    seq_out_path = ROOT / "results" / "metrics" / "generative_baselines_sequences.json"
    seq_out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(seq_out_path, "w", encoding="utf-8") as f:
        json.dump({"seeds": seeds, "methods": designed_seqs_by_method}, f, indent=2)

    out_path = ROOT / "results" / "metrics" / "generative_baselines_eval.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "prompt": args.prompt,
        "n_sequences": len(seeds),
        "heldout_critic": "mpra_scgram_cnn",
        "methods": summary,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
