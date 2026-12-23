"""Interactive Streamlit Explorer for ReguLens NL-Guided Regulatory DNA Design."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.design.nl_designer import (
    design_cell_type_sequence_with_oracle,
    design_sequence_with_oracle,
    parse_cell_type_design_prompt,
    parse_nl_design_prompt,
)
from src.explainability.attributions import integrated_gradients, nucleotide_importance_scores
from src.models.registry import build_sequence_model
from src.preprocessing.sequence import one_hot_encode


@st.cache_resource
def load_3class_ensemble():
    device = torch.device("cpu")
    ckpt_root = ROOT / "results" / "kaggle_run" / "ReguLens" / "results" / "checkpoints" / "kaggle_gpu"
    if not ckpt_root.exists():
        ckpt_root = ROOT / "results" / "checkpoints" / "kaggle_gpu"
    models = []
    temps = [0.7443, 0.5353]
    for name in ["hybrid_transformer", "lightweight_cnn"]:
        m = build_sequence_model(name, n_classes=3, seq_length=300).to(device)
        st_dict = torch.load(ckpt_root / name / "best.pt", map_location=device, weights_only=True)
        m.load_state_dict(st_dict["model_state_dict"])
        m.eval()
        models.append(m)
    return models, temps, device


@st.cache_resource
def load_mpra_oracle():
    ckpt_path = ROOT / "results" / "checkpoints" / "mpra_hybrid_transformer" / "best.pt"
    if not ckpt_path.exists():
        return None, None
    device = torch.device("cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    seq_len = int(ckpt.get("seq_length", 200))
    m = build_sequence_model(str(ckpt.get("model_name", "hybrid_transformer")), n_classes=3, seq_length=seq_len).to(device)
    m.load_state_dict(ckpt["model_state_dict"])
    m.eval()
    return m, seq_len


def main() -> None:
    st.set_page_config(page_title="ReguLens — NL Regulatory DNA Designer", layout="wide")
    st.title("ReguLens: Natural-Language-Guided Regulatory DNA Design")
    st.caption("Calibrated Sequence Oracles + Integrated Gradients Motif Verification")

    mode = st.sidebar.radio(
        "Oracle Mode",
        ["Cell-Type MPRA Oracle (K562 / HepG2 / SK-N-SH)", "GRCh38 3-Class Ensemble (Background / Promoter / Enhancer)"],
    )

    if mode.startswith("Cell-Type"):
        default_prompt = "Design a HepG2-specific enhancer with HNF4A and ETS1 motifs, low K562 activity, around 50% GC"
        prompt = st.text_input("Natural Language Design Specification", value=default_prompt)
        spec = parse_cell_type_design_prompt(prompt)
    else:
        default_prompt = "Design an enhancer sequence with AP-1 and ETS1 motifs without promoter activity around 50% GC"
        prompt = st.text_input("Natural Language Design Specification", value=default_prompt)
        spec = parse_nl_design_prompt(prompt)

    col1, col2 = st.columns([1, 2])
    with col1:
        st.subheader("Parsed Constraint Schema")
        st.json(spec)

    n_ism = st.sidebar.slider("ISM Refinement Steps", min_value=2, max_value=20, value=10)
    seed_default = (
        "CAAGGGAGTTGTGAGATGTTTTAGCTTTCCAGCATCCGCAACATAGTAAGGCACATAGAATGGGGATGGGTGCTGTCTGTCAAAA"
        "CGTACGTATCCAGCACAAAAAATGTGACTGCAGTGCAGAGAAGAGGAGCTCGTGGGAGCATCTGGTAAGCCATGTTAAGAATGTGG"
        "GTCTAAGAACGATGTGCCATTGAAGGACTTGCAAGCAAGAGAGTAACATGCGTACGTTAGTTATGTTTTACAAGCATCATTCAGGATAGCTGGC"
    )
    seed_seq = st.text_area("Seed DNA Sequence (ACGT)", value=seed_default, height=90)

    if st.button("Run NL-Guided Sequence Design", type="primary"):
        if mode.startswith("Cell-Type"):
            mpra_model, seq_len = load_mpra_oracle()
            if mpra_model is None:
                st.error("MPRA checkpoint not found yet at results/checkpoints/mpra_hybrid_transformer/best.pt")
                return
            res = design_cell_type_sequence_with_oracle(
                model=mpra_model,
                seed_sequence=seed_seq,
                nl_prompt=prompt,
                device=torch.device("cpu"),
                seq_length=seq_len,
                n_ism_steps=n_ism,
            )
            before_vals = res["initial_log2fc"]
            after_vals = res["final_log2fc"]
            ylabel = "Predicted MPRA log2FC"
            target_idx = spec["target_cell_id"]
            ig_model = mpra_model
        else:
            models, temps, device = load_3class_ensemble()
            res = design_sequence_with_oracle(
                model=models,
                seed_sequence=seed_seq,
                nl_prompt=prompt,
                device=device,
                seq_length=300,
                temperature=temps,
                n_ism_steps=n_ism,
            )
            before_vals = res["initial_probs"]
            after_vals = res["final_probs"]
            ylabel = "Calibrated Probability"
            target_idx = spec["target_class_id"]
            ig_model = models[0]
            seq_len = 300

        with col2:
            st.subheader("Before vs. After Design")
            labels = list(before_vals.keys())
            x = np.arange(len(labels))
            fig, ax = plt.subplots(figsize=(6, 3.2))
            ax.bar(x - 0.18, [before_vals[k] for k in labels], width=0.35, label="Initial Seed", color="#94a3b8")
            ax.bar(x + 0.18, [after_vals[k] for k in labels], width=0.35, label="Designed", color="#2563eb")
            ax.set_xticks(x)
            ax.set_xticklabels(labels)
            ax.set_ylabel(ylabel)
            ax.legend()
            st.pyplot(fig)

        st.subheader("Applied Edits & IG Attribution Verification")
        m1, m2, m3 = st.columns(3)
        m1.metric("GC Content", f"{res['final_gc']*100:.1f}%", f"{(res['final_gc']-res['initial_gc'])*100:+.1f}%")
        m2.metric("Dinucleotide JSD", f"{res['dinucleotide_jsd_from_seed']:.5f}")
        m3.metric("IG Motif Enrichment", f"{res['ig_verification']['fold_enrichment_over_uniform']}x")
        st.dataframe(res["edits"])

        # Plot nucleotide IG attribution
        x_fin = torch.from_numpy(one_hot_encode(res["designed_sequence"], seq_len)).unsqueeze(0)
        ig = integrated_gradients(ig_model, x_fin, target_class=target_idx, steps=16)[0]
        scores = nucleotide_importance_scores(ig)
        fig2, ax2 = plt.subplots(figsize=(11, 2.5))
        ax2.bar(np.arange(len(scores)), scores, color=np.where(scores >= 0, "#16a34a", "#dc2626"), width=1.0)
        ax2.set_xlabel("Nucleotide Position (bp)")
        ax2.set_ylabel("IG Attribution")
        ax2.set_title("Post-Design Nucleotide Integrated Gradients")
        st.pyplot(fig2)

        st.code(res["designed_sequence"], language="text")


if __name__ == "__main__":
    main()
