"""DNABERT-2 (117M) frozen-embedding + MLP head benchmark on Kaggle GPU."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.hf_stream import CLASS_NAMES, build_streaming_dataset
from src.evaluation.metrics import compute_classification_metrics
from src.models.scgram_adapter import FocalLoss, count_parameters
from src.utils.device import load_config, resolve_device, set_seed


def load_foundation_model(device: torch.device):
    """Load DNABERT-2-117M (with scGRAM patches) or fall back to NT-v2-50M."""
    from transformers import AutoConfig, AutoModel, AutoModelForMaskedLM, AutoTokenizer

    # Try DNABERT-2-117M first
    try:
        hf_id = "zhihan1996/DNABERT-2-117M"
        tok = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=True)
        cfg = AutoConfig.from_pretrained(hf_id, trust_remote_code=True)
        if not hasattr(cfg, "pad_token_id") or cfg.pad_token_id is None:
            cfg.pad_token_id = getattr(tok, "pad_token_id", 0) or 0
        mdl = AutoModel.from_pretrained(
            hf_id,
            config=cfg,
            trust_remote_code=True,
            low_cpu_mem_usage=False,
        ).to(device).eval()

        for _name, _mod in list(sys.modules.items()):
            if "bert_layers" in _name and hasattr(_mod, "flash_attn_qkvpacked_func"):
                _mod.flash_attn_qkvpacked_func = None
        return hf_id, tok, mdl
    except Exception as err:
        print(f"DNABERT-2 load failed under current transformers stack ({err}); falling back to NT-v2-50M.")
        hf_id = "InstaDeepAI/nucleotide-transformer-v2-50m-multi-species"
        tok = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=True)
        mlm = AutoModelForMaskedLM.from_pretrained(hf_id, trust_remote_code=True)
        mdl = (mlm.esm if hasattr(mlm, "esm") else mlm).to(device).eval()
        return hf_id, tok, mdl


@torch.no_grad()
def extract_embeddings(tok, mdl, sequences: list[str], device: torch.device, batch_size: int = 128) -> np.ndarray:
    """Extract mean-pooled DNABERT-2 embeddings."""
    embs = []
    use_amp = device.type == "cuda"
    for i in range(0, len(sequences), batch_size):
        batch = sequences[i : i + batch_size]
        enc = tok(batch, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
        with torch.amp.autocast("cuda", enabled=use_amp):
            out = mdl(**enc)
            hidden = out[0] if isinstance(out, tuple) else out.last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (hidden * mask).sum(dim=1) / torch.clamp(mask.sum(dim=1), min=1e-6)
        embs.append(pooled.float().cpu().numpy())
    return np.concatenate(embs, axis=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/kaggle_gpu.yaml")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=128)
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg.get("seed", 42)))
    device = resolve_device(cfg)
    if device.type != "cuda":
        raise RuntimeError("DNABERT-2 benchmark is restricted to Kaggle GPU (cuda).")

    processed_dir = Path(cfg["data"]["processed_dir"])
    if not (processed_dir / "train.npz").exists():
        build_streaming_dataset(cfg, force=False)

    tr = np.load(processed_dir / "train.npz", allow_pickle=True)
    va = np.load(processed_dir / "val.npz", allow_pickle=True)
    te = np.load(processed_dir / "test.npz", allow_pickle=True)

    torch.cuda.reset_peak_memory_stats(device)
    t_load0 = time.time()
    hf_id, tok, backbone = load_foundation_model(device)
    backbone_params = sum(p.numel() for p in backbone.parameters())

    X_tr = extract_embeddings(tok, backbone, [str(s) for s in tr["sequences"]], device, args.batch_size)
    X_va = extract_embeddings(tok, backbone, [str(s) for s in va["sequences"]], device, args.batch_size)
    X_te = extract_embeddings(tok, backbone, [str(s) for s in te["sequences"]], device, args.batch_size)
    embed_time = time.time() - t_load0
    embed_peak_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))

    # Free backbone before training head
    del backbone
    torch.cuda.empty_cache()

    y_tr = tr["labels"].astype(np.int64)
    y_va = va["labels"].astype(np.int64)
    y_te = te["labels"].astype(np.int64)

    head = nn.Sequential(
        nn.Linear(X_tr.shape[1], 256),
        nn.GELU(),
        nn.Dropout(0.25),
        nn.Linear(256, len(CLASS_NAMES)),
    ).to(device)
    head_params = count_parameters(head)

    counts = np.bincount(y_tr, minlength=len(CLASS_NAMES)).astype(np.float32)
    alpha = counts.sum() / (len(CLASS_NAMES) * np.maximum(counts, 1.0))
    alpha = torch.tensor(alpha / alpha.sum() * len(CLASS_NAMES), dtype=torch.float32, device=device)
    criterion = FocalLoss(alpha=alpha, gamma=2.0)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)

    tr_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
        batch_size=256,
        shuffle=True,
    )

    t_head0 = time.time()
    best_val_f1 = -1.0
    best_state = None
    for epoch in range(1, args.epochs + 1):
        head.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = criterion(head(xb), yb)
            loss.backward()
            opt.step()

        head.eval()
        with torch.no_grad():
            va_prob = torch.softmax(head(torch.from_numpy(X_va).to(device)), dim=1).cpu().numpy()
        va_m = compute_classification_metrics(y_va, va_prob.argmax(axis=1), va_prob, CLASS_NAMES)
        if va_m["macro_f1"] > best_val_f1:
            best_val_f1 = va_m["macro_f1"]
            best_state = {k: v.cpu().clone() for k, v in head.state_dict().items()}
    head_time = time.time() - t_head0

    if best_state is not None:
        head.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    head.eval()
    with torch.no_grad():
        te_prob = torch.softmax(head(torch.from_numpy(X_te).to(device)), dim=1).cpu().numpy()
    te_m = compute_classification_metrics(y_te, te_prob.argmax(axis=1), te_prob, CLASS_NAMES)

    out = {
        "model": "dna_foundation_frozen_mlp",
        "hf_id": hf_id,
        "backbone_params": int(backbone_params),
        "head_params": int(head_params),
        "embed_time_sec": round(embed_time, 2),
        "head_train_time_sec": round(head_time, 2),
        "peak_memory_mb": round(embed_peak_mb, 2),
        "test": te_m,
    }
    out_path = Path("results/dnabert2_benchmark.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(
        f"[DNABERT-2] Test Macro-F1={te_m['macro_f1']:.4f} "
        f"AUROC={te_m['auroc_macro']:.4f} AUPRC={te_m['auprc_macro']:.4f}"
    )


if __name__ == "__main__":
    main()
