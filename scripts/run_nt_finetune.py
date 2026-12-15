"""Fine-tune last 2 transformer blocks of NT-v2-50M + MLP head on Kaggle GPU."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.hf_stream import CLASS_NAMES, build_streaming_dataset
from src.evaluation.metrics import compute_classification_metrics
from src.models.scgram_adapter import FocalLoss
from src.utils.device import load_config, resolve_device, set_seed


class _SeqTextDataset(Dataset):
    def __init__(self, seqs: list[str], labels: np.ndarray):
        self.seqs = seqs
        self.labels = labels

    def __len__(self) -> int:
        return len(self.seqs)

    def __getitem__(self, idx: int):
        return self.seqs[idx], int(self.labels[idx])


class _NTFineTuner(nn.Module):
    def __init__(self, esm_model: nn.Module, hidden_dim: int, n_classes: int = 3):
        super().__init__()
        self.esm = esm_model
        # Freeze all layers except last 2 encoder blocks
        for p in self.esm.parameters():
            p.requires_grad = False
        if hasattr(self.esm, "encoder") and hasattr(self.esm.encoder, "layer"):
            for layer in self.esm.encoder.layer[-2:]:
                for p in layer.parameters():
                    p.requires_grad = True
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(256, n_classes),
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.esm(input_ids=input_ids, attention_mask=attention_mask)
        hidden = out[0] if isinstance(out, tuple) else out.last_hidden_state
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (hidden * mask).sum(dim=1) / torch.clamp(mask.sum(dim=1), min=1e-6)
        return self.head(pooled)


def main() -> None:
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/kaggle_gpu.yaml")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg.get("seed", 42)))
    device = resolve_device(cfg)
    if device.type != "cuda":
        raise RuntimeError("NT-v2-50M fine-tuning requires Kaggle GPU (cuda).")

    processed_dir = Path(cfg["data"]["processed_dir"])
    if not (processed_dir / "train.npz").exists():
        build_streaming_dataset(cfg, force=False)

    tr = np.load(processed_dir / "train.npz", allow_pickle=True)
    va = np.load(processed_dir / "val.npz", allow_pickle=True)
    te = np.load(processed_dir / "test.npz", allow_pickle=True)

    hf_id = "InstaDeepAI/nucleotide-transformer-v2-50m-multi-species"
    tok = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=True)
    mlm = AutoModelForMaskedLM.from_pretrained(hf_id, trust_remote_code=True)
    esm = mlm.esm if hasattr(mlm, "esm") else mlm
    hidden_dim = int(esm.config.hidden_size)

    model = _NTFineTuner(esm, hidden_dim, n_classes=len(CLASS_NAMES)).to(device)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())

    def collate(batch):
        seqs = [b[0] for b in batch]
        ys = torch.tensor([b[1] for b in batch], dtype=torch.long)
        enc = tok(seqs, padding=True, truncation=True, max_length=128, return_tensors="pt")
        return enc["input_ids"], enc["attention_mask"], ys

    tr_loader = DataLoader(_SeqTextDataset([str(s) for s in tr["sequences"]], tr["labels"]), batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    va_loader = DataLoader(_SeqTextDataset([str(s) for s in va["sequences"]], va["labels"]), batch_size=128, shuffle=False, collate_fn=collate)
    te_loader = DataLoader(_SeqTextDataset([str(s) for s in te["sequences"]], te["labels"]), batch_size=128, shuffle=False, collate_fn=collate)

    counts = np.bincount(tr["labels"], minlength=len(CLASS_NAMES)).astype(np.float32)
    alpha = counts.sum() / (len(CLASS_NAMES) * np.maximum(counts, 1.0))
    alpha = torch.tensor(alpha / alpha.sum() * len(CLASS_NAMES), dtype=torch.float32, device=device)
    criterion = FocalLoss(alpha=alpha, gamma=2.0)

    opt = torch.optim.AdamW(
        [
            {"params": [p for p in model.esm.parameters() if p.requires_grad], "lr": 2e-5},
            {"params": model.head.parameters(), "lr": 1e-3},
        ],
        weight_decay=1e-4,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    torch.cuda.reset_peak_memory_stats(device)

    best_f1 = -1.0
    best_head_and_esm = None
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        for ids, mask, yb in tr_loader:
            ids, mask, yb = ids.to(device), mask.to(device), yb.to(device)
            opt.zero_grad()
            with torch.amp.autocast("cuda"):
                loss = criterion(model(ids, mask), yb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

        va_m = _eval_nt(model, va_loader, device)
        print(f"[NT-v2-50M FT] Epoch {ep}/{args.epochs} val_macro_f1={va_m['macro_f1']:.4f}")
        if va_m["macro_f1"] > best_f1:
            best_f1 = va_m["macro_f1"]
            best_head_and_esm = {k: v.cpu().clone() for k, v in model.state_dict().items() if any(n == k for n, p in model.named_parameters() if p.requires_grad)}

    elapsed = time.time() - t0
    peak_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
    if best_head_and_esm is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_head_and_esm.items()}, strict=False)
    te_m = _eval_nt(model, te_loader, device)

    out = {
        "model": "nt_v2_50m_finetuned_last2",
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "epochs": args.epochs,
        "train_time_sec": round(elapsed, 2),
        "peak_memory_mb": round(peak_mb, 2),
        "test": te_m,
    }
    out_path = ROOT / "results" / "nt_v2_50m_finetuned.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[NT-v2-50M FT] Test Macro-F1={te_m['macro_f1']:.4f} AUROC={te_m['auroc_macro']:.4f}")


@torch.no_grad()
def _eval_nt(model, loader, device):
    model.eval()
    probs, ys = [], []
    for ids, mask, yb in loader:
        with torch.amp.autocast("cuda"):
            logits = model(ids.to(device), mask.to(device))
        probs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        ys.append(yb.numpy())
    yp = np.concatenate(probs, axis=0)
    yt = np.concatenate(ys, axis=0)
    return compute_classification_metrics(yt, yp.argmax(1), yp, CLASS_NAMES)


if __name__ == "__main__":
    main()
