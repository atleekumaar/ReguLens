"""Strict compute policy and reproducibility utilities for ReguLens.

HARDWARE POLICY:
  - Local NVIDIA RTX 4050 GPU must NEVER be used.
  - Local execution is strictly restricted to torch.device("cpu").
  - Kaggle GPU is used only when running inside a Kaggle environment with
    kaggle_gpu.yaml.
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import yaml


def is_kaggle_environment() -> bool:
    """Return True if executing inside a Kaggle Notebook/Kernel."""
    return bool(
        os.environ.get("KAGGLE_KERNEL_RUN_TYPE")
        or os.path.isdir("/kaggle/working")
    )


def load_config(config_path: str | Path) -> Dict[str, Any]:
    """Load a YAML configuration file."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_device(cfg: Dict[str, Any] | None = None) -> torch.device:
    """Resolve and verify the compute device under the strict hardware policy.

    Locally, this ALWAYS returns torch.device("cpu") and refuses any CUDA
    configuration or allocation.
    """
    in_kaggle = is_kaggle_environment()
    env_label = "Kaggle" if in_kaggle else "Local"

    requested_device = (cfg or {}).get("device", "cpu")
    allow_cuda = bool((cfg or {}).get("allow_cuda", False))

    if not in_kaggle:
        # Strict local policy: never touch local NVIDIA GPU / CUDA.
        if requested_device != "cpu" or allow_cuda:
            raise RuntimeError(
                "STRICT HARDWARE POLICY VIOLATION: CUDA / local NVIDIA GPU "
                "is forbidden in the local environment. Use configs/local_cpu.yaml."
            )
        selected = torch.device("cpu")
        print("=== Device Verification ===")
        print(f"Execution environment : {env_label}")
        print(f"Selected compute device: {selected}")
        print("GPU availability      : Disabled by strict local policy (CPU-only)")
        print("Local NVIDIA GPU check: Confirmed NOT used (torch.device('cpu'))")
        print("===========================")
        return selected

    # Kaggle environment
    if requested_device == "cuda" and allow_cuda:
        cuda_ok = torch.cuda.is_available()
        if cuda_ok:
            gpu_name = torch.cuda.get_device_name(0)
            selected = torch.device("cuda")
            print("=== Device Verification ===")
            print(f"Execution environment : {env_label}")
            print(f"Selected compute device: {selected}")
            print("GPU availability      : True (Kaggle accelerator)")
            print(f"GPU name              : {gpu_name}")
            print("Local NVIDIA GPU check: Confirmed NOT used (running on Kaggle)")
            print("===========================")
            return selected

    selected = torch.device("cpu")
    print("=== Device Verification ===")
    print(f"Execution environment : {env_label}")
    print(f"Selected compute device: {selected}")
    print("GPU availability      : False or disabled by config (using Kaggle CPU)")
    print("Local NVIDIA GPU check: Confirmed NOT used")
    print("===========================")
    return selected


def set_seed(seed: int = 42) -> None:
    """Set deterministic random seeds for Python, NumPy, and PyTorch CPU."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
