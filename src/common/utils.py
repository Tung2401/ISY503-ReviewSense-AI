"""Small shared reproducibility and device helpers."""
import random

import numpy as np
import torch


def set_seed(seed=42):
    """Seed Python, NumPy and PyTorch; not a guarantee of bitwise determinism."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(preferred="auto"):
    """Prefer CUDA, then MPS, then CPU; reject unavailable explicit requests."""
    if preferred not in {"auto", "cpu", "cuda", "mps"}:
        raise ValueError(f"Unknown device: {preferred}")
    available = {
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
        "cpu": True,
    }
    if preferred == "auto":
        preferred = next(name for name in ("cuda", "mps", "cpu") if available[name])
    if not available[preferred]:
        raise RuntimeError(f"Requested device unavailable: {preferred}")
    return torch.device(preferred)
