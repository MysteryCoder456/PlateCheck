"""Device helpers shared by the frozen model wrappers."""

from __future__ import annotations

import gc

import torch


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def release_device_memory(device: torch.device) -> None:
    """Collect dropped tensors and return cached accelerator memory to the system."""
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()
