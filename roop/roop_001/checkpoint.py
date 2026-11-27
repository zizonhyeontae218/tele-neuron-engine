"""Atomic training checkpoints containing only parameters and replay metadata."""

import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from .config import RoopConfig


FORMAT_VERSION = 1


def save_checkpoint(path: str | Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as destination:
            temporary = Path(destination.name)
            torch.save({**payload, "format_version": FORMAT_VERSION}, destination)
            destination.flush()
            os.fsync(destination.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_checkpoint(path: str | Path, *, mmap: bool = False) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=mmap)
    if not isinstance(payload, dict) or payload.get("format_version") != FORMAT_VERSION:
        raise ValueError("Unsupported Roop checkpoint format.")
    return payload


def restore_model(path: str | Path, device: str | torch.device = "cpu"):
    from .model import RoopModel

    payload = load_checkpoint(path)
    model = RoopModel(RoopConfig(**payload["config"]))
    model.load_state_dict(payload["model"])
    return model.to(device).eval(), payload


def capture_rng(device: torch.device, sampler: torch.Generator) -> dict:
    states = {"torch": torch.get_rng_state(), "sampler": sampler.get_state()}
    if device.type == "cuda":
        states["cuda"] = torch.cuda.get_rng_state(device)
    return states


def restore_rng(states: dict, device: torch.device, sampler: torch.Generator) -> None:
    torch.set_rng_state(states["torch"])
    sampler.set_state(states["sampler"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(states["cuda"], device)
