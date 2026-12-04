"""Atomic checkpoint I/O for ReLI sparse autoencoders."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, Mapping

import torch

from .model import TopKSparseAutoencoder


def save_sae_checkpoint(
    model: TopKSparseAutoencoder,
    path: str | Path,
    *,
    epoch: int,
    global_step: int,
    args: Mapping[str, Any] | None = None,
    optimizer_state_dict: Mapping[str, Any] | None = None,
    scheduler_state_dict: Mapping[str, Any] | None = None,
    history: Mapping[str, Any] | None = None,
) -> None:
    """Atomically write a checkpoint compatible with the paper pipeline."""

    if not isinstance(model, TopKSparseAutoencoder):
        raise TypeError("model must be a TopKSparseAutoencoder")
    if not isinstance(epoch, int) or isinstance(epoch, bool) or epoch < 0:
        raise ValueError("epoch must be a nonnegative integer")
    if (
        not isinstance(global_step, int)
        or isinstance(global_step, bool)
        or global_step < 0
    ):
        raise ValueError("global_step must be a nonnegative integer")

    destination = _prepare_destination(path)
    payload: dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "model_config": model.model_config(),
        "epoch": int(epoch),
        "global_step": int(global_step),
        "args": dict(args) if args is not None else {},
    }
    if optimizer_state_dict is not None:
        payload["optimizer_state_dict"] = dict(optimizer_state_dict)
    if scheduler_state_dict is not None:
        payload["scheduler_state_dict"] = dict(scheduler_state_dict)
    if history is not None:
        payload["history"] = dict(history)

    descriptor, temporary_name = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        torch.save(payload, temporary)
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        _fsync_directory(destination.parent)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def load_sae_checkpoint(
    path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Safely load one standard ReLI SAE checkpoint.

    ReLI checkpoints contain tensors and primitive Python containers only.
    ``weights_only=True`` rejects arbitrary pickled objects while preserving
    the complete training and model metadata used by the public pipeline.
    """

    checkpoint_path = Path(path)
    if checkpoint_path.is_symlink():
        raise ValueError("refusing to load an SAE checkpoint through a symlink")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"SAE checkpoint does not exist: {checkpoint_path}")
    try:
        payload = torch.load(
            checkpoint_path,
            map_location=map_location,
            weights_only=True,
        )
    except TypeError as error:
        raise RuntimeError(
            "loading ReLI checkpoints requires a PyTorch version that "
            "supports torch.load(weights_only=True)"
        ) from error
    if not isinstance(payload, Mapping):
        raise ValueError("SAE checkpoint must contain a mapping")
    required = {
        "model_state_dict",
        "model_config",
        "epoch",
        "global_step",
        "args",
    }
    missing = required - set(payload)
    if missing:
        raise ValueError(
            f"SAE checkpoint is missing required fields: {sorted(missing)}"
        )
    if not isinstance(payload["model_state_dict"], Mapping):
        raise ValueError("model_state_dict must be a mapping")
    if not isinstance(payload["model_config"], Mapping):
        raise ValueError("model_config must be a mapping")
    return dict(payload)


def _prepare_destination(path: str | Path) -> Path:
    destination = Path(path)
    if not destination.name or destination.name in {".", ".."}:
        raise ValueError("checkpoint path must name a file")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink():
        raise ValueError("refusing to replace an SAE checkpoint symlink")
    if destination.exists() and not destination.is_file():
        raise ValueError("checkpoint destination must be a regular file")
    return destination


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


__all__ = ["load_sae_checkpoint", "save_sae_checkpoint"]
