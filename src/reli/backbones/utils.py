"""Lightweight tensor utilities shared by backbone adapters.

This module deliberately depends only on PyTorch. Dataset and image loading
belong to the preprocessing layer, so importing a backbone adapter does not
require ``datasets`` or Pillow.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any, Mapping

import torch


def to_device(batch: Mapping[str, Any], device: str | torch.device) -> dict[str, Any]:
    """Move tensor values in a processor batch to ``device``."""

    return {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


def maybe_autocast(device: str | torch.device):
    """Use BF16 autocast on CUDA and a no-op context elsewhere."""

    resolved = torch.device(device)
    if resolved.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def select_page_tokens(
    valid_embeddings: torch.Tensor,
    valid_visual_mask: torch.Tensor,
    page_token_mode: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select page tokens while retaining an aligned CPU visual-token mask."""

    if valid_embeddings.ndim != 2:
        raise ValueError("page embeddings must be a rank-2 tensor")
    if valid_visual_mask.ndim != 1:
        raise ValueError("page visual mask must be a rank-1 tensor")
    if valid_visual_mask.shape[0] != valid_embeddings.shape[0]:
        raise ValueError("page visual mask must align with page embeddings")

    visual_mask = valid_visual_mask.bool()
    if page_token_mode == "all_valid":
        return valid_embeddings, visual_mask.detach().cpu()
    if page_token_mode == "visual_only":
        selected = valid_embeddings[visual_mask.to(valid_embeddings.device)]
        return selected, torch.ones(selected.shape[0], dtype=torch.bool)
    raise ValueError(
        f"unsupported page_token_mode={page_token_mode!r}; "
        "expected 'all_valid' or 'visual_only'"
    )
