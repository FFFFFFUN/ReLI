"""Primitive losses for ReLI's recovery-oriented SAE training.

Uniform reconstruction implements Eq. (7), evidence weighting implements
Eq. (8), and the dead-latent auxiliary term contributes to Eq. (10).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def reconstruction_loss(
    reconstruction: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Compute the uniform reconstruction loss in Eq. (7)."""

    return F.mse_loss(
        reconstruction,
        target,
        reduction="none",
    ).sum(dim=-1).mean()


def weighted_reconstruction_loss(
    reconstruction: torch.Tensor,
    target: torch.Tensor,
    token_weights: torch.Tensor,
) -> torch.Tensor:
    """Compute the evidence-weighted reconstruction loss in Eq. (8)."""

    per_token = F.mse_loss(
        reconstruction,
        target,
        reduction="none",
    ).sum(dim=-1)
    weights = (
        token_weights.detach()
        .to(device=per_token.device, dtype=per_token.dtype)
        .view_as(per_token)
    )
    denominator = weights.sum().clamp_min(1e-6)
    return (per_token * weights).sum() / denominator


class EvidenceGuidedReconstructionLoss(nn.Module):
    """Module form of the Evidence-Guided Reconstruction Loss in Eq. (8)."""

    def forward(
        self,
        reconstruction: torch.Tensor,
        target: torch.Tensor,
        token_weights: torch.Tensor,
    ) -> torch.Tensor:
        return weighted_reconstruction_loss(
            reconstruction,
            target,
            token_weights,
        )


def dead_latent_aux_loss(
    pre_act: torch.Tensor,
    dead_mask: torch.Tensor,
    residual: torch.Tensor,
    decoder_weight: torch.Tensor,
    k_aux: int = 32,
) -> torch.Tensor:
    """Compute the TopKSAE dead-latent auxiliary term used in Eq. (10)."""

    n_dead = int(dead_mask.sum().item())
    if n_dead == 0:
        return torch.tensor(0.0, device=residual.device)

    dead_pre_act = pre_act[:, dead_mask]
    k = min(max(1, int(k_aux)), n_dead)
    values, indices = torch.topk(dead_pre_act, k=k, dim=-1)
    values = F.relu(values)
    aux_act = torch.zeros_like(dead_pre_act)
    aux_act.scatter_(-1, indices, values)
    aux_reconstruction = aux_act @ decoder_weight[:, dead_mask].T
    return F.mse_loss(
        aux_reconstruction,
        residual,
        reduction="none",
    ).sum(dim=-1).mean()


def build_act_from_topk(
    pre_act: torch.Tensor,
    indices: torch.Tensor,
    values: torch.Tensor,
    k: int,
) -> torch.Tensor:
    """Materialize the first ``k`` entries of a ranked Top-K code."""

    prefix = int(k)
    if prefix <= 0 or prefix > indices.shape[1]:
        raise ValueError(f"k must be in [1, {indices.shape[1]}], got {prefix}")
    if (
        pre_act.ndim != 2
        or indices.ndim != 2
        or values.ndim != 2
        or indices.shape != values.shape
        or indices.shape[0] != pre_act.shape[0]
    ):
        raise ValueError("pre_act, indices, and values have incompatible shapes")
    act = torch.zeros_like(pre_act)
    act.scatter_(-1, indices[:, :prefix], values[:, :prefix])
    return act


__all__ = [
    "EvidenceGuidedReconstructionLoss",
    "build_act_from_topk",
    "dead_latent_aux_loss",
    "reconstruction_loss",
    "weighted_reconstruction_loss",
]
