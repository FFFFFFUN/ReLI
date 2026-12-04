"""Complete recovery-oriented SAE objective used to train ReLI.

The implementation combines boundary-adaptive reconstruction from Eq. (9),
EGR at the current and fixed budgets, and the dead-latent auxiliary term into
the training objective in Eq. (10).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import torch

from reli.sae import TopKSparseAutoencoder

from .losses import (
    build_act_from_topk,
    dead_latent_aux_loss,
    reconstruction_loss,
    weighted_reconstruction_loss,
)
from .schedules import BoundaryAdaptiveSchedule


@dataclass(frozen=True, slots=True)
class ObjectiveOutput:
    """Loss terms and current sparse activations for one optimizer step."""

    total: torch.Tensor
    current_reconstruction: torch.Tensor
    companion_reconstruction: torch.Tensor
    fixed_reconstruction: torch.Tensor
    evidence_current: torch.Tensor
    evidence_fixed: torch.Tensor
    auxiliary: torch.Tensor
    act: torch.Tensor
    current_top_k: int
    companion_top_k: int | None
    fixed_reconstruction_by_k: Mapping[int, torch.Tensor]
    evidence_fixed_by_k: Mapping[int, torch.Tensor]


def _zero_like(reference: torch.Tensor) -> torch.Tensor:
    return reference.new_zeros(())


def recovery_objective(
    model: TopKSparseAutoencoder,
    inputs: torch.Tensor,
    *,
    step_index: int,
    total_steps: int,
    schedule: BoundaryAdaptiveSchedule,
    fixed_top_ks: Sequence[int],
    fixed_weights: Sequence[float],
    fixed_reconstruction_coefficient: float,
    evidence_weights: torch.Tensor | None,
    evidence_current_coefficient: float,
    evidence_fixed_coefficient: float,
    auxiliary_coefficient: float,
) -> ObjectiveOutput:
    """Evaluate the complete recovery-oriented objective in Eq. (10).

    Every reconstruction is decoded from a prefix of one ranked latent code.
    The current, companion, and fixed-budget reconstruction terms follow
    Eq. (9). Coincident budgets intentionally remain separate objective terms.
    """

    if inputs.ndim != 2 or inputs.shape[1] != model.input_dim:
        raise ValueError(
            f"inputs must have shape [tokens, {model.input_dim}]"
        )
    if len(fixed_top_ks) != len(fixed_weights):
        raise ValueError("fixed_top_ks and fixed_weights must have equal length")
    if len(set(int(k) for k in fixed_top_ks)) != len(fixed_top_ks):
        raise ValueError("fixed_top_ks must not contain duplicates")
    for name, value in (
        (
            "fixed_reconstruction_coefficient",
            fixed_reconstruction_coefficient,
        ),
        ("evidence_current_coefficient", evidence_current_coefficient),
        ("evidence_fixed_coefficient", evidence_fixed_coefficient),
        ("auxiliary_coefficient", auxiliary_coefficient),
    ):
        if float(value) < 0:
            raise ValueError(f"{name} must be nonnegative")
    if any(float(weight) < 0 for weight in fixed_weights):
        raise ValueError("fixed_weights must be nonnegative")
    if evidence_weights is None and (
        evidence_current_coefficient > 0 or evidence_fixed_coefficient > 0
    ):
        raise ValueError("EGR coefficients require evidence_weights")
    if evidence_weights is not None and (
        evidence_weights.ndim != 1
        or evidence_weights.shape[0] != inputs.shape[0]
    ):
        raise ValueError("evidence_weights must contain one value per token")

    current_top_k, companion_top_k = schedule.budgets_at_step(
        step_index,
        total_steps,
    )
    largest_budget = max(
        [
            schedule.loss_encode_top_k,
            current_top_k,
            companion_top_k or 0,
            *(int(k) for k in fixed_top_ks),
        ]
    )
    if largest_budget > schedule.loss_encode_top_k:
        raise ValueError(
            "all training budgets must fit inside loss_encode_top_k"
        )

    indices, values, pre_act = model.encode_topk(
        inputs,
        top_k=schedule.loss_encode_top_k,
    )
    act = build_act_from_topk(
        pre_act,
        indices,
        values,
        current_top_k,
    )
    current = model.decode_topk(indices, values, current_top_k)
    current_loss = reconstruction_loss(current, inputs)

    companion_loss = _zero_like(current_loss)
    if companion_top_k is not None:
        companion = model.decode_topk(indices, values, companion_top_k)
        companion_loss = reconstruction_loss(companion, inputs)

    fixed_losses: dict[int, torch.Tensor] = {}
    evidence_fixed_losses: dict[int, torch.Tensor] = {}
    fixed_total = _zero_like(current_loss)
    evidence_fixed_total = _zero_like(current_loss)
    for top_k, weight in zip(fixed_top_ks, fixed_weights):
        budget = int(top_k)
        reconstruction = model.decode_topk(indices, values, budget)
        ordinary = reconstruction_loss(reconstruction, inputs)
        fixed_losses[budget] = ordinary
        fixed_total = fixed_total + float(weight) * ordinary
        if evidence_weights is not None:
            evidence = weighted_reconstruction_loss(
                reconstruction,
                inputs,
                evidence_weights,
            )
            evidence_fixed_losses[budget] = evidence
            evidence_fixed_total = (
                evidence_fixed_total + float(weight) * evidence
            )

    evidence_current = _zero_like(current_loss)
    if evidence_weights is not None:
        evidence_current = weighted_reconstruction_loss(
            current,
            inputs,
            evidence_weights,
        )

    dead_mask = model.get_dead_mask()
    residual = inputs - current.detach()
    k_aux = min(model.top_k, max(1, int(dead_mask.sum().item())))
    auxiliary = dead_latent_aux_loss(
        pre_act,
        dead_mask,
        residual,
        model.decoder.weight,
        k_aux=k_aux,
    )

    total = (
        current_loss
        + schedule.companion_weight * companion_loss
        + float(fixed_reconstruction_coefficient) * fixed_total
        + float(evidence_current_coefficient) * evidence_current
        + float(evidence_fixed_coefficient) * evidence_fixed_total
        + float(auxiliary_coefficient) * auxiliary
    )
    return ObjectiveOutput(
        total=total,
        current_reconstruction=current_loss,
        companion_reconstruction=companion_loss,
        fixed_reconstruction=fixed_total,
        evidence_current=evidence_current,
        evidence_fixed=evidence_fixed_total,
        auxiliary=auxiliary,
        act=act,
        current_top_k=current_top_k,
        companion_top_k=companion_top_k,
        fixed_reconstruction_by_k=fixed_losses,
        evidence_fixed_by_k=evidence_fixed_losses,
    )


__all__ = ["ObjectiveOutput", "recovery_objective"]
