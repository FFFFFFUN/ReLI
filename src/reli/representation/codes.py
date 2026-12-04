"""Role-specific sparse token codes derived from one ranked SAE code.

The nonnegative Top-K selection follows Eq. (2). ReLI takes ``K_a`` and
``K_r`` prefixes of that ranking for corpus access and page-token recovery,
respectively.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True, slots=True)
class SparseTokenCodes:
    """Top-K latent coordinates and nonnegative values for a token sequence."""

    indices: torch.Tensor
    values: torch.Tensor
    dict_size: int | None = None

    def __post_init__(self) -> None:
        if self.indices.ndim != 2 or self.values.ndim != 2:
            raise ValueError("indices and values must be rank-2 tensors")
        if self.indices.shape != self.values.shape:
            raise ValueError("indices and values must have the same shape")
        if self.indices.dtype not in {
            torch.int16,
            torch.int32,
            torch.int64,
        }:
            raise TypeError("indices must use an integer dtype")
        if not self.values.is_floating_point():
            raise TypeError("values must use a floating-point dtype")
        if not bool(torch.isfinite(self.values).all()):
            raise ValueError("values must be finite")
        if bool((self.values < 0).any()):
            raise ValueError("values must be nonnegative")
        if self.indices.numel() and int(self.indices.min()) < 0:
            raise ValueError("indices must be nonnegative")

        dictionary_size = self.dict_size
        if dictionary_size is not None:
            if int(dictionary_size) <= 0:
                raise ValueError("dict_size must be positive")
            if self.indices.numel():
                minimum = int(self.indices.min())
                maximum = int(self.indices.max())
                if minimum < 0 or maximum >= int(dictionary_size):
                    raise ValueError(
                        "indices must lie within the declared dictionary"
                    )

    @property
    def n_tokens(self) -> int:
        return int(self.indices.shape[0])

    @property
    def budget(self) -> int:
        return int(self.indices.shape[1])

    def prefix(self, budget: int) -> "SparseTokenCodes":
        """Take a role-specific prefix of the ranked latent activations."""

        width = int(budget)
        if width <= 0 or width > self.budget:
            raise ValueError(
                f"budget must be in [1, {self.budget}], got {width}"
            )
        return SparseTokenCodes(
            indices=self.indices[:, :width],
            values=self.values[:, :width],
            dict_size=self.dict_size,
        )


def select_nonnegative_topk(
    pre_activations: torch.Tensor,
    budget: int,
    *,
    dict_size: int | None = None,
) -> SparseTokenCodes:
    """Apply the nonnegative Top-K operator defined in Eq. (2)."""

    if pre_activations.ndim != 2:
        raise ValueError("pre_activations must have shape [tokens, features]")
    if not pre_activations.is_floating_point():
        raise TypeError("pre_activations must use a floating-point dtype")
    if not bool(torch.isfinite(pre_activations).all()):
        raise ValueError("pre_activations must be finite")

    feature_count = int(pre_activations.shape[1])
    width = int(budget)
    if width <= 0 or width > feature_count:
        raise ValueError(
            f"budget must be in [1, {feature_count}], got {width}"
        )
    if dict_size is not None and int(dict_size) != feature_count:
        raise ValueError(
            "dict_size must match the final pre_activations dimension"
        )

    values, indices = torch.topk(pre_activations, k=width, dim=-1)
    return SparseTokenCodes(
        indices=indices,
        values=F.relu(values),
        dict_size=feature_count,
    )


def access_code_prefix(
    ranked_codes: SparseTokenCodes,
    access_budget: int,
) -> SparseTokenCodes:
    """Return the ``K_a`` prefix used to build the sparse access index."""

    return ranked_codes.prefix(access_budget)


def recovery_code_prefix(
    ranked_codes: SparseTokenCodes,
    recovery_budget: int,
) -> SparseTokenCodes:
    """Return the ``K_r`` prefix stored for on-demand reconstruction."""

    return ranked_codes.prefix(recovery_budget)


__all__ = [
    "SparseTokenCodes",
    "access_code_prefix",
    "recovery_code_prefix",
    "select_nonnegative_topk",
]
