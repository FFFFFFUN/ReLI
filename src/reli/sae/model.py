"""Top-K SAE behind ReLI's access and recovery representations.

The encoder implements the ranked, nonnegative Top-K code in Eq. (2). The
decoder maps recovery-code prefixes back to page-token embeddings for the
candidate reconstruction in Eq. (6).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True, slots=True)
class SAEForwardOutput:
    """Dense sparse activations and their reconstruction."""

    act: torch.Tensor
    reconstruction: torch.Tensor
    pre_act: torch.Tensor


class TopKSparseAutoencoder(nn.Module):
    """Top-K sparse autoencoder with a normalized decoder dictionary.

    A single ranked latent code supplies both role-specific prefixes: ``K_a``
    for sparse candidate access and ``K_r`` for page-token recovery.
    """

    def __init__(
        self,
        input_dim: int,
        dict_size: int,
        top_k: int,
        dead_threshold_steps: int = 4000,
        init_decoder_from_encoder: bool = True,
    ) -> None:
        super().__init__()
        if int(input_dim) <= 0:
            raise ValueError("input_dim must be positive")
        if int(dict_size) <= 0:
            raise ValueError("dict_size must be positive")
        if int(top_k) <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")
        if int(top_k) > int(dict_size):
            raise ValueError(
                f"top_k={top_k} cannot exceed dict_size={dict_size}"
            )
        if int(dead_threshold_steps) <= 0:
            raise ValueError("dead_threshold_steps must be positive")

        self.input_dim = int(input_dim)
        self.dict_size = int(dict_size)
        self.top_k = int(top_k)
        self.dead_threshold_steps = int(dead_threshold_steps)

        self.encoder = nn.Linear(self.input_dim, self.dict_size, bias=True)
        self.decoder = nn.Linear(self.dict_size, self.input_dim, bias=False)
        self.pre_bias = nn.Parameter(torch.zeros(self.input_dim))

        nn.init.kaiming_uniform_(self.encoder.weight, nonlinearity="relu")
        nn.init.zeros_(self.encoder.bias)
        if init_decoder_from_encoder:
            self.decoder.weight.data = self.encoder.weight.data.T.clone()
        else:
            nn.init.kaiming_uniform_(
                self.decoder.weight,
                nonlinearity="linear",
            )
        self.normalize_decoder_()

        self.register_buffer(
            "steps_since_fired",
            torch.zeros(self.dict_size, dtype=torch.long),
        )

    def encode_dense(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return a dense Top-K code and the unthresholded pre-activations."""

        pre_act = self.encoder(x - self.pre_bias)
        values, indices = torch.topk(pre_act, k=self.top_k, dim=-1)
        values = F.relu(values)
        act = torch.zeros_like(pre_act)
        act.scatter_(-1, indices, values)
        return act, pre_act

    def encode_topk(
        self,
        x: torch.Tensor,
        top_k: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the ranked nonnegative code defined in Eq. (2)."""

        k = self.top_k if top_k is None else int(top_k)
        if k <= 0 or k > self.dict_size:
            raise ValueError(
                f"top_k must be in [1, {self.dict_size}], got {k}"
            )
        pre_act = self.encoder(x - self.pre_bias)
        values, indices = torch.topk(pre_act, k=k, dim=-1)
        values = F.relu(values)
        return indices, values, pre_act

    def decode(self, act: torch.Tensor) -> torch.Tensor:
        """Decode a dense latent code."""

        return self.decoder(act) + self.pre_bias

    def decode_topk(
        self,
        indices: torch.Tensor,
        values: torch.Tensor,
        k: int | None = None,
    ) -> torch.Tensor:
        """Decode a recovery-code prefix as used in Eq. (6)."""

        if indices.ndim != 2 or values.ndim != 2:
            raise ValueError("indices and values must be rank-2 tensors")
        if indices.shape != values.shape:
            raise ValueError("indices and values must have the same shape")
        if indices.dtype != torch.long:
            raise TypeError("indices must use torch.long")
        if k is not None:
            prefix = int(k)
            if prefix <= 0 or prefix > indices.shape[1]:
                raise ValueError(
                    f"k must be in [1, {indices.shape[1]}], got {prefix}"
                )
            indices = indices[:, :prefix]
            values = values[:, :prefix]
        atoms = F.embedding(indices, self.decoder.weight.T)
        return (atoms * values.unsqueeze(-1)).sum(dim=1) + self.pre_bias

    def forward(self, x: torch.Tensor) -> SAEForwardOutput:
        act, pre_act = self.encode_dense(x)
        return SAEForwardOutput(
            act=act,
            reconstruction=self.decode(act),
            pre_act=pre_act,
        )

    @torch.no_grad()
    def normalize_decoder_(self) -> None:
        """Normalize every decoder atom to unit L2 norm in place."""

        norms = self.decoder.weight.norm(dim=0, keepdim=True).clamp(min=1e-8)
        self.decoder.weight.data /= norms

    @torch.no_grad()
    def update_dead_neuron_stats(self, act: torch.Tensor) -> None:
        """Update steps-since-fired counters from a dense activation batch."""

        if act.ndim != 2 or act.shape[1] != self.dict_size:
            raise ValueError(
                "act must have shape [tokens, dict_size] for dead-latent tracking"
            )
        fired = (act > 0).any(dim=0)
        self.steps_since_fired[fired] = 0
        self.steps_since_fired[~fired] += 1

    @torch.no_grad()
    def get_dead_mask(self) -> torch.Tensor:
        """Return the latents inactive for at least the configured threshold."""

        return self.steps_since_fired >= self.dead_threshold_steps

    def model_config(self) -> dict[str, Any]:
        """Return the checkpoint-compatible architecture configuration."""

        return {
            "input_dim": self.input_dim,
            "dict_size": self.dict_size,
            "top_k": self.top_k,
            "dead_threshold_steps": self.dead_threshold_steps,
            "architecture": "topk_sae",
        }


__all__ = ["SAEForwardOutput", "TopKSparseAutoencoder"]
