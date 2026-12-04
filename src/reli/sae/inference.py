"""Minimal sparse query encoding for serving."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from reli.storage.sae import SAEServingArtifact


class SparseQueryEncoder(nn.Module):
    """Serving-only Top-K encoder without decoder or training state."""

    def __init__(
        self,
        pre_bias: torch.Tensor,
        encoder_weight: torch.Tensor,
        encoder_bias: torch.Tensor,
    ) -> None:
        super().__init__()
        _validate_state_tensor(pre_bias, name="pre_bias", rank=1)
        _validate_state_tensor(
            encoder_weight,
            name="encoder_weight",
            rank=2,
        )
        _validate_state_tensor(
            encoder_bias,
            name="encoder_bias",
            rank=1,
        )

        input_dim = int(pre_bias.shape[0])
        dictionary_size = int(encoder_bias.shape[0])
        if input_dim == 0:
            raise ValueError("pre_bias cannot be empty")
        if dictionary_size == 0:
            raise ValueError("encoder_bias cannot be empty")
        if tuple(encoder_weight.shape) != (dictionary_size, input_dim):
            raise ValueError(
                "encoder_weight must have shape [dictionary_size, input_dim]"
            )
        state = (pre_bias, encoder_weight, encoder_bias)
        if len({tensor.dtype for tensor in state}) != 1:
            raise TypeError("SAE encoder tensors must use the same dtype")
        if len({tensor.device for tensor in state}) != 1:
            raise ValueError("SAE encoder tensors must be on the same device")

        self.input_dim = input_dim
        self.dict_size = dictionary_size
        self.register_buffer(
            "pre_bias",
            pre_bias.detach().clone(memory_format=torch.contiguous_format),
        )
        self.register_buffer(
            "encoder_weight",
            encoder_weight.detach().clone(
                memory_format=torch.contiguous_format
            ),
        )
        self.register_buffer(
            "encoder_bias",
            encoder_bias.detach().clone(
                memory_format=torch.contiguous_format
            ),
        )
        self.eval()

    @classmethod
    def from_serving_artifact(
        cls,
        artifact: SAEServingArtifact,
        *,
        device: torch.device | str | None = None,
    ) -> "SparseQueryEncoder":
        """Build an encoder from an access or full ReLI serving artifact."""

        if not isinstance(artifact, SAEServingArtifact):
            raise TypeError("artifact must be an SAEServingArtifact")
        if artifact.role not in {"access", "reli"}:
            raise ValueError(
                "SAE serving artifact role must be 'access' or 'reli'"
            )
        encoder = cls(
            artifact.pre_bias,
            artifact.encoder_weight,
            artifact.encoder_bias,
        )
        encoder.to(
            device=(
                torch.device(device)
                if device is not None
                else artifact.pre_bias.device
            ),
            dtype=torch.float32,
        )
        return encoder

    def train(self, mode: bool = True) -> "SparseQueryEncoder":
        """Keep this serving module in evaluation mode."""

        if not isinstance(mode, bool):
            raise TypeError("mode must be a bool")
        if mode:
            raise RuntimeError("SparseQueryEncoder is inference-only")
        return super().train(False)

    @torch.inference_mode()
    def encode_topk(
        self,
        x: torch.Tensor,
        top_k: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return Top-K indices, nonnegative values, and pre-activations."""

        _validate_input_tensor(
            x,
            input_dim=self.input_dim,
            dtype=self.pre_bias.dtype,
            device=self.pre_bias.device,
        )
        k = _validate_top_k(top_k, dictionary_size=self.dict_size)
        pre_act = F.linear(
            x - self.pre_bias,
            self.encoder_weight,
            self.encoder_bias,
        )
        values, indices = torch.topk(pre_act, k=k, dim=-1)
        values = F.relu(values)
        return indices, values, pre_act

    def extra_repr(self) -> str:
        return (
            f"input_dim={self.input_dim}, dict_size={self.dict_size}, "
            f"dtype={self.pre_bias.dtype}, device={self.pre_bias.device}"
        )


def _validate_state_tensor(
    value: Any,
    *,
    name: str,
    rank: int,
) -> None:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if value.ndim != rank:
        raise ValueError(f"{name} must be rank {rank}")
    if value.layout != torch.strided or not value.is_contiguous():
        raise ValueError(f"{name} must be a contiguous strided tensor")
    if not value.is_floating_point():
        raise TypeError(f"{name} must use a floating-point dtype")
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} must contain only finite values")


def _validate_input_tensor(
    value: Any,
    *,
    input_dim: int,
    dtype: torch.dtype,
    device: torch.device,
) -> None:
    if not isinstance(value, torch.Tensor):
        raise TypeError("x must be a torch.Tensor")
    if value.ndim != 2:
        raise ValueError("x must have shape [tokens, input_dim]")
    if value.shape[0] == 0:
        raise ValueError("x cannot contain zero tokens")
    if int(value.shape[1]) != input_dim:
        raise ValueError(
            f"x must have input dimension {input_dim}, got {value.shape[1]}"
        )
    if value.layout != torch.strided or not value.is_contiguous():
        raise ValueError("x must be a contiguous strided tensor")
    if not value.is_floating_point():
        raise TypeError("x must use a floating-point dtype")
    if value.dtype != dtype:
        raise TypeError(
            f"x must use encoder dtype {dtype}, got {value.dtype}"
        )
    if value.device != device:
        raise ValueError(
            f"x must be on encoder device {device}, got {value.device}"
        )
    if not bool(torch.isfinite(value).all()):
        raise ValueError("x must contain only finite values")


def _validate_top_k(value: Any, *, dictionary_size: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError("top_k must be an integer")
    if value <= 0 or value > dictionary_size:
        raise ValueError(
            f"top_k must be in [1, {dictionary_size}], got {value}"
        )
    return int(value)


__all__ = ["SparseQueryEncoder"]
