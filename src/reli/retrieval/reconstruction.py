"""Stage 2 of ReLI: reconstruct page tokens only for shortlisted pages.

Packed ``K_r`` codes are decoded and L2-normalized according to Eq. (6).
PyTorch provides the reference path, while Triton provides an optional CUDA
acceleration path for the same decoding operation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F

from reli.storage.recovery import GatheredRecoveryCodes, PackedRecoveryCodeStore


ReconstructionBackend = Literal["torch", "triton", "auto"]
SUPPORTED_TRITON_TOP_K = frozenset({8, 16, 32, 64, 128})

try:  # Triton is an optional serving acceleration dependency.
    import triton as _triton
    import triton.language as _tl
except (ImportError, ModuleNotFoundError):
    _triton = None
    _tl = None


if _triton is not None:

    @_triton.jit(do_not_specialize=["n_tokens"])
    def _packed_reconstruction_kernel(
        indices,
        values,
        decoder_atoms,
        pre_bias,
        output,
        n_tokens,
        top_k: _tl.constexpr,
        dimension: _tl.constexpr,
        block_tokens: _tl.constexpr,
        block_dimension: _tl.constexpr,
    ):
        token_block = _tl.program_id(0)
        dimension_block = _tl.program_id(1)
        token_offsets = token_block * block_tokens + _tl.arange(0, block_tokens)
        dimension_offsets = (
            dimension_block * block_dimension + _tl.arange(0, block_dimension)
        )
        token_mask = token_offsets < n_tokens
        mask = token_mask[:, None] & (dimension_offsets[None, :] < dimension)
        accumulator = _tl.zeros((block_tokens, block_dimension), _tl.float32)
        for k in range(top_k):
            latent_ids = _tl.load(
                indices + token_offsets * top_k + k,
                mask=token_mask,
                other=0,
            ).to(_tl.int32)
            latent_values = _tl.load(
                values + token_offsets * top_k + k,
                mask=token_mask,
                other=0.0,
            ).to(_tl.float16)
            atoms = _tl.load(
                decoder_atoms
                + latent_ids[:, None] * dimension
                + dimension_offsets[None, :],
                mask=mask,
                other=0.0,
            ).to(_tl.float16)
            product = (atoms * latent_values[:, None]).to(_tl.float16)
            accumulator += product.to(_tl.float32)
        bias = _tl.load(
            pre_bias + dimension_offsets,
            mask=dimension_offsets < dimension,
            other=0.0,
        ).to(_tl.float32)
        _tl.store(
            output
            + token_offsets[:, None] * dimension
            + dimension_offsets[None, :],
            accumulator + bias[None, :],
            mask=mask,
        )


@dataclass(frozen=True, slots=True)
class ReconstructedPages:
    """Dense page-token embeddings aligned with the requested shortlist."""

    page_ids: tuple[str, ...]
    page_positions: tuple[int, ...]
    pages: tuple[torch.Tensor, ...]
    backend: Literal["torch", "triton"]


def triton_is_available() -> bool:
    """Return whether the optional Triton Python package can be imported."""

    return _triton is not None


def resolve_reconstruction_backend(
    backend: ReconstructionBackend,
    *,
    decoder_atoms: torch.Tensor,
    recovery_k: int,
) -> Literal["torch", "triton"]:
    """Resolve an explicit or automatic reconstruction backend.

    ``auto`` uses Triton only for a CUDA-resident FP16 decoder and one of the
    validated Top-K values.  It otherwise falls back to the portable PyTorch
    reference path.  Explicit ``triton`` requests fail with a clear error when
    these conditions are not met.
    """

    if backend not in {"torch", "triton", "auto"}:
        raise ValueError(f"unknown reconstruction backend: {backend!r}")
    triton_ready = (
        _triton is not None
        and decoder_atoms.is_cuda
        and decoder_atoms.dtype == torch.float16
        and int(recovery_k) in SUPPORTED_TRITON_TOP_K
    )
    if backend == "auto":
        return "triton" if triton_ready else "torch"
    if backend == "triton":
        if _triton is None:
            raise RuntimeError(
                "Triton reconstruction was requested, but Triton is not installed"
            )
        if not decoder_atoms.is_cuda:
            raise RuntimeError(
                "Triton reconstruction requires a CUDA-resident decoder"
            )
        if decoder_atoms.dtype != torch.float16:
            raise TypeError("Triton reconstruction requires an FP16 decoder")
        if int(recovery_k) not in SUPPORTED_TRITON_TOP_K:
            raise ValueError(
                "Triton reconstruction supports recovery_k in "
                f"{sorted(SUPPORTED_TRITON_TOP_K)}"
            )
        return "triton"
    return "torch"


@torch.inference_mode()
def decode_packed_tokens(
    indices: torch.Tensor,
    values: torch.Tensor,
    decoder_atoms: torch.Tensor,
    pre_bias: torch.Tensor,
    *,
    backend: ReconstructionBackend = "torch",
    chunk_tokens: int = 8192,
    l2_normalize: bool = True,
) -> torch.Tensor:
    """Decode and normalize packed ``K_r`` codes as in Eq. (6).

    Decoder atoms and stored values are multiplied in FP16.  Products are then
    accumulated in FP32, the decoder pre-bias is added in FP32, and each
    reconstructed token is L2-normalized before MaxSim when
    ``l2_normalize=True``.
    """

    _validate_reconstruction_inputs(indices, values, decoder_atoms, pre_bias)
    chunk = int(chunk_tokens)
    if chunk <= 0:
        raise ValueError("chunk_tokens must be positive")
    resolved = resolve_reconstruction_backend(
        backend,
        decoder_atoms=decoder_atoms,
        recovery_k=int(indices.shape[1]),
    )
    if indices.shape[0] == 0:
        return torch.empty(
            (0, int(decoder_atoms.shape[1])),
            dtype=torch.float32,
            device=decoder_atoms.device,
        )

    outputs: list[torch.Tensor] = []
    for start in range(0, int(indices.shape[0]), chunk):
        stop = min(start + chunk, int(indices.shape[0]))
        if resolved == "triton":
            reconstructed = _decode_triton(
                indices[start:stop],
                values[start:stop],
                decoder_atoms,
                pre_bias,
            )
        else:
            reconstructed = _decode_torch(
                indices[start:stop],
                values[start:stop],
                decoder_atoms,
                pre_bias,
            )
        if l2_normalize:
            reconstructed = F.normalize(reconstructed, p=2, dim=-1)
        outputs.append(reconstructed)
    return torch.cat(outputs, dim=0)


def _validate_reconstruction_inputs(
    indices: torch.Tensor,
    values: torch.Tensor,
    decoder_atoms: torch.Tensor,
    pre_bias: torch.Tensor,
) -> None:
    if (
        not isinstance(indices, torch.Tensor)
        or not isinstance(values, torch.Tensor)
        or indices.ndim != 2
        or values.ndim != 2
        or indices.shape != values.shape
    ):
        raise ValueError("indices and values must be matching [tokens, K] tensors")
    if indices.dtype != torch.int16:
        raise TypeError("packed recovery indices must use torch.int16")
    if values.dtype != torch.float16:
        raise TypeError("packed recovery values must use torch.float16")
    if indices.shape[1] <= 0:
        raise ValueError("packed recovery codes must have positive width")
    if (
        not isinstance(decoder_atoms, torch.Tensor)
        or decoder_atoms.ndim != 2
        or decoder_atoms.dtype != torch.float16
    ):
        raise TypeError("decoder_atoms must be an [dictionary, dimension] FP16 tensor")
    if (
        not isinstance(pre_bias, torch.Tensor)
        or pre_bias.ndim != 1
        or pre_bias.dtype != torch.float16
    ):
        raise TypeError("pre_bias must be a one-dimensional FP16 tensor")
    if decoder_atoms.device != pre_bias.device:
        raise ValueError("decoder_atoms and pre_bias must be on the same device")
    if decoder_atoms.shape[1] != pre_bias.shape[0]:
        raise ValueError("decoder_atoms and pre_bias dimensions do not match")
    if indices.numel():
        minimum = int(indices.min())
        maximum = int(indices.max())
        if minimum < 0 or maximum >= decoder_atoms.shape[0]:
            raise ValueError(
                f"packed recovery index range [{minimum}, {maximum}] "
                "exceeds the decoder dictionary"
            )
    if not bool(torch.isfinite(values).all()):
        raise ValueError("packed recovery values must be finite")
    if bool(torch.any(values < 0)):
        raise ValueError("packed recovery values must be nonnegative")
    if not bool(torch.isfinite(decoder_atoms).all()):
        raise ValueError("decoder atoms must be finite")
    if not bool(torch.isfinite(pre_bias).all()):
        raise ValueError("decoder pre-bias must be finite")


def _decode_torch(
    indices: torch.Tensor,
    values: torch.Tensor,
    decoder_atoms: torch.Tensor,
    pre_bias: torch.Tensor,
) -> torch.Tensor:
    device = decoder_atoms.device
    device_indices = indices.to(device=device, dtype=torch.long, non_blocking=True)
    device_values = values.to(device=device, dtype=torch.float16, non_blocking=True)
    atoms = F.embedding(device_indices, decoder_atoms)
    products = atoms * device_values.unsqueeze(-1)
    return products.float().sum(dim=1) + pre_bias.float()


def _decode_triton(
    indices: torch.Tensor,
    values: torch.Tensor,
    decoder_atoms: torch.Tensor,
    pre_bias: torch.Tensor,
) -> torch.Tensor:
    assert _triton is not None
    n_tokens, top_k = map(int, indices.shape)
    dimension = int(decoder_atoms.shape[1])
    if not decoder_atoms.is_contiguous():
        raise TypeError("Triton reconstruction requires contiguous decoder atoms")
    device_indices = indices.to(decoder_atoms.device, non_blocking=True)
    device_values = values.to(decoder_atoms.device, non_blocking=True)
    output = torch.empty(
        (n_tokens, dimension),
        dtype=torch.float32,
        device=decoder_atoms.device,
    )
    block_tokens = 4
    block_dimension = 64
    _packed_reconstruction_kernel[
        (
            _triton.cdiv(n_tokens, block_tokens),
            _triton.cdiv(dimension, block_dimension),
        )
    ](
        device_indices,
        device_values,
        decoder_atoms,
        pre_bias,
        output,
        n_tokens,
        top_k=top_k,
        dimension=dimension,
        block_tokens=block_tokens,
        block_dimension=block_dimension,
        num_warps=2,
    )
    return output


@torch.inference_mode()
def reconstruct_shortlisted_pages(
    store: PackedRecoveryCodeStore,
    candidates: list[str | int] | tuple[str | int, ...],
    decoder_atoms: torch.Tensor,
    pre_bias: torch.Tensor,
    *,
    backend: ReconstructionBackend = "torch",
    chunk_tokens: int = 8192,
    l2_normalize: bool = True,
) -> ReconstructedPages:
    """Apply Eq. (6) only to pages returned by Stage 1."""

    if not isinstance(store, PackedRecoveryCodeStore):
        raise TypeError("store must be a PackedRecoveryCodeStore")
    if decoder_atoms.shape != (store.dictionary_size, store.input_dim):
        raise ValueError(
            "decoder shape does not match the recovery-code artifact: "
            f"{tuple(decoder_atoms.shape)} != "
            f"{(store.dictionary_size, store.input_dim)}"
        )
    gathered = store.gather(candidates)
    return reconstruct_gathered_pages(
        gathered,
        decoder_atoms,
        pre_bias,
        backend=backend,
        chunk_tokens=chunk_tokens,
        l2_normalize=l2_normalize,
    )


@torch.inference_mode()
def reconstruct_gathered_pages(
    gathered: GatheredRecoveryCodes,
    decoder_atoms: torch.Tensor,
    pre_bias: torch.Tensor,
    *,
    backend: ReconstructionBackend = "torch",
    chunk_tokens: int = 8192,
    l2_normalize: bool = True,
) -> ReconstructedPages:
    """Decode a gathered shortlist and recover its page boundaries."""

    if not isinstance(gathered, GatheredRecoveryCodes):
        raise TypeError("gathered must be GatheredRecoveryCodes")
    resolved = resolve_reconstruction_backend(
        backend,
        decoder_atoms=decoder_atoms,
        recovery_k=int(gathered.indices.shape[1]),
    )
    reconstructed = decode_packed_tokens(
        gathered.indices,
        gathered.values,
        decoder_atoms,
        pre_bias,
        backend=resolved,
        chunk_tokens=chunk_tokens,
        l2_normalize=l2_normalize,
    )
    pages: list[torch.Tensor] = []
    cursor = 0
    for length in gathered.lengths:
        stop = cursor + int(length)
        pages.append(reconstructed[cursor:stop])
        cursor = stop
    if cursor != reconstructed.shape[0]:
        raise ValueError("gathered page lengths do not match the token payload")
    return ReconstructedPages(
        page_ids=gathered.page_ids,
        page_positions=gathered.page_positions,
        pages=tuple(pages),
        backend=resolved,
    )


__all__ = [
    "ReconstructedPages",
    "ReconstructionBackend",
    "SUPPORTED_TRITON_TOP_K",
    "decode_packed_tokens",
    "reconstruct_gathered_pages",
    "reconstruct_shortlisted_pages",
    "resolve_reconstruction_backend",
    "triton_is_available",
]
