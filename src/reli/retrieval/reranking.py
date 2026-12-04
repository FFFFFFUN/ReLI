"""Stage-2 candidate reconstruction and Dense MaxSim reranking.

Candidate pages are reconstructed with Eq. (6) and scored against the original
dense query tokens with Eq. (1), while memory use is bounded by page batches.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import torch

from reli.retrieval.maxsim import maxsim_scores, stable_rank
from reli.retrieval.reconstruction import (
    ReconstructionBackend,
    reconstruct_shortlisted_pages,
    resolve_reconstruction_backend,
)
from reli.storage.recovery import PackedRecoveryCodeStore


@dataclass(frozen=True, slots=True)
class StreamingRerankResult:
    """Scores aligned with sparse candidates and their stable dense ranking."""

    candidate_ids: tuple[str, ...]
    scores: torch.Tensor
    ranked_ids: tuple[str, ...]
    ranked_scores: torch.Tensor
    backend: Literal["torch", "triton"]


@torch.inference_mode()
def streaming_rerank(
    query_embeddings: torch.Tensor,
    candidate_ids: Sequence[str],
    recovery_store: PackedRecoveryCodeStore,
    decoder_atoms: torch.Tensor,
    pre_bias: torch.Tensor,
    *,
    candidate_page_batch_size: int = 32,
    chunk_tokens: int = 8192,
    backend: ReconstructionBackend = "torch",
    rank_limit: int | None = None,
) -> StreamingRerankResult:
    """Reconstruct with Eq. (6) and rerank with Eq. (1) in page batches.

    ``query_embeddings`` are the original normalized dense query tokens from
    the frozen VDR backbone. Candidate pages are read from the memory-mapped
    recovery store, decoded, L2-normalized, scored with MaxSim, and discarded
    one batch at a time. Returned ``scores`` remain aligned with the input
    candidate order. Exact score ties retain that order in ``ranked_ids``.
    """

    if not isinstance(recovery_store, PackedRecoveryCodeStore):
        raise TypeError("recovery_store must be a PackedRecoveryCodeStore")
    _validate_query(query_embeddings, input_dim=recovery_store.input_dim)
    candidates = _validate_candidates(candidate_ids)
    batch_size = _positive_integer(
        candidate_page_batch_size,
        name="candidate_page_batch_size",
    )
    token_chunk = _positive_integer(chunk_tokens, name="chunk_tokens")
    _validate_decoder(
        decoder_atoms,
        pre_bias,
        recovery_store=recovery_store,
    )
    resolved_backend = resolve_reconstruction_backend(
        backend,
        decoder_atoms=decoder_atoms,
        recovery_k=recovery_store.recovery_k,
    )

    query_on_device = query_embeddings.to(
        device=decoder_atoms.device,
        non_blocking=True,
    )
    score_batches: list[torch.Tensor] = []
    for start in range(0, len(candidates), batch_size):
        batch_ids = candidates[start : start + batch_size]
        reconstructed = reconstruct_shortlisted_pages(
            recovery_store,
            batch_ids,
            decoder_atoms,
            pre_bias,
            backend=resolved_backend,
            chunk_tokens=token_chunk,
            l2_normalize=True,
        )
        if any(page.shape[0] == 0 for page in reconstructed.pages):
            raise ValueError("candidate pages must contain at least one token")
        batch_scores = maxsim_scores(query_on_device, reconstructed.pages)
        score_batches.append(batch_scores.detach().to(device="cpu"))
        del reconstructed, batch_scores

    if score_batches:
        scores = torch.cat(score_batches, dim=0)
    else:
        scores = torch.empty(0, dtype=torch.float32)
    if scores.shape != (len(candidates),):
        raise RuntimeError("streaming MaxSim scores lost candidate alignment")
    ranked_ids, ranked_scores = stable_rank(
        candidates,
        scores,
        limit=rank_limit,
    )
    return StreamingRerankResult(
        candidate_ids=candidates,
        scores=scores,
        ranked_ids=ranked_ids,
        ranked_scores=ranked_scores,
        backend=resolved_backend,
    )


def _validate_query(query: torch.Tensor, *, input_dim: int) -> None:
    if not isinstance(query, torch.Tensor):
        raise TypeError("query_embeddings must be a torch.Tensor")
    if query.ndim != 2 or query.shape[0] == 0:
        raise ValueError(
            "query_embeddings must have shape [query_tokens, dimension]"
        )
    if query.shape[1] != int(input_dim):
        raise ValueError(
            "query embedding dimension does not match the recovery store"
        )
    if not query.is_floating_point():
        raise TypeError("query_embeddings must use a floating-point dtype")
    if not bool(torch.isfinite(query).all()):
        raise ValueError("query_embeddings contain nonfinite values")
    norms = torch.linalg.vector_norm(query.float(), dim=-1)
    if not bool(
        torch.allclose(
            norms,
            torch.ones_like(norms),
            rtol=5e-3,
            atol=5e-3,
        )
    ):
        raise ValueError("query token embeddings must be L2-normalized")


def _validate_candidates(candidate_ids: Sequence[str]) -> tuple[str, ...]:
    if isinstance(candidate_ids, (str, bytes)) or not isinstance(
        candidate_ids,
        Sequence,
    ):
        raise TypeError("candidate_ids must be a sequence of page IDs")
    candidates = tuple(candidate_ids)
    if any(not isinstance(page_id, str) or not page_id for page_id in candidates):
        raise ValueError("candidate_ids must contain nonempty strings")
    if len(set(candidates)) != len(candidates):
        raise ValueError("candidate_ids must be unique")
    return candidates


def _validate_decoder(
    decoder_atoms: torch.Tensor,
    pre_bias: torch.Tensor,
    *,
    recovery_store: PackedRecoveryCodeStore,
) -> None:
    if not isinstance(recovery_store, PackedRecoveryCodeStore):
        raise TypeError("recovery_store must be a PackedRecoveryCodeStore")
    expected_shape = (
        recovery_store.dictionary_size,
        recovery_store.input_dim,
    )
    if (
        not isinstance(decoder_atoms, torch.Tensor)
        or decoder_atoms.shape != expected_shape
        or decoder_atoms.dtype != torch.float16
    ):
        raise ValueError(
            "decoder_atoms must be an FP16 tensor matching "
            f"[dictionary_size, input_dim]={expected_shape}"
        )
    if (
        not isinstance(pre_bias, torch.Tensor)
        or pre_bias.shape != (recovery_store.input_dim,)
        or pre_bias.dtype != torch.float16
    ):
        raise ValueError(
            "pre_bias must be an FP16 tensor matching the input dimension"
        )
    if decoder_atoms.device != pre_bias.device:
        raise ValueError("decoder_atoms and pre_bias must share a device")
    if not bool(torch.isfinite(decoder_atoms).all()) or not bool(
        torch.isfinite(pre_bias).all()
    ):
        raise ValueError("decoder_atoms and pre_bias must be finite")


def _positive_integer(value: int, *, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


__all__ = ["StreamingRerankResult", "streaming_rerank"]
