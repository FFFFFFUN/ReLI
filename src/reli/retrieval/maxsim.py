"""Dense MaxSim scoring retained by ReLI for final candidate ranking.

This module implements Eq. (1) for original dense query tokens and
L2-normalized reconstructed page-token embeddings.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch


def maxsim_score(
    query_embeddings: torch.Tensor,
    page_embeddings: torch.Tensor,
) -> torch.Tensor:
    """Return the MaxSim score for one query--page pair.

    This implements Eq. (1) in the paper: every query token selects its
    highest-scoring page token, and those maxima are summed. Inputs are
    expected to be L2-normalized token embeddings; public retrievers enforce
    that boundary before calling this scoring primitive.
    """

    _validate_token_matrix(query_embeddings, name="query_embeddings")
    _validate_token_matrix(page_embeddings, name="page_embeddings")
    if query_embeddings.shape[1] != page_embeddings.shape[1]:
        raise ValueError("query and page embedding dimensions must match")
    if query_embeddings.device != page_embeddings.device:
        raise ValueError("query and page embeddings must use the same device")

    scores = query_embeddings.float() @ page_embeddings.float().T
    return scores.max(dim=1).values.sum()


def maxsim_scores_padded(
    query_embeddings: torch.Tensor,
    padded_page_embeddings: torch.Tensor,
    page_lengths: torch.Tensor,
) -> torch.Tensor:
    """Score a batch of padded pages without treating padding as page tokens."""

    _validate_token_matrix(query_embeddings, name="query_embeddings")
    if padded_page_embeddings.ndim != 3:
        raise ValueError(
            "padded_page_embeddings must have shape [pages, tokens, dimension]"
        )
    if (
        padded_page_embeddings.shape[0] == 0
        or padded_page_embeddings.shape[1] == 0
        or padded_page_embeddings.shape[2] == 0
    ):
        raise ValueError("padded_page_embeddings cannot contain an empty dimension")
    if page_lengths.ndim != 1:
        raise ValueError("page_lengths must have shape [pages]")
    if page_lengths.shape[0] != padded_page_embeddings.shape[0]:
        raise ValueError("page_lengths must contain one entry per page")
    if query_embeddings.shape[1] != padded_page_embeddings.shape[2]:
        raise ValueError("query and page embedding dimensions must match")
    if (
        query_embeddings.device != padded_page_embeddings.device
        or page_lengths.device != padded_page_embeddings.device
    ):
        raise ValueError("query, page embeddings, and lengths must share a device")
    if page_lengths.dtype not in {
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.uint8,
    }:
        raise TypeError("page_lengths must use an integer dtype")
    if bool(torch.any(page_lengths <= 0)):
        raise ValueError("every page must contain at least one token")
    if bool(torch.any(page_lengths > padded_page_embeddings.shape[1])):
        raise ValueError("page_lengths exceed the padded token dimension")
    if not bool(torch.isfinite(padded_page_embeddings).all()):
        raise ValueError("padded_page_embeddings contain nonfinite values")

    similarities = torch.einsum(
        "qd,ntd->nqt",
        query_embeddings.float(),
        padded_page_embeddings.float(),
    )
    token_positions = torch.arange(
        padded_page_embeddings.shape[1],
        device=padded_page_embeddings.device,
    )
    invalid = token_positions.unsqueeze(0) >= page_lengths.unsqueeze(1)
    similarities.masked_fill_(invalid.unsqueeze(1), -torch.inf)
    return similarities.max(dim=2).values.sum(dim=1)


def maxsim_scores(
    query_embeddings: torch.Tensor,
    pages: Sequence[torch.Tensor],
) -> torch.Tensor:
    """Score a sequence of variable-length pages in one padded batch."""

    _validate_token_matrix(query_embeddings, name="query_embeddings")
    if not pages:
        return torch.empty(
            0,
            dtype=torch.float32,
            device=query_embeddings.device,
        )
    for index, page in enumerate(pages):
        _validate_token_matrix(page, name=f"pages[{index}]")
        if page.shape[1] != query_embeddings.shape[1]:
            raise ValueError("query and page embedding dimensions must match")
        if page.device != query_embeddings.device:
            raise ValueError("query and page embeddings must use the same device")

    lengths = torch.tensor(
        [page.shape[0] for page in pages],
        dtype=torch.int64,
        device=query_embeddings.device,
    )
    maximum = int(lengths.max())
    padded = torch.zeros(
        len(pages),
        maximum,
        query_embeddings.shape[1],
        dtype=torch.float32,
        device=query_embeddings.device,
    )
    for index, page in enumerate(pages):
        padded[index, : page.shape[0]] = page.float()
    return maxsim_scores_padded(query_embeddings, padded, lengths)


def stable_rank(
    candidate_ids: Sequence[str],
    scores: torch.Tensor,
    *,
    limit: int | None = None,
) -> tuple[tuple[str, ...], torch.Tensor]:
    """Rank descending scores and preserve candidate order for exact ties."""

    if scores.ndim != 1 or scores.shape[0] != len(candidate_ids):
        raise ValueError("scores must contain one value per candidate")
    if len(set(candidate_ids)) != len(candidate_ids):
        raise ValueError("candidate_ids must be unique")
    if not bool(torch.isfinite(scores).all()):
        raise ValueError("scores contain nonfinite values")
    if limit is None:
        count = len(candidate_ids)
    else:
        if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        count = min(limit, len(candidate_ids))

    order = torch.argsort(scores, descending=True, stable=True)[:count]
    ranked_ids = tuple(candidate_ids[int(index)] for index in order.cpu())
    return ranked_ids, scores[order]


def _validate_token_matrix(value: torch.Tensor, *, name: str) -> None:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if value.ndim != 2:
        raise ValueError(f"{name} must have shape [tokens, dimension]")
    if value.shape[0] == 0 or value.shape[1] == 0:
        raise ValueError(f"{name} cannot be empty")
    if not value.is_floating_point():
        raise TypeError(f"{name} must use a floating-point dtype")
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} contains nonfinite values")


__all__ = [
    "maxsim_score",
    "maxsim_scores",
    "maxsim_scores_padded",
    "stable_rank",
]
