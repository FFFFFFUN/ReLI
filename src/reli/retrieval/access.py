"""Stage 1 of ReLI: sparse candidate access with dense query preservation.

The query path forms token access codes as in Eq. (3), pools them with Eq. (4),
and retrieves the top-``M`` candidate set in Eq. (5). The original normalized
query tokens are retained for Stage-2 MaxSim reranking.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from reli.indexing.bm25 import (
    CsrBm25Index,
    SparseSearchConfig,
    SparseSearchResult,
)
from reli.representation.aggregation import (
    SparseAccessVector,
    aggregate_query_access_codes,
)
from reli.representation.codes import SparseTokenCodes
from reli.sae.inference import SparseQueryEncoder
from reli.sae.model import TopKSparseAutoencoder


QueryEncoder = TopKSparseAutoencoder | SparseQueryEncoder


@dataclass(frozen=True, slots=True)
class QueryAccessResult:
    """Sparse candidates and the original normalized query for final MaxSim."""

    normalized_query_embeddings: torch.Tensor
    query_access_codes: SparseTokenCodes
    query_access_vector: SparseAccessVector
    candidates: SparseSearchResult


@torch.inference_mode()
def retrieve_candidates(
    query_token_embeddings: torch.Tensor,
    *,
    sae: QueryEncoder,
    index: CsrBm25Index,
    access_budget: int,
    candidate_budget: int,
    query_feature_budget: int = 70,
) -> QueryAccessResult:
    """Run Eqs. (3)--(5) to retrieve candidates with sparse query codes.

    The original dense query tokens are normalized once and retained for final
    MaxSim. Their SAE codes are used only for sparse corpus access.
    """

    _validate_access_inputs(
        query_token_embeddings,
        sae=sae,
        index=index,
    )
    model_device = sae.pre_bias.device
    normalized_query = F.normalize(
        query_token_embeddings.to(
            device=model_device,
            dtype=torch.float32,
        ),
        p=2,
        dim=-1,
    )
    return _retrieve_candidates_from_normalized(
        normalized_query,
        sae=sae,
        index=index,
        access_budget=access_budget,
        candidate_budget=candidate_budget,
        query_feature_budget=query_feature_budget,
    )


@torch.inference_mode()
def retrieve_candidates_prepared(
    normalized_query_embeddings: torch.Tensor,
    *,
    sae: QueryEncoder,
    index: CsrBm25Index,
    access_budget: int,
    candidate_budget: int,
    query_feature_budget: int = 70,
) -> QueryAccessResult:
    """Retrieve candidates from query tokens normalized before timing.

    Evaluation runners use this entry point after preparing every dense query
    once in host memory. Device transfer, SAE encoding, sparse aggregation,
    and index search remain part of the serving path.
    """

    _validate_access_inputs(
        normalized_query_embeddings,
        sae=sae,
        index=index,
    )
    normalized_query = normalized_query_embeddings.to(
        device=sae.pre_bias.device,
        dtype=torch.float32,
    )
    return _retrieve_candidates_from_normalized(
        normalized_query,
        sae=sae,
        index=index,
        access_budget=access_budget,
        candidate_budget=candidate_budget,
        query_feature_budget=query_feature_budget,
    )


def _retrieve_candidates_from_normalized(
    normalized_query: torch.Tensor,
    *,
    sae: QueryEncoder,
    index: CsrBm25Index,
    access_budget: int,
    candidate_budget: int,
    query_feature_budget: int,
) -> QueryAccessResult:
    access_width = _positive_budget(
        access_budget,
        name="access_budget",
    )
    candidate_count = _positive_budget(
        candidate_budget,
        name="candidate_budget",
    )
    query_feature_count = _positive_budget(
        query_feature_budget,
        name="query_feature_budget",
    )
    if access_width > int(sae.dict_size):
        raise ValueError(
            "access_budget cannot exceed the SAE dictionary size"
        )
    indices, values, _ = sae.encode_topk(
        normalized_query,
        top_k=access_width,
    )
    access_codes = SparseTokenCodes(
        indices=indices,
        values=values,
        dict_size=sae.dict_size,
    )
    access_vector = aggregate_query_access_codes(access_codes)

    search_config = SparseSearchConfig(
        query_top_m=query_feature_count,
        query_prune_score="weight_idf_power",
        query_idf_power=1.0,
        posting_budget=None,
        query_min_idf_percentile=0.0,
        min_idf=0.0,
        max_df_ratio=1.0,
        max_posting_len=None,
    )
    candidates = index.search(
        access_vector.as_mapping(),
        top_m=candidate_count,
        config=search_config,
    )
    return QueryAccessResult(
        normalized_query_embeddings=normalized_query,
        query_access_codes=access_codes,
        query_access_vector=access_vector,
        candidates=candidates,
    )


def _validate_access_inputs(
    query_token_embeddings: torch.Tensor,
    *,
    sae: QueryEncoder,
    index: CsrBm25Index,
) -> None:
    _validate_query_embeddings(query_token_embeddings)
    if not isinstance(sae, (TopKSparseAutoencoder, SparseQueryEncoder)):
        raise TypeError(
            "sae must be a TopKSparseAutoencoder or SparseQueryEncoder"
        )
    if not isinstance(index, CsrBm25Index):
        raise TypeError("index must be a CsrBm25Index")
    if int(query_token_embeddings.shape[1]) != int(sae.input_dim):
        raise ValueError(
            "query embedding dimension must match the SAE input dimension"
        )
    if int(sae.dict_size) != int(index.dictionary_size):
        raise ValueError("SAE and sparse index dictionary sizes must match")


def _validate_query_embeddings(value: torch.Tensor) -> None:
    if not isinstance(value, torch.Tensor):
        raise TypeError("query_token_embeddings must be a torch.Tensor")
    if value.ndim != 2:
        raise ValueError(
            "query_token_embeddings must have shape [tokens, dimension]"
        )
    if value.shape[0] == 0 or value.shape[1] == 0:
        raise ValueError("query_token_embeddings cannot be empty")
    if not value.is_floating_point():
        raise TypeError(
            "query_token_embeddings must use a floating-point dtype"
        )
    if not bool(torch.isfinite(value).all()):
        raise ValueError("query_token_embeddings must be finite")


def _positive_budget(value: int, *, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


__all__ = [
    "QueryEncoder",
    "QueryAccessResult",
    "retrieve_candidates",
    "retrieve_candidates_prepared",
]
