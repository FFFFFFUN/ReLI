"""Public uncompressed and Stored-Dense retrieval controls."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence

import torch

from reli.indexing.bm25 import CsrBm25Index
from reli.indexing.bundle import load_sparse_access_bundle
from reli.sae.inference import SparseQueryEncoder
from reli.storage.dense import DensePageStore
from reli.storage.sae import load_sae_serving_artifact

from .access import retrieve_candidates_prepared
from .maxsim import maxsim_scores, stable_rank
from .system import ReLIRetrievalConfig


@dataclass(frozen=True, slots=True)
class DenseRetrievalResult:
    """Final ranking and optional sparse shortlist for one query."""

    ranked_page_ids: tuple[str, ...]
    ranked_scores: tuple[float, ...]
    candidate_page_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if len(self.ranked_page_ids) != len(self.ranked_scores):
            raise ValueError(
                "ranked_page_ids and ranked_scores must have equal length"
            )
        if len(set(self.ranked_page_ids)) != len(self.ranked_page_ids):
            raise ValueError("ranked_page_ids must be unique")
        if any(
            not isinstance(page_id, str) or not page_id
            for page_id in self.ranked_page_ids
        ):
            raise ValueError("ranked_page_ids must be nonempty strings")
        if len(set(self.candidate_page_ids)) != len(self.candidate_page_ids):
            raise ValueError("candidate_page_ids must be unique")
        if any(
            not isinstance(page_id, str) or not page_id
            for page_id in self.candidate_page_ids
        ):
            raise ValueError("candidate_page_ids must be nonempty strings")
        if not bool(
            torch.isfinite(
                torch.tensor(self.ranked_scores, dtype=torch.float64)
            ).all()
        ):
            raise ValueError("ranked_scores must be finite")


class _PageEmbeddingReader(Protocol):
    page_ids: Sequence[str]

    def load_pages(
        self,
        page_ids: Sequence[str],
    ) -> tuple[torch.Tensor, ...]:
        """Load normalized page-token embeddings in request order."""


class StoredDenseRetriever:
    """Sparse candidate access followed by original-dense MaxSim reranking."""

    name = "stored_dense"

    def __init__(
        self,
        *,
        sae: SparseQueryEncoder,
        index: CsrBm25Index,
        config: ReLIRetrievalConfig,
        page_embeddings: DensePageStore,
        candidate_page_batch_size: int = 32,
    ) -> None:
        if not isinstance(sae, SparseQueryEncoder):
            raise TypeError("sae must be a SparseQueryEncoder")
        if not isinstance(index, CsrBm25Index):
            raise TypeError("index must be a CsrBm25Index")
        if not isinstance(config, ReLIRetrievalConfig):
            raise TypeError("config must be a ReLIRetrievalConfig")
        if sae.dict_size != index.dictionary_size:
            raise ValueError("SAE and sparse index dictionary sizes disagree")
        if tuple(index.document_ids) != tuple(page_embeddings.page_ids):
            raise ValueError(
                "sparse index and dense page store must use the same page order"
            )
        self.sae = sae
        self.index = index
        self.config = config
        self.page_embeddings = page_embeddings
        self.candidate_page_batch_size = _positive_batch_size(
            candidate_page_batch_size
        )

    @classmethod
    def from_serving_artifacts(
        cls,
        bundle_root: str | Path,
        sae_serving_root: str | Path,
        page_embeddings: DensePageStore,
        config: ReLIRetrievalConfig,
        device: str | torch.device | None = None,
    ) -> "StoredDenseRetriever":
        """Load only the access encoder, sparse index, and dense page store."""

        resolved_device = torch.device(
            device
            if device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        bundle = load_sparse_access_bundle(bundle_root)
        if (
            config.access_budget != bundle.config.access_budget
            or config.recovery_budget != bundle.config.recovery_budget
        ):
            raise ValueError(
                "retrieval budgets do not match the index bundle"
            )
        artifact = load_sae_serving_artifact(
            sae_serving_root,
            expected_checkpoint_sha256=str(
                bundle.manifest["checkpoint_sha256"]
            ),
            expected_backbone=bundle.config.backbone,
            expected_role="access",
        )
        if (
            artifact.input_dim != page_embeddings.input_dim
            or artifact.dictionary_size != bundle.index.dictionary_size
        ):
            raise ValueError(
                "access SAE, sparse index, and dense page store disagree"
            )
        if (
            page_embeddings.source_embedding_semantic_hash
            != bundle.manifest["source_embedding_hash"]
        ):
            raise ValueError(
                "dense page store does not match the sparse access corpus"
            )
        encoder = SparseQueryEncoder.from_serving_artifact(
            artifact,
            device=resolved_device,
        )
        return cls(
            sae=encoder,
            index=bundle.index,
            config=config,
            page_embeddings=page_embeddings,
            candidate_page_batch_size=config.candidate_page_batch_size,
        )

    def prepare_query(
        self,
        query_token_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        return prepare_query(query_token_embeddings)

    @torch.inference_mode()
    def search(
        self,
        query_token_embeddings: torch.Tensor,
        *,
        rank_limit: int | None = None,
    ) -> DenseRetrievalResult:
        return self.search_prepared(
            self.prepare_query(query_token_embeddings),
            rank_limit=rank_limit,
        )

    @torch.inference_mode()
    def search_prepared(
        self,
        query_token_embeddings: torch.Tensor,
        *,
        rank_limit: int | None = None,
    ) -> DenseRetrievalResult:
        _validate_rank_limit(rank_limit)
        validate_prepared_query(query_token_embeddings)
        access = retrieve_candidates_prepared(
            query_token_embeddings,
            sae=self.sae,
            index=self.index,
            access_budget=self.config.access_budget,
            candidate_budget=self.config.candidate_budget,
            query_feature_budget=self.config.query_feature_budget,
        )
        ranked_ids, ranked_scores = _rank_dense_pages(
            access.normalized_query_embeddings,
            access.candidates.candidate_ids,
            self.page_embeddings,
            page_batch_size=self.candidate_page_batch_size,
            rank_limit=rank_limit,
        )
        return DenseRetrievalResult(
            ranked_page_ids=ranked_ids,
            ranked_scores=tuple(
                float(score) for score in ranked_scores.cpu().tolist()
            ),
            candidate_page_ids=access.candidates.candidate_ids,
        )

    def close(self) -> None:
        close = getattr(self.page_embeddings, "close", None)
        if callable(close):
            close()


class UncompressedRetriever:
    """Exhaustive dense MaxSim over a memory-mapped FP16 corpus."""

    name = "uncompressed"

    def __init__(
        self,
        page_embeddings: DensePageStore,
        *,
        page_batch_size: int = 32,
        device: str | torch.device | None = None,
    ) -> None:
        self.page_embeddings = page_embeddings
        self.page_batch_size = _positive_batch_size(page_batch_size)
        self.device = torch.device(device) if device is not None else None
        page_ids = tuple(str(page_id) for page_id in page_embeddings.page_ids)
        if not page_ids or any(not page_id for page_id in page_ids):
            raise ValueError("dense page store must contain nonempty page IDs")
        if len(set(page_ids)) != len(page_ids):
            raise ValueError("dense page store contains duplicate page IDs")
        self.page_ids = page_ids

    def prepare_query(
        self,
        query_token_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        return prepare_query(query_token_embeddings)

    @torch.inference_mode()
    def search(
        self,
        query_token_embeddings: torch.Tensor,
        *,
        rank_limit: int | None = None,
    ) -> DenseRetrievalResult:
        return self.search_prepared(
            self.prepare_query(query_token_embeddings),
            rank_limit=rank_limit,
        )

    @torch.inference_mode()
    def search_prepared(
        self,
        query_token_embeddings: torch.Tensor,
        *,
        rank_limit: int | None = None,
    ) -> DenseRetrievalResult:
        _validate_rank_limit(rank_limit)
        validate_prepared_query(query_token_embeddings)
        query = query_token_embeddings.to(
            device=(
                query_token_embeddings.device
                if self.device is None
                else self.device
            ),
            dtype=torch.float32,
        )
        ranked_ids, ranked_scores = _rank_dense_pages(
            query,
            self.page_ids,
            self.page_embeddings,
            page_batch_size=self.page_batch_size,
            rank_limit=rank_limit,
        )
        return DenseRetrievalResult(
            ranked_page_ids=ranked_ids,
            ranked_scores=tuple(
                float(score) for score in ranked_scores.cpu().tolist()
            ),
        )

    def close(self) -> None:
        close = getattr(self.page_embeddings, "close", None)
        if callable(close):
            close()


def prepare_query(query: torch.Tensor) -> torch.Tensor:
    """Return L2-normalized contiguous CPU FP32 query tokens."""

    if not isinstance(query, torch.Tensor):
        raise TypeError("query_token_embeddings must be a torch.Tensor")
    if query.ndim != 2 or query.shape[0] == 0 or query.shape[1] == 0:
        raise ValueError(
            "query_token_embeddings must have shape [tokens, dimension]"
        )
    if not query.is_floating_point():
        raise TypeError("query_token_embeddings must be floating point")
    if not bool(torch.isfinite(query).all()):
        raise ValueError("query_token_embeddings must be finite")
    host_query = query.to(device="cpu", dtype=torch.float32).contiguous()
    norms = torch.linalg.vector_norm(
        host_query,
        ord=2,
        dim=-1,
        keepdim=True,
    )
    if bool(torch.any(norms <= 0)):
        raise ValueError("query token embeddings must have nonzero norms")
    return (host_query / norms).contiguous()


def validate_prepared_query(query: torch.Tensor) -> None:
    """Validate the normalized host query accepted by timed search paths."""

    if (
        not isinstance(query, torch.Tensor)
        or query.ndim != 2
        or query.shape[0] == 0
        or query.shape[1] == 0
        or query.device.type != "cpu"
        or query.dtype != torch.float32
        or not query.is_contiguous()
    ):
        raise ValueError(
            "prepared queries must be contiguous CPU FP32 "
            "[tokens, dimension] tensors"
        )


def _rank_dense_pages(
    normalized_query: torch.Tensor,
    page_ids: Sequence[str],
    reader: _PageEmbeddingReader,
    *,
    page_batch_size: int,
    rank_limit: int | None,
) -> tuple[tuple[str, ...], torch.Tensor]:
    all_ids: list[str] = []
    score_batches: list[torch.Tensor] = []
    for start in range(0, len(page_ids), page_batch_size):
        batch_ids = tuple(page_ids[start : start + page_batch_size])
        pages = [
            _prepare_normalized_page(
                page,
                device=normalized_query.device,
                expected_dim=int(normalized_query.shape[1]),
            )
            for page in reader.load_pages(batch_ids)
        ]
        if len(pages) != len(batch_ids):
            raise ValueError(
                "dense page store returned the wrong number of pages"
            )
        scores = maxsim_scores(normalized_query, pages)
        all_ids.extend(batch_ids)
        score_batches.append(scores.cpu())
    all_scores = (
        torch.cat(score_batches)
        if score_batches
        else torch.empty(0, dtype=torch.float32)
    )
    return stable_rank(all_ids, all_scores, limit=rank_limit)


def _prepare_normalized_page(
    page: torch.Tensor,
    *,
    device: torch.device,
    expected_dim: int,
) -> torch.Tensor:
    if not isinstance(page, torch.Tensor):
        raise TypeError("page embeddings must be torch tensors")
    if page.ndim != 2 or page.shape[0] == 0 or page.shape[1] == 0:
        raise ValueError(
            "page embeddings must have shape [tokens, dimension]"
        )
    if not page.is_floating_point():
        raise TypeError("page embeddings must be floating point")
    if page.shape[1] != expected_dim:
        raise ValueError("query and page embedding dimensions must match")
    return page.to(device=device, dtype=torch.float16)


def _positive_batch_size(value: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError("page batch size must be a positive integer")
    return int(value)


def _validate_rank_limit(value: int | None) -> None:
    if value is not None and (
        not isinstance(value, int)
        or isinstance(value, bool)
        or value <= 0
    ):
        raise ValueError("rank_limit must be a positive integer")


__all__ = [
    "DenseRetrievalResult",
    "StoredDenseRetriever",
    "UncompressedRetriever",
    "prepare_query",
    "validate_prepared_query",
]
