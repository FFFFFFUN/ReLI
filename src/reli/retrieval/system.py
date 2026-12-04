"""Public two-stage ReLI retriever."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Mapping

import torch

from reli.indexing.bm25 import CsrBm25Index, SparseSearchStats
from reli.indexing.bundle import load_index_bundle
from reli.sae.checkpoint import load_sae_checkpoint
from reli.sae.inference import SparseQueryEncoder
from reli.sae.model import TopKSparseAutoencoder
from reli.storage.recovery import PackedRecoveryCodeStore
from reli.storage.sae import load_sae_serving_artifact

from .access import (
    QueryEncoder,
    retrieve_candidates,
    retrieve_candidates_prepared,
)
from .reconstruction import ReconstructionBackend
from .reranking import streaming_rerank


@dataclass(frozen=True, slots=True)
class ReLIRetrievalConfig:
    """Scientific budgets and bounded-memory serving controls."""

    access_budget: int
    recovery_budget: int
    candidate_budget: int = 100
    query_feature_budget: int = 70
    candidate_page_batch_size: int = 32
    reconstruction_chunk_tokens: int = 8192
    reconstruction_backend: ReconstructionBackend = "auto"

    def __post_init__(self) -> None:
        for field in (
            "access_budget",
            "recovery_budget",
            "candidate_budget",
            "query_feature_budget",
            "candidate_page_batch_size",
            "reconstruction_chunk_tokens",
        ):
            value = getattr(self, field)
            if (
                not isinstance(value, int)
                or isinstance(value, bool)
                or value <= 0
            ):
                raise ValueError(f"{field} must be a positive integer")
        if self.reconstruction_backend not in {"torch", "triton", "auto"}:
            raise ValueError("unsupported reconstruction_backend")


@dataclass(frozen=True, slots=True)
class ReLIRetrievalResult:
    """Sparse candidates and their final reconstructed MaxSim ranking."""

    candidate_ids: tuple[str, ...]
    candidate_scores: tuple[float, ...]
    ranked_page_ids: tuple[str, ...]
    ranked_scores: tuple[float, ...]
    sparse_search_stats: SparseSearchStats
    reconstruction_backend: Literal["torch", "triton"]

    @property
    def candidate_page_ids(self) -> tuple[str, ...]:
        """Candidate IDs under the shared public result naming."""

        return self.candidate_ids


class ReLIRetriever:
    """Retrieve sparsely and rerank reconstructed shortlisted pages.

    The original dense query-token embeddings are retained for final MaxSim.
    Full-corpus state consists of the page-level sparse index and packed
    token-level recovery codes.
    """

    def __init__(
        self,
        *,
        sae: QueryEncoder,
        index: CsrBm25Index,
        recovery_store: PackedRecoveryCodeStore,
        config: ReLIRetrievalConfig,
        decoder_atoms: torch.Tensor | None = None,
        decoder_pre_bias: torch.Tensor | None = None,
    ) -> None:
        if not isinstance(sae, (TopKSparseAutoencoder, SparseQueryEncoder)):
            raise TypeError(
                "sae must be a TopKSparseAutoencoder or SparseQueryEncoder"
            )
        if not isinstance(index, CsrBm25Index):
            raise TypeError("index must be a CsrBm25Index")
        if not isinstance(recovery_store, PackedRecoveryCodeStore):
            raise TypeError(
                "recovery_store must be a PackedRecoveryCodeStore"
            )
        if not isinstance(config, ReLIRetrievalConfig):
            raise TypeError("config must be a ReLIRetrievalConfig")
        if (
            sae.dict_size != index.dictionary_size
            or sae.dict_size != recovery_store.dictionary_size
        ):
            raise ValueError("SAE, sparse index, and recovery store disagree")
        if sae.input_dim != recovery_store.input_dim:
            raise ValueError("SAE and recovery-store dimensions disagree")
        if tuple(index.document_ids) != tuple(recovery_store.page_ids):
            raise ValueError(
                "sparse index and recovery store use different page order"
            )
        if max(config.access_budget, config.recovery_budget) > sae.dict_size:
            raise ValueError("retrieval budgets exceed the SAE dictionary")
        if config.recovery_budget != recovery_store.recovery_k:
            raise ValueError(
                "recovery_budget must match the packed recovery store"
            )
        recovery_metadata = recovery_store.manifest.get("metadata")
        if isinstance(recovery_metadata, dict):
            stored_access_budget = recovery_metadata.get("access_budget")
            if (
                stored_access_budget is not None
                and int(stored_access_budget) != config.access_budget
            ):
                raise ValueError(
                    "access_budget does not match the serving artifacts"
                )

        model_device = _encoder_device(sae)
        if sae.pre_bias.device != model_device:
            raise ValueError("SAE encoder and pre-bias must share a device")
        if decoder_atoms is None:
            if not isinstance(sae, TopKSparseAutoencoder):
                raise ValueError(
                    "decoder tensors are required with SparseQueryEncoder"
                )
            decoder_atoms = (
                sae.decoder.weight.detach()
                .T.to(device=model_device, dtype=torch.float16)
                .contiguous()
            )
        if decoder_pre_bias is None:
            decoder_pre_bias = sae.pre_bias.detach().to(
                device=decoder_atoms.device,
                dtype=torch.float16,
            )
        expected_decoder_shape = (sae.dict_size, sae.input_dim)
        if (
            decoder_atoms.shape != expected_decoder_shape
            or decoder_atoms.dtype != torch.float16
            or not decoder_atoms.is_contiguous()
        ):
            raise ValueError(
                "decoder_atoms must be contiguous FP16 "
                f"{expected_decoder_shape}"
            )
        if (
            decoder_pre_bias.shape != (sae.input_dim,)
            or decoder_pre_bias.dtype != torch.float16
            or decoder_pre_bias.device != decoder_atoms.device
        ):
            raise ValueError(
                "decoder_pre_bias must be FP16 on the decoder device"
            )

        self.sae = sae.eval()
        self.index = index
        self.recovery_store = recovery_store
        self.config = config
        self.decoder_atoms = decoder_atoms
        self.decoder_pre_bias = decoder_pre_bias

    @classmethod
    def from_bundle(
        cls,
        bundle_root: str | Path,
        checkpoint: str | Path,
        config: ReLIRetrievalConfig,
        device: str | torch.device | None = None,
    ) -> "ReLIRetriever":
        """Load a checkpoint and its complete, identity-bound index bundle."""

        if not isinstance(config, ReLIRetrievalConfig):
            raise TypeError("config must be a ReLIRetrievalConfig")
        resolved_device = torch.device(
            device
            if device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        bundle = load_index_bundle(
            bundle_root,
            checkpoint=checkpoint,
        )
        try:
            if (
                config.access_budget != bundle.config.access_budget
                or config.recovery_budget
                != bundle.config.recovery_budget
            ):
                raise ValueError(
                    "retrieval budgets do not match the index bundle"
                )
            sae = _load_inference_sae(
                checkpoint,
                device=resolved_device,
                expected_backbone=bundle.config.backbone,
            )
            return cls(
                sae=sae,
                index=bundle.index,
                recovery_store=bundle.recovery_store,
                config=config,
            )
        except BaseException:
            bundle.close()
            raise

    @classmethod
    def from_serving_artifacts(
        cls,
        bundle_root: str | Path,
        sae_serving_root: str | Path,
        config: ReLIRetrievalConfig,
        device: str | torch.device | None = None,
    ) -> "ReLIRetriever":
        """Load ReLI from its minimal, identity-bound serving artifacts."""

        if not isinstance(config, ReLIRetrievalConfig):
            raise TypeError("config must be a ReLIRetrievalConfig")
        resolved_device = torch.device(
            device
            if device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        bundle = load_index_bundle(bundle_root)
        try:
            if (
                config.access_budget != bundle.config.access_budget
                or config.recovery_budget
                != bundle.config.recovery_budget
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
                expected_role="reli",
            )
            if (
                artifact.input_dim != bundle.recovery_store.input_dim
                or artifact.dictionary_size
                != bundle.recovery_store.dictionary_size
            ):
                raise ValueError(
                    "SAE serving artifact and index bundle disagree"
                )
            encoder = SparseQueryEncoder.from_serving_artifact(
                artifact,
                device=resolved_device,
            )
            if (
                artifact.decoder_atoms is None
                or artifact.decoder_pre_bias is None
            ):
                raise ValueError(
                    "ReLI serving artifact lacks decoder tensors"
                )
            return cls(
                sae=encoder,
                index=bundle.index,
                recovery_store=bundle.recovery_store,
                config=config,
                decoder_atoms=artifact.decoder_atoms.to(
                    device=resolved_device,
                    dtype=torch.float16,
                ).contiguous(),
                decoder_pre_bias=artifact.decoder_pre_bias.to(
                    device=resolved_device,
                    dtype=torch.float16,
                ).contiguous(),
            )
        except BaseException:
            bundle.close()
            raise

    @torch.inference_mode()
    def search(
        self,
        query_token_embeddings: torch.Tensor,
        *,
        rank_limit: int | None = None,
    ) -> ReLIRetrievalResult:
        """Return reconstructed MaxSim rankings for one dense query."""

        return self._search(
            query_token_embeddings,
            rank_limit=rank_limit,
            query_is_prepared=False,
        )

    @torch.inference_mode()
    def search_prepared(
        self,
        normalized_query_embeddings: torch.Tensor,
        *,
        rank_limit: int | None = None,
    ) -> ReLIRetrievalResult:
        """Search from host-side FP32 query tokens normalized before timing."""

        return self._search(
            normalized_query_embeddings,
            rank_limit=rank_limit,
            query_is_prepared=True,
        )

    def _search(
        self,
        query_token_embeddings: torch.Tensor,
        *,
        rank_limit: int | None,
        query_is_prepared: bool,
    ) -> ReLIRetrievalResult:
        if rank_limit is not None and (
            not isinstance(rank_limit, int)
            or isinstance(rank_limit, bool)
            or rank_limit <= 0
        ):
            raise ValueError("rank_limit must be a positive integer")
        access_function = (
            retrieve_candidates_prepared
            if query_is_prepared
            else retrieve_candidates
        )
        access = access_function(
            query_token_embeddings,
            sae=self.sae,
            index=self.index,
            access_budget=self.config.access_budget,
            candidate_budget=self.config.candidate_budget,
            query_feature_budget=self.config.query_feature_budget,
        )
        reranked = streaming_rerank(
            access.normalized_query_embeddings,
            access.candidates.candidate_ids,
            self.recovery_store,
            self.decoder_atoms,
            self.decoder_pre_bias,
            candidate_page_batch_size=(
                self.config.candidate_page_batch_size
            ),
            chunk_tokens=self.config.reconstruction_chunk_tokens,
            backend=self.config.reconstruction_backend,
            rank_limit=rank_limit,
        )
        return ReLIRetrievalResult(
            candidate_ids=access.candidates.candidate_ids,
            candidate_scores=access.candidates.scores,
            ranked_page_ids=reranked.ranked_ids,
            ranked_scores=tuple(
                float(value) for value in reranked.ranked_scores.tolist()
            ),
            sparse_search_stats=access.candidates.stats,
            reconstruction_backend=reranked.backend,
        )

    def close(self) -> None:
        self.recovery_store.close()

    def __enter__(self) -> "ReLIRetriever":
        return self

    def __exit__(self, *unused: object) -> None:
        self.close()


def _load_inference_sae(
    checkpoint: str | Path,
    *,
    device: torch.device,
    expected_backbone: str | None = None,
) -> TopKSparseAutoencoder:
    payload = load_sae_checkpoint(checkpoint, map_location="cpu")
    if expected_backbone is not None:
        args = payload.get("args")
        training_config = (
            args.get("config")
            if isinstance(args, Mapping)
            else None
        )
        if (
            not isinstance(training_config, Mapping)
            or training_config.get("backbone")
            != expected_backbone
        ):
            raise ValueError(
                "SAE checkpoint backbone does not match the index bundle"
            )
    model_config = dict(payload["model_config"])
    architecture = model_config.pop("architecture", "topk_sae")
    if architecture != "topk_sae":
        raise ValueError(f"unsupported SAE architecture: {architecture!r}")
    model = TopKSparseAutoencoder(**model_config)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.to(device=device, dtype=torch.float32)
    return model.eval()


def _encoder_device(sae: QueryEncoder) -> torch.device:
    if isinstance(sae, TopKSparseAutoencoder):
        return sae.encoder.weight.device
    return sae.encoder_weight.device


__all__ = [
    "ReLIRetrievalConfig",
    "ReLIRetrievalResult",
    "ReLIRetriever",
]
