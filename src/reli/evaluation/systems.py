"""Serving-system adapters used by the unified evaluation runner.

The adapters expose one query-time boundary: dense query-token embeddings in,
ranked page identifiers and scores out.  Artifact loading and construction are
deliberately kept outside :meth:`search` so latency measurements cover only
the serving path.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Protocol, Sequence

import torch

from reli.indexing.build import (
    MANIFEST_FILE as INDEX_MANIFEST_FILE,
    RECOVERY_DIRECTORY,
    RESOLVED_CONFIG_FILE,
    SPARSE_INDEX_DIRECTORY,
    STATUS_FILE as INDEX_STATUS_FILE,
    SUCCESS_FILE as INDEX_SUCCESS_FILE,
)
from reli.retrieval.baselines import (
    DenseRetrievalResult as SystemSearchResult,
    StoredDenseRetriever,
    UncompressedRetriever,
    prepare_query,
    validate_prepared_query,
)
from reli.retrieval.system import ReLIRetriever
from reli.sae.inference import SparseQueryEncoder
from reli.storage.dense import DensePageStore


class RetrievalSystem(Protocol):
    """Minimal interface consumed by the evaluation runner."""

    def prepare_query(
        self,
        query_token_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        """Normalize one query outside the formal latency window."""

    def search_prepared(
        self,
        query_token_embeddings: torch.Tensor,
        *,
        rank_limit: int | None = None,
    ) -> SystemSearchResult:
        """Search from normalized CPU FP32 query-token embeddings."""

    def search(
        self,
        query_token_embeddings: torch.Tensor,
        *,
        rank_limit: int | None = None,
    ) -> SystemSearchResult:
        """Return the final ranking for one precomputed dense query."""


class ReLISystem:
    """Evaluation adapter for the public two-stage :class:`ReLIRetriever`."""

    name = "reli"

    def __init__(self, retriever: ReLIRetriever) -> None:
        self.retriever = retriever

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
    ) -> SystemSearchResult:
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
    ) -> SystemSearchResult:
        validate_prepared_query(query_token_embeddings)
        result = self.retriever.search_prepared(
            query_token_embeddings,
            rank_limit=rank_limit,
        )
        return SystemSearchResult(
            ranked_page_ids=result.ranked_page_ids,
            ranked_scores=result.ranked_scores,
            candidate_page_ids=result.candidate_ids,
        )

    def close(self) -> None:
        self.retriever.close()


class StoredDenseSystem(StoredDenseRetriever):
    """Backward-compatible evaluation adapter for an in-memory ReLI object."""

    def __init__(
        self,
        retriever: ReLIRetriever,
        page_embeddings: DensePageStore,
        *,
        candidate_page_batch_size: int = 32,
    ) -> None:
        if not isinstance(retriever.sae, SparseQueryEncoder):
            sae = SparseQueryEncoder(
                retriever.sae.pre_bias.detach(),
                retriever.sae.encoder.weight.detach(),
                retriever.sae.encoder.bias.detach(),
            )
        else:
            sae = retriever.sae
        self.retriever = retriever
        super().__init__(
            sae=sae,
            index=retriever.index,
            config=retriever.config,
            page_embeddings=page_embeddings,
            candidate_page_batch_size=candidate_page_batch_size,
        )

    def close(self) -> None:
        self.retriever.close()
        super().close()


class UncompressedSystem(UncompressedRetriever):
    """Backward-compatible name used by the evaluation adapter layer."""


@dataclass(frozen=True, slots=True)
class StorageComponent:
    """One deduplicable file in a serialized serving footprint."""

    name: str
    serialized_bytes: int
    logical_bytes: int | None = None
    _dedup_identity: str = field(repr=False, compare=False, default="")

    def __post_init__(self) -> None:
        if not self._dedup_identity or not self.name:
            raise ValueError("storage component identity and name are required")
        if (
            not isinstance(self.serialized_bytes, int)
            or isinstance(self.serialized_bytes, bool)
            or self.serialized_bytes < 0
        ):
            raise ValueError("serialized_bytes must be nonnegative")
        if self.logical_bytes is not None and (
            not isinstance(self.logical_bytes, int)
            or isinstance(self.logical_bytes, bool)
            or self.logical_bytes < 0
        ):
            raise ValueError("logical_bytes must be nonnegative when present")

    def to_record(self) -> dict[str, int | str | None]:
        """Return the portable record written to evaluation artifacts."""

        return {
            "name": self.name,
            "serialized_bytes": self.serialized_bytes,
            "logical_bytes": self.logical_bytes,
        }


@dataclass(frozen=True, slots=True)
class StorageFootprint:
    """A deduplicated set of method-specific serving files."""

    components: tuple[StorageComponent, ...]

    @property
    def serialized_bytes(self) -> int:
        return sum(component.serialized_bytes for component in self.components)

    @property
    def logical_bytes(self) -> int:
        return sum(
            component.logical_bytes
            for component in self.components
            if component.logical_bytes is not None
        )

    def to_records(self) -> tuple[dict[str, int | str | None], ...]:
        """Return portable component records without host paths."""

        return tuple(component.to_record() for component in self.components)


def merge_storage_components(
    *groups: Iterable[StorageComponent],
) -> StorageFootprint:
    """Merge component groups without counting the same file twice."""

    unique: dict[str, StorageComponent] = {}
    for group in groups:
        for component in group:
            previous = unique.get(component._dedup_identity)
            if previous is not None:
                if (
                    previous.serialized_bytes != component.serialized_bytes
                    or previous.logical_bytes != component.logical_bytes
                ):
                    raise ValueError(
                        "duplicate storage component has inconsistent sizes"
                    )
                continue
            unique[component._dedup_identity] = component
    return StorageFootprint(tuple(unique.values()))


def uncompressed_storage_components(
    store: DensePageStore,
) -> tuple[StorageComponent, ...]:
    """Return corpus-side files for exhaustive dense MaxSim.

    Query embeddings and qrels are shared evaluation inputs and are excluded.
    Dense page payloads report both their logical FP16 tensor size and their
    actual serialized size.
    """

    root = Path(store.root)
    logical_payload_bytes = int(store.token_count) * int(store.input_dim) * 2
    components: list[StorageComponent] = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"dense page store contains a symlink: {path}")
        if not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        components.append(
            _file_component(
                path,
                name=f"dense_page_store/{relative}",
                logical_bytes=(
                    logical_payload_bytes
                    if relative == "embeddings.f16.bin"
                    else None
                ),
            )
        )
    return tuple(components)


def uncompressed_storage_footprint(
    store: DensePageStore,
) -> StorageFootprint:
    """Complete serialized serving footprint of the uncompressed baseline."""

    return merge_storage_components(uncompressed_storage_components(store))


def stored_dense_storage_components(
    store: DensePageStore,
    *,
    bundle_root: str | Path,
    sae_artifacts: Sequence[str | Path],
) -> tuple[StorageComponent, ...]:
    """Return Stored-Dense corpus and sparse-access serving files."""

    return stored_dense_storage_footprint(
        store,
        bundle_root=bundle_root,
        sae_artifacts=sae_artifacts,
    ).components


def stored_dense_storage_footprint(
    store: DensePageStore,
    *,
    bundle_root: str | Path,
    sae_artifacts: Sequence[str | Path],
) -> StorageFootprint:
    """Complete Stored-Dense serialized serving footprint."""

    if not sae_artifacts:
        raise ValueError(
            "Stored-Dense storage requires its minimal SAE access artifacts"
        )
    dense = uncompressed_storage_components(store)
    access = sparse_access_storage_components(bundle_root)
    sae = _artifact_components(
        sae_artifacts,
        name_prefix="shared_sae",
    )
    return merge_storage_components(dense, access, sae)


def sparse_access_storage_components(
    bundle_root: str | Path,
) -> tuple[StorageComponent, ...]:
    """Files required to serve sparse access without recovery codes."""

    root = Path(bundle_root)
    if not root.is_dir() or root.is_symlink():
        raise FileNotFoundError(
            f"sparse access bundle is invalid: {root}"
        )
    components = [
        _file_component(
            _regular_file(root / name),
            name=f"sparse_access/{name}",
        )
        for name in (
            INDEX_MANIFEST_FILE,
            INDEX_STATUS_FILE,
            RESOLVED_CONFIG_FILE,
            INDEX_SUCCESS_FILE,
        )
    ]
    components.extend(
        _tree_components(
            root / SPARSE_INDEX_DIRECTORY,
            name_prefix=f"sparse_access/{SPARSE_INDEX_DIRECTORY}",
        )
    )
    return tuple(components)


def reli_storage_components(
    *,
    bundle_root: str | Path,
    sae_artifacts: Sequence[str | Path],
) -> tuple[StorageComponent, ...]:
    """Return ReLI sparse-code, index, and shared-SAE serving files."""

    return reli_storage_footprint(
        bundle_root=bundle_root,
        sae_artifacts=sae_artifacts,
    ).components


def reli_storage_footprint(
    *,
    bundle_root: str | Path,
    sae_artifacts: Sequence[str | Path],
) -> StorageFootprint:
    """Complete ReLI serialized serving footprint."""

    if not sae_artifacts:
        raise ValueError(
            "ReLI storage requires its minimal SAE serving artifacts"
        )
    root = Path(bundle_root)
    if not root.is_dir() or root.is_symlink():
        raise FileNotFoundError(
            f"ReLI serving bundle is invalid: {root}"
        )
    bundle_components = [
        _file_component(
            _regular_file(root / name),
            name=f"reli_serving_bundle/{name}",
        )
        for name in (
            INDEX_MANIFEST_FILE,
            INDEX_STATUS_FILE,
            RESOLVED_CONFIG_FILE,
            INDEX_SUCCESS_FILE,
        )
    ]
    for directory in (SPARSE_INDEX_DIRECTORY, RECOVERY_DIRECTORY):
        bundle_components.extend(
            _tree_components(
                root / directory,
                name_prefix=f"reli_serving_bundle/{directory}",
            )
        )
    bundle = tuple(bundle_components)
    sae = _artifact_components(
        sae_artifacts,
        name_prefix="shared_sae",
    )
    return merge_storage_components(bundle, sae)


def _artifact_components(
    paths: Sequence[str | Path],
    *,
    name_prefix: str,
) -> tuple[StorageComponent, ...]:
    components: list[StorageComponent] = []
    for index, raw_path in enumerate(paths):
        path = Path(raw_path)
        prefix = f"{name_prefix}/{index:02d}"
        if path.is_dir():
            components.extend(_tree_components(path, name_prefix=prefix))
        else:
            components.append(
                _file_component(_regular_file(path), name=prefix)
            )
    return tuple(components)


def _tree_components(
    root: Path,
    *,
    name_prefix: str,
) -> tuple[StorageComponent, ...]:
    if not root.is_dir() or root.is_symlink():
        raise FileNotFoundError(f"storage artifact directory is invalid: {root}")
    components: list[StorageComponent] = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"storage artifact contains a symlink: {path}")
        if path.is_file():
            relative = path.relative_to(root).as_posix()
            components.append(
                _file_component(
                    path,
                    name=f"{name_prefix}/{relative}",
                )
            )
    return tuple(components)


def _regular_file(path: Path) -> Path:
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError(f"storage component is not a regular file: {path}")
    return path


def _file_component(
    path: Path,
    *,
    name: str,
    logical_bytes: int | None = None,
) -> StorageComponent:
    resolved = path.resolve()
    return StorageComponent(
        name=name,
        serialized_bytes=resolved.stat().st_size,
        logical_bytes=logical_bytes,
        _dedup_identity=resolved.as_posix(),
    )


__all__ = [
    "RetrievalSystem",
    "StoredDenseRetriever",
    "StorageComponent",
    "StorageFootprint",
    "SystemSearchResult",
    "UncompressedRetriever",
    "merge_storage_components",
    "prepare_query",
    "reli_storage_components",
    "reli_storage_footprint",
    "sparse_access_storage_components",
    "stored_dense_storage_components",
    "stored_dense_storage_footprint",
    "uncompressed_storage_components",
    "uncompressed_storage_footprint",
]
