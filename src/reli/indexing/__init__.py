"""Sparse access indices and recovery-code storage."""

from .artifact import (
    SPARSE_INDEX_SCHEMA,
    SparseIndexConfig,
    SparseIndexManifest,
    build_sparse_index,
    load_sparse_index,
)
from .bm25 import (
    CsrBm25Index,
    SparseSearchConfig,
    SparseSearchResult,
    SparseSearchStats,
)
from .build import (
    INDEX_BUNDLE_SCHEMA,
    IndexBuildResult,
    build_index_bundle,
)
from .bundle import (
    LoadedIndexBundle,
    LoadedSparseAccessBundle,
    load_index_bundle,
    load_sparse_access_bundle,
)
from .config import (
    BUILD_INDEX_SCHEMA,
    BuildIndexConfig,
    load_build_index_config,
)

SparseAccessIndex = CsrBm25Index

__all__ = [
    "BUILD_INDEX_SCHEMA",
    "INDEX_BUNDLE_SCHEMA",
    "SPARSE_INDEX_SCHEMA",
    "BuildIndexConfig",
    "CsrBm25Index",
    "IndexBuildResult",
    "LoadedIndexBundle",
    "LoadedSparseAccessBundle",
    "SparseAccessIndex",
    "SparseIndexConfig",
    "SparseIndexManifest",
    "SparseSearchConfig",
    "SparseSearchResult",
    "SparseSearchStats",
    "build_index_bundle",
    "build_sparse_index",
    "load_build_index_config",
    "load_index_bundle",
    "load_sparse_access_bundle",
    "load_sparse_index",
]
