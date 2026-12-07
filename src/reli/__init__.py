"""Reconstructive Late Interaction for visual document retrieval."""

from .indexing import SparseAccessIndex
from .retrieval import (
    ReLIRetrievalConfig,
    ReLIRetrievalResult,
    ReLIRetriever,
    StoredDenseRetriever,
    UncompressedRetriever,
)
from .storage import RecoveryCodeStore

__version__ = "1.0.0"

__all__ = [
    "ReLIRetrievalConfig",
    "ReLIRetrievalResult",
    "ReLIRetriever",
    "RecoveryCodeStore",
    "SparseAccessIndex",
    "StoredDenseRetriever",
    "UncompressedRetriever",
    "__version__",
]
