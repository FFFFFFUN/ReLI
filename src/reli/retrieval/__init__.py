"""Candidate retrieval, reconstruction, and MaxSim scoring."""

from .access import QueryAccessResult, retrieve_candidates
from .baselines import (
    DenseRetrievalResult,
    StoredDenseRetriever,
    UncompressedRetriever,
)
from .maxsim import (
    maxsim_score,
    maxsim_scores,
    maxsim_scores_padded,
    stable_rank,
)
from .reconstruction import (
    ReconstructedPages,
    decode_packed_tokens,
    reconstruct_shortlisted_pages,
    triton_is_available,
)
from .reranking import StreamingRerankResult, streaming_rerank
from .system import (
    ReLIRetrievalConfig,
    ReLIRetrievalResult,
    ReLIRetriever,
)

__all__ = [
    "QueryAccessResult",
    "DenseRetrievalResult",
    "ReLIRetrievalConfig",
    "ReLIRetrievalResult",
    "ReLIRetriever",
    "ReconstructedPages",
    "StreamingRerankResult",
    "StoredDenseRetriever",
    "UncompressedRetriever",
    "decode_packed_tokens",
    "maxsim_score",
    "maxsim_scores",
    "maxsim_scores_padded",
    "reconstruct_shortlisted_pages",
    "retrieve_candidates",
    "stable_rank",
    "streaming_rerank",
    "triton_is_available",
]
