"""Feature-budget pruning used before ReLI's sparse index lookup.

The default page and query budgets implement the supplementary retrieval
configuration: pages retain the strongest pooled features, and queries retain
features ranked by pooled weight times BM25 IDF.
"""

from __future__ import annotations

import numpy as np

from reli.representation.aggregation import SparseAccessVector


DEFAULT_PAGE_FEATURE_BUDGET = 1500
DEFAULT_QUERY_FEATURE_BUDGET = 70


def _validate_budget(budget: int) -> int:
    value = int(budget)
    if value <= 0:
        raise ValueError("feature budget must be positive")
    return value


def _select_by_score(
    vector: SparseAccessVector,
    scores: np.ndarray,
    budget: int,
) -> SparseAccessVector:
    width = _validate_budget(budget)
    scores = np.asarray(scores, dtype=np.float64)
    if scores.shape != vector.weights.shape:
        raise ValueError("scores must match the sparse vector shape")
    if not bool(np.isfinite(scores).all()):
        raise ValueError("pruning scores must be finite")
    if len(vector) <= width:
        return vector

    # Lexicographic ranking makes ties portable across NumPy versions.
    ranking = np.lexsort((vector.feature_ids, -scores))
    selected = ranking[:width]
    canonical_order = np.argsort(
        vector.feature_ids[selected],
        kind="stable",
    )
    selected = selected[canonical_order]
    return SparseAccessVector(
        feature_ids=vector.feature_ids[selected],
        weights=vector.weights[selected],
    )


def prune_page_features(
    page_vector: SparseAccessVector,
    budget: int = DEFAULT_PAGE_FEATURE_BUDGET,
) -> SparseAccessVector:
    """Keep the strongest pooled page features for the sparse index."""

    return _select_by_score(
        page_vector,
        page_vector.weights,
        budget,
    )


def prune_query_features(
    query_vector: SparseAccessVector,
    idf: np.ndarray,
    budget: int = DEFAULT_QUERY_FEATURE_BUDGET,
    *,
    idf_power: float = 1.0,
    active_mask: np.ndarray | None = None,
) -> SparseAccessVector:
    """Keep query features by ``weight * idf**idf_power`` before Stage 1.

    ``active_mask`` can exclude features without postings before the query
    budget is applied, matching the online inverted-index path.
    """

    idf = np.asarray(idf)
    if idf.ndim != 1 or idf.dtype.kind != "f":
        raise TypeError("idf must be a one-dimensional floating-point array")
    if not bool(np.isfinite(idf).all()) or bool(np.any(idf < 0)):
        raise ValueError("idf must contain finite nonnegative values")
    if query_vector.feature_ids.size:
        maximum = int(query_vector.feature_ids[-1])
        if maximum >= int(idf.shape[0]):
            raise ValueError("idf does not cover all query feature identifiers")
    power = float(idf_power)
    if not np.isfinite(power) or power < 0:
        raise ValueError("idf_power must be finite and nonnegative")

    vector = query_vector
    if active_mask is not None:
        active_mask = np.asarray(active_mask)
        if active_mask.ndim != 1 or active_mask.dtype.kind != "b":
            raise TypeError(
                "active_mask must be a one-dimensional boolean array"
            )
        if active_mask.shape != idf.shape:
            raise ValueError("active_mask must have the same shape as idf")
        keep = active_mask[vector.feature_ids]
        if not bool(np.any(keep)):
            return SparseAccessVector.empty()
        vector = SparseAccessVector(
            feature_ids=vector.feature_ids[keep],
            weights=vector.weights[keep],
        )

    scores = vector.weights.astype(np.float64) * np.power(
        idf[vector.feature_ids].astype(np.float64),
        power,
    )
    return _select_by_score(vector, scores, budget)


__all__ = [
    "DEFAULT_PAGE_FEATURE_BUDGET",
    "DEFAULT_QUERY_FEATURE_BUDGET",
    "prune_page_features",
    "prune_query_features",
]
