"""SPLADE-style pooling for ReLI's sparse candidate-access stage.

Page and query token codes are pooled with the elementwise sum-log rule in
Eq. (4), producing the sparse vectors consumed by the inverted index.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from reli.representation.codes import SparseTokenCodes


@dataclass(frozen=True, slots=True)
class SparseAccessVector:
    """A canonical sparse vector sorted by ascending feature identifier."""

    feature_ids: np.ndarray
    weights: np.ndarray

    def __post_init__(self) -> None:
        feature_ids = np.asarray(self.feature_ids)
        weights = np.asarray(self.weights)
        if feature_ids.ndim != 1 or weights.ndim != 1:
            raise ValueError("feature_ids and weights must be one-dimensional")
        if feature_ids.shape != weights.shape:
            raise ValueError("feature_ids and weights must have the same shape")
        if feature_ids.dtype.kind not in {"i", "u"}:
            raise TypeError("feature_ids must use an integer dtype")
        if weights.dtype.kind != "f":
            raise TypeError("weights must use a floating-point dtype")
        if feature_ids.size:
            if int(feature_ids[0]) < 0:
                raise ValueError("feature_ids must be nonnegative")
            if not bool(np.all(feature_ids[1:] > feature_ids[:-1])):
                raise ValueError(
                    "feature_ids must be unique and strictly increasing"
                )
        if not bool(np.isfinite(weights).all()):
            raise ValueError("weights must be finite")
        if bool(np.any(weights <= 0)):
            raise ValueError("weights must be strictly positive")

        object.__setattr__(
            self,
            "feature_ids",
            feature_ids.astype(np.int32, copy=False),
        )
        object.__setattr__(
            self,
            "weights",
            weights.astype(np.float32, copy=False),
        )

    def __len__(self) -> int:
        return int(self.feature_ids.shape[0])

    def as_mapping(self) -> dict[int, float]:
        return {
            int(feature_id): float(weight)
            for feature_id, weight in zip(
                self.feature_ids.tolist(),
                self.weights.tolist(),
            )
        }

    @classmethod
    def empty(cls) -> "SparseAccessVector":
        return cls(
            feature_ids=np.empty(0, dtype=np.int32),
            weights=np.empty(0, dtype=np.float32),
        )

    @classmethod
    def from_mapping(
        cls,
        values: Mapping[int, float],
    ) -> "SparseAccessVector":
        items = sorted(
            (
                (int(feature_id), float(weight))
                for feature_id, weight in values.items()
                if float(weight) > 0
            ),
            key=lambda item: item[0],
        )
        if not items:
            return cls.empty()
        return cls(
            feature_ids=np.asarray(
                [feature_id for feature_id, _ in items],
                dtype=np.int32,
            ),
            weights=np.asarray(
                [weight for _, weight in items],
                dtype=np.float32,
            ),
        )


def _splade_sum_log1p(codes: SparseTokenCodes) -> SparseAccessVector:
    """Compute the feature-wise sum-log pooling in Eq. (4)."""

    feature_ids = (
        codes.indices.detach().cpu().numpy().reshape(-1).astype(
            np.int64,
            copy=False,
        )
    )
    values = (
        codes.values.detach().cpu().numpy().reshape(-1).astype(
            np.float32,
            copy=False,
        )
    )
    active = values > 0.0
    if not bool(np.any(active)):
        return SparseAccessVector.empty()

    feature_ids = feature_ids[active]
    values = values[active]
    order = np.argsort(feature_ids, kind="stable")
    sorted_ids = feature_ids[order]
    sorted_values = values[order]
    unique_ids, starts = np.unique(sorted_ids, return_index=True)
    pooled = np.add.reduceat(np.log1p(sorted_values), starts)

    positive = pooled > 0.0
    return SparseAccessVector(
        feature_ids=unique_ids[positive].astype(np.int32, copy=False),
        weights=pooled[positive].astype(np.float32, copy=False),
    )


def aggregate_page_access_codes(
    access_codes: SparseTokenCodes,
) -> SparseAccessVector:
    """Pool page-token access codes into ``a_p`` from Eq. (4)."""

    return _splade_sum_log1p(access_codes)


def aggregate_query_access_codes(
    access_codes: SparseTokenCodes,
) -> SparseAccessVector:
    """Pool query-token access codes into ``a_Q`` from Eq. (4)."""

    return _splade_sum_log1p(access_codes)


__all__ = [
    "SparseAccessVector",
    "aggregate_page_access_codes",
    "aggregate_query_access_codes",
]
