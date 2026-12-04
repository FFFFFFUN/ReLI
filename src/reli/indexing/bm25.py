"""Portable CSR/BM25 retrieval for ReLI's sparse candidate-access stage.

The index consumes page-level sparse feature weights.  It stores one posting
list per SAE feature and returns the top-``M`` candidate set in Eq. (5). Its
weighted BM25 score follows the expanded formulation in the supplementary
retrieval configuration. Document identifiers remain external strings;
integer row positions are an implementation detail of the CSR arrays.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np


@dataclass(frozen=True, slots=True)
class SparseSearchConfig:
    """Query-time controls for sparse candidate retrieval.

    The defaults are the settings used by ReLI: at most 70 pooled query
    features, weighted by their BM25 IDF, with no posting-list budget.
    """

    query_top_m: int | None = 70
    query_prune_score: str = "weight_idf_power"
    query_idf_power: float = 1.0
    posting_budget: int | None = None
    query_min_idf_percentile: float = 0.0
    min_idf: float = 0.0
    max_df_ratio: float = 1.0
    max_posting_len: int | None = None

    def __post_init__(self) -> None:
        if self.query_top_m is not None and self.query_top_m <= 0:
            raise ValueError("query_top_m must be positive or None")
        if self.posting_budget is not None and self.posting_budget <= 0:
            raise ValueError("posting_budget must be positive or None")
        if self.max_posting_len is not None and self.max_posting_len <= 0:
            raise ValueError("max_posting_len must be positive or None")
        if self.query_prune_score not in {
            "weight",
            "idf",
            "weight_idf",
            "weight_idf_power",
            "idf_power",
        }:
            raise ValueError("unsupported query_prune_score")
        if not math.isfinite(self.query_idf_power) or self.query_idf_power < 0:
            raise ValueError("query_idf_power must be finite and nonnegative")
        if not math.isfinite(self.query_min_idf_percentile):
            raise ValueError("query_min_idf_percentile must be finite")
        if not math.isfinite(self.min_idf):
            raise ValueError("min_idf must be finite")
        if (
            not math.isfinite(self.max_df_ratio)
            or self.max_df_ratio < 0
            or self.max_df_ratio > 1
        ):
            raise ValueError("max_df_ratio must be in [0, 1]")


@dataclass(frozen=True, slots=True)
class SparseSearchStats:
    """Diagnostics for one sparse search."""

    query_nnz_raw: int
    query_nnz_after_filter: int
    query_nnz_used: int
    skipped_by_oov: int
    skipped_by_min_idf: int
    skipped_by_max_df: int
    skipped_by_posting_budget: int
    postings_budget: int
    postings_budget_used: int
    postings_traversed: int
    touched_docs: int
    touched_ratio: float
    avg_df_used: float
    max_df_used: int
    query_idf_threshold: float
    query_idf_power: float
    score_model: str
    search_ms: float


@dataclass(frozen=True, slots=True)
class SparseSearchResult:
    """Ranked candidate identifiers and their Stage-1 scores."""

    candidate_ids: tuple[str, ...]
    scores: tuple[float, ...]
    document_indices: tuple[int, ...]
    stats: SparseSearchStats


class CsrBm25Index:
    """Array-backed inverted index implementing Stage-1 weighted BM25."""

    score_model = "bm25"

    def __init__(
        self,
        *,
        dictionary_size: int,
        document_ids: Sequence[str],
        offsets: np.ndarray,
        posting_document_indices: np.ndarray,
        term_frequencies: np.ndarray,
        document_frequencies: np.ndarray,
        inverse_document_frequencies: np.ndarray,
        document_lengths: np.ndarray,
        average_document_length: float,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.dictionary_size = int(dictionary_size)
        self.document_ids = tuple(str(value) for value in document_ids)
        # ``asanyarray`` preserves ``numpy.memmap`` objects loaded from a
        # large-corpus artifact while still accepting ordinary arrays.
        self.offsets = np.asanyarray(offsets)
        self.posting_document_indices = np.asanyarray(
            posting_document_indices
        )
        self.term_frequencies = np.asanyarray(term_frequencies)
        self.document_frequencies = np.asanyarray(document_frequencies)
        self.inverse_document_frequencies = np.asanyarray(
            inverse_document_frequencies
        )
        self.document_lengths = np.asanyarray(document_lengths)
        self.average_document_length = float(average_document_length)
        self.k1 = float(k1)
        self.b = float(b)
        self._validate()
        self._score_buffer: np.ndarray | None = None
        self._seen_epoch: np.ndarray | None = None
        self._touched_buffer: np.ndarray | None = None
        self._epoch = np.int32(0)
        self._search_lock = threading.Lock()

    @property
    def number_of_documents(self) -> int:
        return len(self.document_ids)

    @property
    def number_of_postings(self) -> int:
        return int(self.posting_document_indices.shape[0])

    @classmethod
    def from_page_bows(
        cls,
        *,
        document_ids: Sequence[str],
        page_bows: Sequence[Mapping[int, float]],
        dictionary_size: int,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> "CsrBm25Index":
        """Build postings from page-level sparse feature weights."""

        if int(dictionary_size) <= 0:
            raise ValueError("dictionary_size must be positive")
        if len(document_ids) != len(page_bows):
            raise ValueError("document_ids and page_bows must have equal length")
        normalized_ids = tuple(str(value) for value in document_ids)
        if any(not value for value in normalized_ids):
            raise ValueError("document identifiers must be nonempty strings")
        if len(set(normalized_ids)) != len(normalized_ids):
            raise ValueError("document identifiers must be unique")
        _validate_bm25_parameters(k1=k1, b=b)

        postings: list[list[tuple[int, float]]] = [
            [] for _ in range(int(dictionary_size))
        ]
        document_lengths = np.zeros(len(page_bows), dtype=np.float32)
        for document_index, bow in enumerate(page_bows):
            total = 0.0
            for feature_raw, weight_raw in bow.items():
                feature = int(feature_raw)
                weight = float(weight_raw)
                if not math.isfinite(weight):
                    raise ValueError("page feature weights must be finite")
                # Match the formal implementation: invalid or inactive
                # coordinates do not enter the page representation.
                if feature < 0 or feature >= int(dictionary_size) or weight <= 0:
                    continue
                postings[feature].append((document_index, weight))
                total += weight
            document_lengths[document_index] = total

        offsets = np.zeros(int(dictionary_size) + 1, dtype=np.int64)
        document_frequencies = np.zeros(
            int(dictionary_size), dtype=np.int32
        )
        for feature, posting_list in enumerate(postings):
            document_frequencies[feature] = len(posting_list)
            offsets[feature + 1] = offsets[feature] + len(posting_list)

        posting_document_indices = np.empty(int(offsets[-1]), dtype=np.int32)
        term_frequencies = np.empty(int(offsets[-1]), dtype=np.float32)
        for feature, posting_list in enumerate(postings):
            start, end = int(offsets[feature]), int(offsets[feature + 1])
            if start == end:
                continue
            # Input pages are visited in stable artifact order, so postings
            # are already ordered by document row.
            posting_document_indices[start:end] = np.asarray(
                [item[0] for item in posting_list], dtype=np.int32
            )
            term_frequencies[start:end] = np.asarray(
                [item[1] for item in posting_list], dtype=np.float32
            )

        number_of_documents = float(len(page_bows))
        frequencies64 = document_frequencies.astype(np.float64)
        inverse_document_frequencies = np.log(
            (number_of_documents - frequencies64 + 0.5)
            / (frequencies64 + 0.5)
            + 1.0
        ).astype(np.float32)
        average_document_length = (
            float(np.mean(document_lengths)) if page_bows else 0.0
        )
        return cls(
            dictionary_size=int(dictionary_size),
            document_ids=normalized_ids,
            offsets=offsets,
            posting_document_indices=posting_document_indices,
            term_frequencies=term_frequencies,
            document_frequencies=document_frequencies,
            inverse_document_frequencies=inverse_document_frequencies,
            document_lengths=document_lengths,
            average_document_length=average_document_length,
            k1=float(k1),
            b=float(b),
        )

    def _validate(self) -> None:
        if self.dictionary_size <= 0:
            raise ValueError("dictionary_size must be positive")
        if len(set(self.document_ids)) != len(self.document_ids):
            raise ValueError("document identifiers must be unique")
        if any(not value for value in self.document_ids):
            raise ValueError("document identifiers must be nonempty")
        _validate_bm25_parameters(k1=self.k1, b=self.b)

        exact = (
            (self.offsets, np.int64, (self.dictionary_size + 1,)),
            (
                self.posting_document_indices,
                np.int32,
                (self.number_of_postings,),
            ),
            (self.term_frequencies, np.float32, (self.number_of_postings,)),
            (
                self.document_frequencies,
                np.int32,
                (self.dictionary_size,),
            ),
            (
                self.inverse_document_frequencies,
                np.float32,
                (self.dictionary_size,),
            ),
            (
                self.document_lengths,
                np.float32,
                (self.number_of_documents,),
            ),
        )
        for array, dtype, shape in exact:
            if array.dtype != dtype or array.shape != shape:
                raise ValueError(
                    f"invalid index array: expected {dtype} {shape}, "
                    f"found {array.dtype} {array.shape}"
                )
        if (
            int(self.offsets[0]) != 0
            or np.any(self.offsets[1:] < self.offsets[:-1])
            or int(self.offsets[-1]) != self.number_of_postings
        ):
            raise ValueError("invalid CSR offsets")
        if self.number_of_postings and (
            int(self.posting_document_indices.min()) < 0
            or int(self.posting_document_indices.max())
            >= self.number_of_documents
        ):
            raise ValueError("posting document index is out of range")
        if np.any(~np.isfinite(self.term_frequencies)) or np.any(
            self.term_frequencies <= 0
        ):
            raise ValueError("term frequencies must be finite and positive")
        if np.any(~np.isfinite(self.document_lengths)) or np.any(
            self.document_lengths < 0
        ):
            raise ValueError("document lengths must be finite and nonnegative")
        if not math.isfinite(self.average_document_length) or (
            self.average_document_length < 0
        ):
            raise ValueError(
                "average_document_length must be finite and nonnegative"
            )
        expected_df = np.diff(self.offsets).astype(np.int32)
        if not np.array_equal(expected_df, self.document_frequencies):
            raise ValueError("document frequencies do not match CSR offsets")
        expected_idf = np.log(
            (
                float(self.number_of_documents)
                - self.document_frequencies.astype(np.float64)
                + 0.5
            )
            / (self.document_frequencies.astype(np.float64) + 0.5)
            + 1.0
        ).astype(np.float32)
        if not np.array_equal(
            expected_idf, self.inverse_document_frequencies
        ):
            raise ValueError("inverse document frequencies are inconsistent")
        expected_average = (
            float(np.mean(self.document_lengths))
            if self.number_of_documents
            else 0.0
        )
        if self.average_document_length != expected_average:
            raise ValueError("average document length is inconsistent")
        for feature in range(self.dictionary_size):
            start, end = int(self.offsets[feature]), int(
                self.offsets[feature + 1]
            )
            documents = self.posting_document_indices[start:end]
            if documents.size > 1 and np.any(documents[1:] <= documents[:-1]):
                raise ValueError(
                    "posting lists must contain unique, increasing document rows"
                )

    def _next_accumulators(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.int32]:
        n_docs = self.number_of_documents
        if self._score_buffer is None or self._score_buffer.shape != (n_docs,):
            self._score_buffer = np.zeros(n_docs, dtype=np.float32)
        if self._seen_epoch is None or self._seen_epoch.shape != (n_docs,):
            self._seen_epoch = np.zeros(n_docs, dtype=np.int32)
        if self._touched_buffer is None or self._touched_buffer.shape != (
            n_docs,
        ):
            self._touched_buffer = np.empty(n_docs, dtype=np.int32)
        self._epoch = np.int32(self._epoch + 1)
        if int(self._epoch) <= 0 or int(self._epoch) >= np.iinfo(np.int32).max - 1:
            self._seen_epoch.fill(0)
            self._epoch = np.int32(1)
        return (
            self._score_buffer,
            self._seen_epoch,
            self._touched_buffer,
            self._epoch,
        )

    def _active_idf_percentile(self, percentile: float) -> float:
        value = float(percentile)
        if value <= 0:
            return 0.0
        if value <= 1:
            value *= 100.0
        value = min(max(value, 0.0), 100.0)
        active = self.inverse_document_frequencies[
            self.document_frequencies > 0
        ]
        if not active.size:
            return 0.0
        return float(np.percentile(active.astype(np.float64), value))

    def _query_feature_score(
        self,
        feature: int,
        weight: float,
        config: SparseSearchConfig,
    ) -> float:
        idf = float(self.inverse_document_frequencies[feature])
        if config.query_prune_score == "weight":
            return weight
        if config.query_prune_score == "idf":
            return idf
        if config.query_prune_score == "weight_idf":
            return weight * idf
        if config.query_prune_score == "weight_idf_power":
            return weight * max(idf, 0.0) ** config.query_idf_power
        if config.query_prune_score == "idf_power":
            return max(idf, 0.0) ** config.query_idf_power
        raise AssertionError("SparseSearchConfig validated the pruning mode")

    def search(
        self,
        query_bow: Mapping[int, float],
        *,
        top_m: int,
        config: SparseSearchConfig | None = None,
    ) -> SparseSearchResult:
        """Return the deterministic candidate set ``C_Q`` from Eq. (5).

        The reusable NumPy scratch buffers are protected so one loaded index
        can safely serve concurrent callers without cross-query score leakage.
        """

        with self._search_lock:
            return self._search_unlocked(
                query_bow,
                top_m=top_m,
                config=config,
            )

    def _search_unlocked(
        self,
        query_bow: Mapping[int, float],
        *,
        top_m: int,
        config: SparseSearchConfig | None = None,
    ) -> SparseSearchResult:
        """Return a deterministic top-M shortlist.

        Scores are accumulated in float32, matching the formal evaluation.
        Ties are resolved by document row, which follows the source artifact's
        stable page order.
        """

        if top_m <= 0:
            raise ValueError("top_m must be positive")
        config = config or SparseSearchConfig()
        started = time.perf_counter()
        raw_nnz = len(query_bow)
        if (
            self.number_of_documents == 0
            or self.average_document_length <= 0
            or raw_nnz == 0
        ):
            return self._empty_result(
                raw_nnz=raw_nnz,
                config=config,
                started=started,
            )

        threshold = max(
            float(config.min_idf),
            self._active_idf_percentile(
                config.query_min_idf_percentile
            ),
        )
        max_df = int(
            np.floor(config.max_df_ratio * self.number_of_documents)
        )
        if config.max_df_ratio >= 1:
            max_df = self.number_of_documents

        filtered: list[tuple[int, float, int, float]] = []
        skipped_oov = 0
        skipped_idf = 0
        skipped_df = 0
        for feature_raw, weight_raw in query_bow.items():
            feature = int(feature_raw)
            weight = float(weight_raw)
            if not math.isfinite(weight):
                raise ValueError("query feature weights must be finite")
            if weight <= 0:
                continue
            if (
                feature < 0
                or feature >= self.dictionary_size
                or self.document_frequencies[feature] <= 0
            ):
                skipped_oov += 1
                continue
            idf = float(self.inverse_document_frequencies[feature])
            if idf < threshold:
                skipped_idf += 1
                continue
            frequency = int(self.document_frequencies[feature])
            if frequency > max_df or (
                config.max_posting_len is not None
                and frequency > config.max_posting_len
            ):
                skipped_df += 1
                continue
            filtered.append(
                (
                    feature,
                    weight,
                    frequency,
                    self._query_feature_score(feature, weight, config),
                )
            )

        filtered.sort(key=lambda item: (-item[3], item[0]))
        if config.query_top_m is not None:
            filtered = filtered[: config.query_top_m]
        before_budget = len(filtered)

        posting_budget = int(config.posting_budget or -1)
        posting_budget_used = 0
        if config.posting_budget is not None:
            retained: list[tuple[int, float, int, float]] = []
            for item in filtered:
                frequency = item[2]
                if (
                    not retained
                    or posting_budget_used + frequency
                    <= config.posting_budget
                ):
                    retained.append(item)
                    posting_budget_used += frequency
            filtered = retained
        else:
            posting_budget_used = sum(item[2] for item in filtered)
        skipped_budget = max(0, before_budget - len(filtered))

        scores, seen, touched_buffer, epoch = self._next_accumulators()
        touched_count = 0
        postings_traversed = 0
        used_frequencies: list[int] = []
        average_length = max(self.average_document_length, 1e-12)
        for feature, query_weight, _, _ in filtered:
            start = int(self.offsets[feature])
            end = int(self.offsets[feature + 1])
            if end <= start:
                continue
            documents = self.posting_document_indices[start:end]
            term_frequency = self.term_frequencies[start:end]
            postings_traversed += end - start
            used_frequencies.append(end - start)
            new = seen[documents] != epoch
            if np.any(new):
                new_documents = documents[new]
                scores[new_documents] = 0
                seen[new_documents] = epoch
                count = int(new_documents.shape[0])
                touched_buffer[touched_count : touched_count + count] = (
                    new_documents
                )
                touched_count += count

            length = self.document_lengths[documents]
            denominator = term_frequency + self.k1 * (
                1.0
                - self.b
                + self.b * length / average_length
            )
            normalized_tf = (
                term_frequency
                * (self.k1 + 1.0)
                / np.maximum(denominator, 1e-12)
            )
            contribution = (
                query_weight
                * float(self.inverse_document_frequencies[feature])
                * normalized_tf
            )
            scores[documents] += contribution.astype(np.float32, copy=False)

        if touched_count == 0:
            return self._empty_result(
                raw_nnz=raw_nnz,
                config=config,
                started=started,
                query_nnz_after_filter=before_budget,
                query_nnz_used=len(filtered),
                skipped_oov=skipped_oov,
                skipped_idf=skipped_idf,
                skipped_df=skipped_df,
                skipped_budget=skipped_budget,
                posting_budget_used=posting_budget_used,
                postings_traversed=postings_traversed,
            )

        touched = touched_buffer[:touched_count]
        touched_scores = scores[touched]
        positive = touched_scores > 0
        touched = touched[positive]
        touched_scores = touched_scores[positive]
        if touched.size == 0:
            return self._empty_result(
                raw_nnz=raw_nnz,
                config=config,
                started=started,
                query_nnz_after_filter=before_budget,
                query_nnz_used=len(filtered),
                skipped_oov=skipped_oov,
                skipped_idf=skipped_idf,
                skipped_df=skipped_df,
                skipped_budget=skipped_budget,
                posting_budget_used=posting_budget_used,
                postings_traversed=postings_traversed,
            )

        ranked_documents, ranked_scores = _stable_top_m(
            touched, touched_scores, top_m
        )
        elapsed = (time.perf_counter() - started) * 1000
        stats = SparseSearchStats(
            query_nnz_raw=raw_nnz,
            query_nnz_after_filter=before_budget,
            query_nnz_used=len(filtered),
            skipped_by_oov=skipped_oov,
            skipped_by_min_idf=skipped_idf,
            skipped_by_max_df=skipped_df,
            skipped_by_posting_budget=skipped_budget,
            postings_budget=posting_budget,
            postings_budget_used=posting_budget_used,
            postings_traversed=postings_traversed,
            touched_docs=int(touched.shape[0]),
            touched_ratio=float(touched.shape[0] / self.number_of_documents),
            avg_df_used=(
                float(np.mean(used_frequencies))
                if used_frequencies
                else 0.0
            ),
            max_df_used=max(used_frequencies, default=0),
            query_idf_threshold=threshold,
            query_idf_power=config.query_idf_power,
            score_model=self.score_model,
            search_ms=elapsed,
        )
        document_indices = tuple(
            int(value) for value in ranked_documents.tolist()
        )
        return SparseSearchResult(
            candidate_ids=tuple(
                self.document_ids[index] for index in document_indices
            ),
            scores=tuple(float(value) for value in ranked_scores.tolist()),
            document_indices=document_indices,
            stats=stats,
        )

    def _empty_result(
        self,
        *,
        raw_nnz: int,
        config: SparseSearchConfig,
        started: float,
        query_nnz_after_filter: int = 0,
        query_nnz_used: int = 0,
        skipped_oov: int = 0,
        skipped_idf: int = 0,
        skipped_df: int = 0,
        skipped_budget: int = 0,
        posting_budget_used: int = 0,
        postings_traversed: int = 0,
    ) -> SparseSearchResult:
        stats = SparseSearchStats(
            query_nnz_raw=raw_nnz,
            query_nnz_after_filter=query_nnz_after_filter,
            query_nnz_used=query_nnz_used,
            skipped_by_oov=skipped_oov,
            skipped_by_min_idf=skipped_idf,
            skipped_by_max_df=skipped_df,
            skipped_by_posting_budget=skipped_budget,
            postings_budget=int(config.posting_budget or -1),
            postings_budget_used=posting_budget_used,
            postings_traversed=postings_traversed,
            touched_docs=0,
            touched_ratio=0.0,
            avg_df_used=0.0,
            max_df_used=0,
            query_idf_threshold=max(float(config.min_idf), 0.0),
            query_idf_power=config.query_idf_power,
            score_model=self.score_model,
            search_ms=(time.perf_counter() - started) * 1000,
        )
        return SparseSearchResult((), (), (), stats)

    def memory_bytes(self) -> int:
        """Bytes occupied by the persisted numeric arrays."""

        return sum(
            int(array.nbytes)
            for array in (
                self.offsets,
                self.posting_document_indices,
                self.term_frequencies,
                self.document_frequencies,
                self.inverse_document_frequencies,
                self.document_lengths,
            )
        )

    def summary(self) -> dict[str, int | float | str]:
        """Return compact index statistics for logs and manifests."""

        active = self.document_frequencies[self.document_frequencies > 0]
        return {
            "backend": "csr_bm25",
            "score_model": self.score_model,
            "dictionary_size": self.dictionary_size,
            "documents": self.number_of_documents,
            "postings": self.number_of_postings,
            "average_document_length": self.average_document_length,
            "active_features": int(active.shape[0]),
            "memory_bytes": self.memory_bytes(),
            "k1": self.k1,
            "b": self.b,
        }


def _stable_top_m(
    document_indices: np.ndarray,
    scores: np.ndarray,
    top_m: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Select by score and resolve a cutoff tie by document row."""

    count = min(int(top_m), int(document_indices.shape[0]))
    if count == document_indices.shape[0]:
        order = np.lexsort((document_indices, -scores))
        return document_indices[order], scores[order]

    partition = np.argpartition(-scores, kth=count - 1)[:count]
    cutoff = float(scores[partition].min())
    above = np.flatnonzero(scores > cutoff)
    tied = np.flatnonzero(scores == cutoff)
    remaining = count - int(above.shape[0])
    tied_order = np.argsort(document_indices[tied], kind="stable")
    selected = np.concatenate((above, tied[tied_order[:remaining]]))
    order = np.lexsort(
        (document_indices[selected], -scores[selected])
    )
    selected = selected[order]
    return document_indices[selected], scores[selected]


def _validate_bm25_parameters(*, k1: float, b: float) -> None:
    if not math.isfinite(float(k1)) or float(k1) < 0:
        raise ValueError("k1 must be finite and nonnegative")
    if not math.isfinite(float(b)) or not 0 <= float(b) <= 1:
        raise ValueError("b must be finite and in [0, 1]")
