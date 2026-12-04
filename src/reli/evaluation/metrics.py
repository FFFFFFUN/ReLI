"""Metric and aggregation primitives used by the public evaluator."""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence


def ndcg_at_k(
    ranked_page_ids: Sequence[str],
    relevance_by_page: Mapping[str, int],
    *,
    k: int = 5,
) -> float:
    """Return graded nDCG in ``[0, 1]`` for one query.

    Gains use ``2**relevance - 1`` and ranks use the standard
    ``log2(rank + 1)`` discount. Queries without positive judgments receive
    zero. Scaling to the paper's 0--100 presentation is intentionally left to
    the evaluator output layer.
    """

    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError("k must be a positive integer")
    ranking = tuple(ranked_page_ids[:k])
    if any(not isinstance(page_id, str) or not page_id for page_id in ranking):
        raise ValueError("ranked_page_ids must contain nonempty strings")
    if len(set(ranking)) != len(ranking):
        raise ValueError("ranked_page_ids must not contain duplicates")
    relevances = _validate_relevances(relevance_by_page)
    actual = _dcg([relevances.get(page_id, 0) for page_id in ranking])
    ideal = _dcg(sorted(relevances.values(), reverse=True)[:k])
    if ideal == 0:
        return 0.0
    return actual / ideal


def mean_query_ndcg(
    rankings_by_query: Mapping[str, Sequence[str]],
    qrels_by_query: Mapping[str, Mapping[str, int]],
    *,
    k: int = 5,
) -> float:
    """Average per-query nDCG over exactly the judged query set."""

    query_ids = tuple(qrels_by_query)
    if not query_ids:
        raise ValueError("qrels_by_query must not be empty")
    if set(rankings_by_query) != set(query_ids):
        raise ValueError(
            "rankings_by_query and qrels_by_query must contain the same queries"
        )
    return statistics.fmean(
        ndcg_at_k(
            rankings_by_query[query_id],
            qrels_by_query[query_id],
            k=k,
        )
        for query_id in query_ids
    )


def equal_weighted_dataset_mean(
    values_by_dataset: Mapping[str, float],
) -> float:
    """Average dataset-level values with one equal vote per dataset."""

    if not values_by_dataset:
        raise ValueError("values_by_dataset must not be empty")
    return statistics.fmean(
        _finite_number(value, field=f"values_by_dataset[{name!r}]")
        for name, value in values_by_dataset.items()
    )


def median_over_repeats(values: Sequence[float]) -> float:
    """Return the median of repeat-level measurements."""

    if not values:
        raise ValueError("repeat measurements must not be empty")
    return float(
        statistics.median(
            _finite_number(value, field="repeat measurement")
            for value in values
        )
    )


def aggregate_latency_repeats(
    dataset_latency_by_repeat: Sequence[Mapping[str, float]],
) -> tuple[tuple[float, ...], float]:
    """Apply equal dataset weighting within repeats, then median over repeats.

    This is the ViDoRe latency aggregation used in the paper. For a single
    MIRACL-VISION dataset the same operation reduces to that dataset's repeat
    mean followed by the repeat median.
    """

    if not dataset_latency_by_repeat:
        raise ValueError("dataset_latency_by_repeat must not be empty")
    dataset_names = set(dataset_latency_by_repeat[0])
    if not dataset_names:
        raise ValueError("each repeat must contain at least one dataset")
    repeat_values: list[float] = []
    for repeat in dataset_latency_by_repeat:
        if set(repeat) != dataset_names:
            raise ValueError(
                "all repeats must contain the same dataset names"
            )
        repeat_values.append(equal_weighted_dataset_mean(repeat))
    frozen = tuple(repeat_values)
    return frozen, median_over_repeats(frozen)


def _dcg(relevances: Sequence[int]) -> float:
    return math.fsum(
        math.expm1(relevance * math.log(2.0)) / math.log2(rank + 2)
        for rank, relevance in enumerate(relevances)
        if relevance > 0
    )


def _validate_relevances(
    relevance_by_page: Mapping[str, int],
) -> dict[str, int]:
    values: dict[str, int] = {}
    for page_id, relevance in relevance_by_page.items():
        if not isinstance(page_id, str) or not page_id:
            raise ValueError("qrel page identifiers must be nonempty strings")
        if (
            not isinstance(relevance, int)
            or isinstance(relevance, bool)
            or relevance < 0
        ):
            raise ValueError("qrel relevance values must be nonnegative integers")
        values[page_id] = relevance
    return values


def _finite_number(value: float, *, field: str) -> float:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(float(value))
    ):
        raise ValueError(f"{field} must be a finite number")
    return float(value)


__all__ = [
    "aggregate_latency_repeats",
    "equal_weighted_dataset_mean",
    "mean_query_ndcg",
    "median_over_repeats",
    "ndcg_at_k",
]
