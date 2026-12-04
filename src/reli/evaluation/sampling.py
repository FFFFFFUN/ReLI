"""Deterministic latency-query selection independent of relevance labels."""

from __future__ import annotations

import hashlib
import random
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from reli.data.artifacts import canonical_sha256


LATENCY_SAMPLE_SCHEMA = "reli.latency_sample.v1"


@dataclass(frozen=True)
class LatencySampleManifest:
    """Frozen measured queries, warm-up queries, and repeat permutations."""

    suite: str
    dataset: str
    source_query_ids_sha256: str
    query_limit: int
    warmup_limit: int
    selection_seed: int
    repeat_seeds: tuple[int, ...]
    measured_query_ids: tuple[str, ...]
    warmup_query_ids: tuple[str, ...]
    warmup_reuses_measured: bool
    repeat_query_ids: tuple[tuple[str, ...], ...]
    semantic_config_hash: str
    schema: str = LATENCY_SAMPLE_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != LATENCY_SAMPLE_SCHEMA:
            raise ValueError("unsupported latency-sample schema")
        _nonempty(self.suite, field="suite")
        _nonempty(self.dataset, field="dataset")
        _sha256(
            self.source_query_ids_sha256,
            field="source_query_ids_sha256",
        )
        _sha256(self.semantic_config_hash, field="semantic_config_hash")
        if (
            not isinstance(self.query_limit, int)
            or isinstance(self.query_limit, bool)
            or self.query_limit <= 0
            or not isinstance(self.warmup_limit, int)
            or isinstance(self.warmup_limit, bool)
            or self.warmup_limit < 0
        ):
            raise ValueError("latency sample limits are invalid")
        if (
            len(self.repeat_seeds) != 3
            or len(set(self.repeat_seeds)) != 3
            or any(
                not isinstance(seed, int) or isinstance(seed, bool)
                for seed in self.repeat_seeds
            )
        ):
            raise ValueError("latency samples require three unique repeat seeds")
        if not isinstance(self.selection_seed, int) or isinstance(
            self.selection_seed, bool
        ):
            raise ValueError("selection_seed must be an integer")
        if not isinstance(self.warmup_reuses_measured, bool):
            raise ValueError("warmup_reuses_measured must be boolean")
        measured = _unique_ids(
            self.measured_query_ids,
            field="measured_query_ids",
        )
        warmup = _unique_ids(
            self.warmup_query_ids,
            field="warmup_query_ids",
        )
        if len(measured) > self.query_limit or len(warmup) > self.warmup_limit:
            raise ValueError("latency sample exceeds its configured limits")
        overlap = set(measured) & set(warmup)
        if overlap and not self.warmup_reuses_measured:
            raise ValueError("measured and warm-up query sets must be disjoint")
        reused_limit = min(
            self.warmup_limit,
            5 if self.suite == "miracl_vision_en" else len(measured),
        )
        if self.warmup_reuses_measured and tuple(warmup) != tuple(
            measured[:reused_limit]
        ):
            raise ValueError(
                "reused warm-up queries must be the measured prefix"
            )
        if len(self.repeat_query_ids) != len(self.repeat_seeds):
            raise ValueError("one query permutation is required per repeat")
        for permutation in self.repeat_query_ids:
            if set(permutation) != set(measured) or len(permutation) != len(
                measured
            ):
                raise ValueError(
                    "each repeat must be a permutation of measured_query_ids"
                )
        if self.semantic_config_hash != canonical_sha256(
            self.semantic_payload()
        ):
            raise ValueError("latency-sample semantic identity mismatch")

    def semantic_payload(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "suite": self.suite,
            "dataset": self.dataset,
            "source_query_ids_sha256": self.source_query_ids_sha256,
            "query_limit": self.query_limit,
            "warmup_limit": self.warmup_limit,
            "selection_seed": self.selection_seed,
            "repeat_seeds": list(self.repeat_seeds),
            "measured_query_ids": list(self.measured_query_ids),
            "warmup_query_ids": list(self.warmup_query_ids),
            "warmup_reuses_measured": self.warmup_reuses_measured,
            "repeat_query_ids": [
                list(permutation) for permutation in self.repeat_query_ids
            ],
        }

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["repeat_seeds"] = list(self.repeat_seeds)
        payload["measured_query_ids"] = list(self.measured_query_ids)
        payload["warmup_query_ids"] = list(self.warmup_query_ids)
        payload["repeat_query_ids"] = [
            list(permutation) for permutation in self.repeat_query_ids
        ]
        return payload

    @classmethod
    def from_dict(
        cls,
        payload: Mapping[str, Any],
    ) -> "LatencySampleManifest":
        expected = {
            "dataset",
            "suite",
            "source_query_ids_sha256",
            "query_limit",
            "warmup_limit",
            "selection_seed",
            "repeat_seeds",
            "measured_query_ids",
            "warmup_query_ids",
            "warmup_reuses_measured",
            "repeat_query_ids",
            "semantic_config_hash",
            "schema",
        }
        if set(payload) != expected:
            raise ValueError("latency-sample manifest has unexpected fields")
        return cls(
            suite=payload["suite"],
            dataset=payload["dataset"],
            source_query_ids_sha256=payload["source_query_ids_sha256"],
            query_limit=payload["query_limit"],
            warmup_limit=payload["warmup_limit"],
            selection_seed=payload["selection_seed"],
            repeat_seeds=tuple(payload["repeat_seeds"]),
            measured_query_ids=tuple(payload["measured_query_ids"]),
            warmup_query_ids=tuple(payload["warmup_query_ids"]),
            warmup_reuses_measured=payload["warmup_reuses_measured"],
            repeat_query_ids=tuple(
                tuple(permutation)
                for permutation in payload["repeat_query_ids"]
            ),
            semantic_config_hash=payload["semantic_config_hash"],
            schema=payload["schema"],
        )


def build_latency_sample_manifest(
    query_ids: Sequence[str],
    *,
    suite: str,
    dataset: str,
    query_limit: int = 100,
    warmup_limit: int = 50,
    selection_seed: int = 42,
    repeat_seeds: Sequence[int] = (0, 1, 2),
) -> LatencySampleManifest:
    """Freeze a qrel-independent measured set and three repeat orders."""

    suite = _nonempty(suite, field="suite")
    dataset = _nonempty(dataset, field="dataset")
    queries = _unique_ids(query_ids, field="query_ids")
    if not queries:
        raise ValueError("query_ids must not be empty")
    if (
        not isinstance(query_limit, int)
        or isinstance(query_limit, bool)
        or query_limit <= 0
        or not isinstance(warmup_limit, int)
        or isinstance(warmup_limit, bool)
        or warmup_limit < 0
    ):
        raise ValueError("query_limit and warmup_limit are invalid")
    if not isinstance(selection_seed, int) or isinstance(selection_seed, bool):
        raise ValueError("selection_seed must be an integer")
    repeats = tuple(repeat_seeds)
    if (
        len(repeats) != 3
        or len(set(repeats)) != 3
        or any(not isinstance(seed, int) or isinstance(seed, bool) for seed in repeats)
    ):
        raise ValueError("repeat_seeds must contain three unique integers")

    source_hash = _ordered_query_ids_hash(queries)
    selection_order = sorted(
        queries,
        key=lambda query_id: (
            _selection_digest(
                selection_seed,
                suite,
                dataset,
                query_id,
                warmup=False,
            ),
            query_id,
        ),
    )
    measured = tuple(selection_order[:query_limit])
    remaining = set(queries) - set(measured)
    if suite == "miracl_vision_en":
        warmup_order = sorted(remaining)
    else:
        warmup_order = sorted(
            remaining,
            key=lambda query_id: (
                _selection_digest(
                    selection_seed,
                    suite,
                    dataset,
                    query_id,
                    warmup=True,
                ),
                query_id,
            ),
        )
    warmup_reuses_measured = not warmup_order and warmup_limit > 0
    warmup = (
        tuple(
            measured[
                : min(
                    warmup_limit,
                    5 if suite == "miracl_vision_en" else len(measured),
                )
            ]
        )
        if warmup_reuses_measured
        else tuple(warmup_order[:warmup_limit])
    )
    if suite == "miracl_vision_en":
        permutations = tuple(
            _python_random_permutation(measured, seed)
            for seed in repeats
        )
    else:
        permutations = tuple(
            tuple(
                str(query_id)
                for query_id in np.random.default_rng(seed).permutation(
                    measured
                )
            )
            for seed in repeats
        )
    semantic_payload = {
        "schema": LATENCY_SAMPLE_SCHEMA,
        "suite": suite,
        "dataset": dataset,
        "source_query_ids_sha256": source_hash,
        "query_limit": query_limit,
        "warmup_limit": warmup_limit,
        "selection_seed": selection_seed,
        "repeat_seeds": list(repeats),
        "measured_query_ids": list(measured),
        "warmup_query_ids": list(warmup),
        "warmup_reuses_measured": warmup_reuses_measured,
        "repeat_query_ids": [list(order) for order in permutations],
    }
    return LatencySampleManifest(
        suite=suite,
        dataset=dataset,
        source_query_ids_sha256=source_hash,
        query_limit=query_limit,
        warmup_limit=warmup_limit,
        selection_seed=selection_seed,
        repeat_seeds=repeats,
        measured_query_ids=measured,
        warmup_query_ids=warmup,
        warmup_reuses_measured=warmup_reuses_measured,
        repeat_query_ids=permutations,
        semantic_config_hash=canonical_sha256(semantic_payload),
    )


def _ordered_query_ids_hash(query_ids: Sequence[str]) -> str:
    digest = hashlib.sha256()
    digest.update(b"reli.latency-query-order.v1\0")
    for query_id in query_ids:
        encoded = query_id.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "little"))
        digest.update(encoded)
    return digest.hexdigest()


def _selection_digest(
    selection_seed: int,
    suite: str,
    dataset: str,
    query_id: str,
    *,
    warmup: bool,
) -> bytes:
    if suite == "vidore_v1":
        suite_label = "V1"
    elif suite == "vidore_v2":
        suite_label = "V2"
    elif suite == "miracl_vision_en":
        if warmup:
            raise ValueError(
                "MIRACL-VISION warm-up selection does not use hashing"
            )
        payload = (
            f"{selection_seed}|miracl-vision-en|query|{query_id}"
        )
        return hashlib.sha256(payload.encode("utf-8")).digest()
    else:
        suite_label = suite
    namespace = (
        f"{selection_seed}-warmup" if warmup else str(selection_seed)
    )
    payload = f"{namespace}|{suite_label}|{dataset}|{query_id}"
    return hashlib.sha256(payload.encode("utf-8")).digest()


def _python_random_permutation(
    values: Sequence[str],
    seed: int,
) -> tuple[str, ...]:
    result = list(values)
    random.Random(seed).shuffle(result)
    return tuple(result)


def _unique_ids(values: Sequence[str], *, field: str) -> tuple[str, ...]:
    normalized = tuple(_nonempty(value, field=field) for value in values)
    if len(set(normalized)) != len(normalized):
        raise ValueError(f"{field} must not contain duplicates")
    return normalized


def _nonempty(value: Any, *, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be a nonempty string")
    return value


def _sha256(value: Any, *, field: str) -> None:
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"{field} must be a SHA-256 hex digest")
    try:
        int(value, 16)
    except ValueError as error:
        raise ValueError(f"{field} must be a SHA-256 hex digest") from error


__all__ = [
    "LATENCY_SAMPLE_SCHEMA",
    "LatencySampleManifest",
    "build_latency_sample_manifest",
]
