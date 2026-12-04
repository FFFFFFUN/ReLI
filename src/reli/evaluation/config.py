"""Strict configuration for the public ReLI evaluator."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Mapping

from reli.backbones import get_backbone_spec
from reli.config import (
    ConfigError,
    load_yaml,
    nonempty_string,
    positive_int,
    strict_mapping,
)


EVALUATION_SCHEMA = "reli.evaluate.v1"
SUPPORTED_SYSTEMS = frozenset({"reli", "uncompressed", "stored_dense"})
SUPPORTED_SUITES = frozenset(
    {"vidore_v1", "vidore_v2", "miracl_vision_en"}
)


@dataclass(frozen=True, slots=True)
class EvaluationDataset:
    """One evaluation embedding artifact, relative to a dataset root."""

    name: str
    artifact_subdir: str


@dataclass(frozen=True, slots=True)
class LatencyConfig:
    """Frozen warm-serving query selection and repeat protocol."""

    query_limit: int
    warmup_limit: int
    selection_seed: int
    repeat_seeds: tuple[int, ...]

    @property
    def repeats(self) -> int:
        return len(self.repeat_seeds)


@dataclass(frozen=True, slots=True)
class RetrievalConfig:
    """Serving controls shared by the evaluated retrieval systems."""

    candidate_budget: int
    query_feature_budget: int
    page_batch_size: int
    reconstruction_chunk_tokens: int
    reconstruction_backend: str
    rank_limit: int


@dataclass(frozen=True, slots=True)
class IndexAggregationExpectation:
    """Expected page-level aggregation of a serving index bundle."""

    pooling: str


@dataclass(frozen=True, slots=True)
class IndexBM25Expectation:
    """Expected BM25 controls of a serving index bundle."""

    k1: float
    b: float


@dataclass(frozen=True, slots=True)
class IndexExpectation:
    """Scientific identity expected from every configured index bundle."""

    access_budget: int
    recovery_budget: int
    page_feature_budget: int
    aggregation: IndexAggregationExpectation
    bm25: IndexBM25Expectation


@dataclass(frozen=True, slots=True)
class EvaluationConfig:
    """Scientific configuration of one system evaluation."""

    schema: str
    system: str
    backbone: str
    suite: str
    datasets: tuple[EvaluationDataset, ...]
    index: IndexExpectation | None
    retrieval: RetrievalConfig
    latency: LatencyConfig

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema": self.schema,
            "system": self.system,
            "backbone": self.backbone,
            "suite": self.suite,
            "datasets": [
                {
                    "name": dataset.name,
                    "artifact_subdir": dataset.artifact_subdir,
                }
                for dataset in self.datasets
            ],
        }
        if self.index is not None:
            payload["index"] = {
                "access_budget": self.index.access_budget,
                "recovery_budget": self.index.recovery_budget,
                "page_feature_budget": self.index.page_feature_budget,
                "aggregation": {
                    "pooling": self.index.aggregation.pooling,
                },
                "bm25": {
                    "k1": self.index.bm25.k1,
                    "b": self.index.bm25.b,
                },
            }
        payload.update(
            {
                "retrieval": {
                    "candidate_budget": self.retrieval.candidate_budget,
                    "query_feature_budget": (
                        self.retrieval.query_feature_budget
                    ),
                    "page_batch_size": self.retrieval.page_batch_size,
                    "reconstruction_chunk_tokens": (
                        self.retrieval.reconstruction_chunk_tokens
                    ),
                    "reconstruction_backend": (
                        self.retrieval.reconstruction_backend
                    ),
                    "rank_limit": self.retrieval.rank_limit,
                },
                "latency": {
                    "query_limit": self.latency.query_limit,
                    "warmup_limit": self.latency.warmup_limit,
                    "selection_seed": self.latency.selection_seed,
                    "repeat_seeds": list(self.latency.repeat_seeds),
                },
            }
        )
        return payload


def load_evaluation_config(path: str | Path) -> EvaluationConfig:
    """Load and validate a ``reli evaluate`` YAML file."""

    return parse_evaluation_config(load_yaml(Path(path)))


def parse_evaluation_config(payload: Mapping[str, Any]) -> EvaluationConfig:
    """Validate an already loaded evaluation configuration."""

    values = strict_mapping(
        payload,
        required={
            "schema",
            "system",
            "backbone",
            "suite",
            "datasets",
            "retrieval",
            "latency",
        },
        optional={"index"},
        context="evaluation configuration",
    )
    if values["schema"] != EVALUATION_SCHEMA:
        raise ConfigError(f"schema must be {EVALUATION_SCHEMA}")

    system = nonempty_string(values["system"], field="system")
    if system not in SUPPORTED_SYSTEMS:
        raise ConfigError(
            f"system must be one of {sorted(SUPPORTED_SYSTEMS)}"
        )
    try:
        backbone = get_backbone_spec(
            nonempty_string(values["backbone"], field="backbone")
        ).key
    except (KeyError, ValueError) as error:
        raise ConfigError(
            f"backbone is not registered: {values['backbone']!r}"
        ) from error
    suite = nonempty_string(values["suite"], field="suite")
    if suite not in SUPPORTED_SUITES:
        raise ConfigError(
            f"suite must be one of {sorted(SUPPORTED_SUITES)}"
        )

    datasets = _parse_datasets(values["datasets"], suite=suite)
    if system in {"reli", "stored_dense"}:
        if "index" not in values:
            raise ConfigError(f"{system} requires an index expectation")
        index = _parse_index_expectation(values["index"])
    else:
        if "index" in values:
            raise ConfigError(
                "index expectation is not allowed for uncompressed"
            )
        index = None
    retrieval = _parse_retrieval(values["retrieval"])
    latency = _parse_latency(values["latency"])
    return EvaluationConfig(
        schema=EVALUATION_SCHEMA,
        system=system,
        backbone=backbone,
        suite=suite,
        datasets=datasets,
        index=index,
        retrieval=retrieval,
        latency=latency,
    )


def _parse_datasets(
    payload: Any,
    *,
    suite: str,
) -> tuple[EvaluationDataset, ...]:
    if not isinstance(payload, list) or not payload:
        raise ConfigError("datasets must be a nonempty list")
    parsed: list[EvaluationDataset] = []
    names: set[str] = set()
    subdirs: set[str] = set()
    for index, item in enumerate(payload):
        values = strict_mapping(
            item,
            required={"name", "artifact_subdir"},
            context=f"datasets[{index}]",
        )
        name = nonempty_string(
            values["name"],
            field=f"datasets[{index}].name",
        )
        subdir = _relative_posix_path(
            values["artifact_subdir"],
            field=f"datasets[{index}].artifact_subdir",
        )
        if PurePosixPath(subdir).parts[0] != suite:
            raise ConfigError(
                f"datasets[{index}].artifact_subdir must belong to {suite}"
            )
        if name in names:
            raise ConfigError(f"duplicate dataset name: {name!r}")
        if subdir in subdirs:
            raise ConfigError(f"duplicate dataset artifact_subdir: {subdir!r}")
        names.add(name)
        subdirs.add(subdir)
        parsed.append(EvaluationDataset(name=name, artifact_subdir=subdir))
    if suite == "miracl_vision_en" and len(parsed) != 1:
        raise ConfigError(
            "miracl_vision_en evaluation requires exactly one dataset"
        )
    return tuple(parsed)


def _parse_latency(payload: Any) -> LatencyConfig:
    values = strict_mapping(
        payload,
        required={
            "query_limit",
            "warmup_limit",
            "selection_seed",
            "repeat_seeds",
        },
        context="latency",
    )
    query_limit = positive_int(
        values["query_limit"],
        field="latency.query_limit",
    )
    warmup_limit = _nonnegative_int(
        values["warmup_limit"],
        field="latency.warmup_limit",
    )
    selection_seed = _integer(
        values["selection_seed"],
        field="latency.selection_seed",
    )
    repeat_payload = values["repeat_seeds"]
    if not isinstance(repeat_payload, list):
        raise ConfigError("latency.repeat_seeds must be a list")
    repeat_seeds = tuple(
        _integer(value, field=f"latency.repeat_seeds[{index}]")
        for index, value in enumerate(repeat_payload)
    )
    if len(repeat_seeds) != 3:
        raise ConfigError(
            "latency.repeat_seeds must contain exactly three seeds"
        )
    if len(set(repeat_seeds)) != len(repeat_seeds):
        raise ConfigError("latency.repeat_seeds must be unique")
    return LatencyConfig(
        query_limit=query_limit,
        warmup_limit=warmup_limit,
        selection_seed=selection_seed,
        repeat_seeds=repeat_seeds,
    )


def _parse_retrieval(payload: Any) -> RetrievalConfig:
    values = strict_mapping(
        payload,
        required={
            "candidate_budget",
            "query_feature_budget",
            "page_batch_size",
            "reconstruction_chunk_tokens",
            "reconstruction_backend",
            "rank_limit",
        },
        context="retrieval",
    )
    backend = nonempty_string(
        values["reconstruction_backend"],
        field="retrieval.reconstruction_backend",
    )
    if backend not in {"torch", "triton"}:
        raise ConfigError(
            "retrieval.reconstruction_backend must be torch or triton"
        )
    return RetrievalConfig(
        candidate_budget=positive_int(
            values["candidate_budget"],
            field="retrieval.candidate_budget",
        ),
        query_feature_budget=positive_int(
            values["query_feature_budget"],
            field="retrieval.query_feature_budget",
        ),
        page_batch_size=positive_int(
            values["page_batch_size"],
            field="retrieval.page_batch_size",
        ),
        reconstruction_chunk_tokens=positive_int(
            values["reconstruction_chunk_tokens"],
            field="retrieval.reconstruction_chunk_tokens",
        ),
        reconstruction_backend=backend,
        rank_limit=positive_int(
            values["rank_limit"],
            field="retrieval.rank_limit",
        ),
    )


def _parse_index_expectation(payload: Any) -> IndexExpectation:
    values = strict_mapping(
        payload,
        required={
            "access_budget",
            "recovery_budget",
            "page_feature_budget",
            "aggregation",
            "bm25",
        },
        context="index",
    )
    aggregation = strict_mapping(
        values["aggregation"],
        required={"pooling"},
        context="index.aggregation",
    )
    pooling = nonempty_string(
        aggregation["pooling"],
        field="index.aggregation.pooling",
    )
    if pooling != "sum_log1p":
        raise ConfigError(
            "index.aggregation.pooling must be sum_log1p"
        )
    bm25 = strict_mapping(
        values["bm25"],
        required={"k1", "b"},
        context="index.bm25",
    )
    k1 = _finite_number(bm25["k1"], field="index.bm25.k1")
    b = _finite_number(bm25["b"], field="index.bm25.b")
    if k1 <= 0:
        raise ConfigError("index.bm25.k1 must be positive")
    if not 0 <= b <= 1:
        raise ConfigError("index.bm25.b must be in [0, 1]")
    return IndexExpectation(
        access_budget=positive_int(
            values["access_budget"],
            field="index.access_budget",
        ),
        recovery_budget=positive_int(
            values["recovery_budget"],
            field="index.recovery_budget",
        ),
        page_feature_budget=positive_int(
            values["page_feature_budget"],
            field="index.page_feature_budget",
        ),
        aggregation=IndexAggregationExpectation(pooling=pooling),
        bm25=IndexBM25Expectation(k1=k1, b=b),
    )


def _relative_posix_path(value: Any, *, field: str) -> str:
    path_value = nonempty_string(value, field=field)
    if "\\" in path_value or PureWindowsPath(path_value).is_absolute():
        raise ConfigError(f"{field} must be a POSIX relative path")
    path = PurePosixPath(path_value)
    if (
        path.is_absolute()
        or path.as_posix() != path_value
        or any(part in {"", ".", ".."} for part in path.parts)
    ):
        raise ConfigError(
            f"{field} must be a canonical relative path within the dataset root"
        )
    return path_value


def _integer(value: Any, *, field: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ConfigError(f"{field} must be an integer")
    return value


def _nonnegative_int(value: Any, *, field: str) -> int:
    integer = _integer(value, field=field)
    if integer < 0:
        raise ConfigError(f"{field} must be nonnegative")
    return integer


def _finite_number(value: Any, *, field: str) -> float:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(float(value))
    ):
        raise ConfigError(f"{field} must be a finite number")
    return float(value)


__all__ = [
    "EVALUATION_SCHEMA",
    "SUPPORTED_SUITES",
    "SUPPORTED_SYSTEMS",
    "EvaluationConfig",
    "EvaluationDataset",
    "IndexAggregationExpectation",
    "IndexBM25Expectation",
    "IndexExpectation",
    "LatencyConfig",
    "RetrievalConfig",
    "load_evaluation_config",
    "parse_evaluation_config",
]
