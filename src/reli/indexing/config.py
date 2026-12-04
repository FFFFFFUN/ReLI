"""Strict scientific configuration for ReLI index construction."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from reli.backbones import get_backbone_spec
from reli.config import ConfigError, load_yaml, positive_int, strict_mapping


BUILD_INDEX_SCHEMA = "reli.build-index.v1"


@dataclass(frozen=True, slots=True)
class AggregationConfig:
    """Page-level sparse aggregation used by corpus access."""

    pooling: str


@dataclass(frozen=True, slots=True)
class BM25Config:
    """BM25 parameters applied to real-valued page feature weights."""

    k1: float
    b: float


@dataclass(frozen=True, slots=True)
class RecoveryStoreConfig:
    """Portable dtypes for token-level recovery codes."""

    index_dtype: str
    value_dtype: str


@dataclass(frozen=True, slots=True)
class BuildIndexConfig:
    schema: str
    backbone: str
    access_budget: int
    recovery_budget: int
    page_feature_budget: int
    aggregation: AggregationConfig
    bm25: BM25Config
    recovery_store: RecoveryStoreConfig


def load_build_index_config(path: Path) -> BuildIndexConfig:
    """Load and validate one ``reli build-index`` configuration."""

    payload = strict_mapping(
        load_yaml(path),
        required={
            "schema",
            "backbone",
            "access_budget",
            "recovery_budget",
            "page_feature_budget",
            "aggregation",
            "bm25",
            "recovery_store",
        },
        context="build-index configuration",
    )
    if payload["schema"] != BUILD_INDEX_SCHEMA:
        raise ConfigError(f"schema must be {BUILD_INDEX_SCHEMA}")
    try:
        backbone = get_backbone_spec(str(payload["backbone"])).key
    except (KeyError, ValueError) as error:
        raise ConfigError(
            f"backbone is not registered: {payload['backbone']!r}"
        ) from error

    access_budget = positive_int(
        payload["access_budget"],
        field="access_budget",
    )
    recovery_budget = positive_int(
        payload["recovery_budget"],
        field="recovery_budget",
    )
    aggregation = _parse_aggregation(payload["aggregation"])
    bm25 = _parse_bm25(payload["bm25"])
    recovery_store = _parse_recovery_store(payload["recovery_store"])
    return BuildIndexConfig(
        schema=BUILD_INDEX_SCHEMA,
        backbone=backbone,
        access_budget=access_budget,
        recovery_budget=recovery_budget,
        page_feature_budget=positive_int(
            payload["page_feature_budget"],
            field="page_feature_budget",
        ),
        aggregation=aggregation,
        bm25=bm25,
        recovery_store=recovery_store,
    )


def _parse_aggregation(payload: Any) -> AggregationConfig:
    values = strict_mapping(
        payload,
        required={"pooling"},
        context="aggregation",
    )
    if values["pooling"] != "sum_log1p":
        raise ConfigError("aggregation.pooling must be sum_log1p")
    return AggregationConfig(pooling="sum_log1p")


def _parse_bm25(payload: Any) -> BM25Config:
    values = strict_mapping(
        payload,
        required={"k1", "b"},
        context="bm25",
    )
    k1 = _finite_number(values["k1"], field="bm25.k1")
    b = _finite_number(values["b"], field="bm25.b")
    if k1 <= 0:
        raise ConfigError("bm25.k1 must be positive")
    if not 0 <= b <= 1:
        raise ConfigError("bm25.b must be in [0, 1]")
    return BM25Config(k1=k1, b=b)


def _parse_recovery_store(payload: Any) -> RecoveryStoreConfig:
    values = strict_mapping(
        payload,
        required={"index_dtype", "value_dtype"},
        context="recovery_store",
    )
    if values["index_dtype"] != "int16":
        raise ConfigError("recovery_store.index_dtype must be int16")
    if values["value_dtype"] != "float16":
        raise ConfigError("recovery_store.value_dtype must be float16")
    return RecoveryStoreConfig(index_dtype="int16", value_dtype="float16")


def _finite_number(value: Any, *, field: str) -> float:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(float(value))
    ):
        raise ConfigError(f"{field} must be a finite number")
    return float(value)


__all__ = [
    "AggregationConfig",
    "BM25Config",
    "BUILD_INDEX_SCHEMA",
    "BuildIndexConfig",
    "RecoveryStoreConfig",
    "load_build_index_config",
]
