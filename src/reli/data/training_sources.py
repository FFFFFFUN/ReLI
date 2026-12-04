"""Registry and lazy loaders for ReLI's public training sources.

The paper training mixture contains sixteen logical sources drawn from four
public Hugging Face datasets.  This module records that scientific identity
without assuming a cache directory or embedding local filesystem paths in
artifacts.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Mapping, Protocol


COLPALI_TRAIN_DATASET = "vidore/colpali_train_set"
VISRAG_IN_DOMAIN_DATASET = "openbmb/VisRAG-Ret-Train-In-domain-data"
VISRAG_SYNTHETIC_DATASET = "openbmb/VisRAG-Ret-Train-Synthetic-data"
VDR_MULTILINGUAL_DATASET = "llamaindex/vdr-multilingual-train"

PUBLIC_TRAINING_DATASETS: Mapping[str, str] = MappingProxyType(
    {
        "colpali": COLPALI_TRAIN_DATASET,
        "visrag_in_domain": VISRAG_IN_DOMAIN_DATASET,
        "visrag_synthetic": VISRAG_SYNTHETIC_DATASET,
        "vdr_multilingual": VDR_MULTILINGUAL_DATASET,
    }
)


class RowDataset(Protocol):
    """Minimal random-access dataset interface consumed by sampling."""

    def __len__(self) -> int: ...

    def __getitem__(self, index: int) -> Mapping[str, Any]: ...


class TrainingSourceError(RuntimeError):
    """Raised when a registered training source cannot be loaded safely."""


@dataclass(frozen=True, slots=True)
class TrainingSourceSpec:
    """One logical component of the paper training mixture."""

    name: str
    dataset_id: str
    split: str
    page_quota: int
    config_name: str | None = None
    filter_column: str | None = None
    filter_value: str | None = None
    query_column: str = "query"
    image_column: str = "image"

    def __post_init__(self) -> None:
        for field_name, value in (
            ("name", self.name),
            ("dataset_id", self.dataset_id),
            ("split", self.split),
            ("query_column", self.query_column),
            ("image_column", self.image_column),
        ):
            if not isinstance(value, str) or not value:
                raise ValueError(f"{field_name} must be a nonempty string")
        if int(self.page_quota) <= 0:
            raise ValueError("page_quota must be positive")
        if (self.filter_column is None) != (self.filter_value is None):
            raise ValueError("filter_column and filter_value must be set together")


@dataclass(frozen=True, slots=True)
class TrainingDatasetIdentity:
    """Portable identity of the exact row view passed to sampling."""

    source_name: str
    dataset_id: str
    dataset_revision: str | None
    dataset_fingerprint: str | None
    config_name: str | None
    split: str
    row_count: int
    page_quota: int
    query_column: str
    image_column: str
    filter_column: str | None
    filter_value: str | None

    def __post_init__(self) -> None:
        if not self.dataset_revision and not self.dataset_fingerprint:
            raise ValueError("dataset revision or fingerprint is required")
        if int(self.row_count) < 0:
            raise ValueError("row_count must be nonnegative")

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-compatible identity metadata without local paths."""

        return {
            "source_name": self.source_name,
            "dataset_id": self.dataset_id,
            "dataset_revision": self.dataset_revision,
            "dataset_fingerprint": self.dataset_fingerprint,
            "config_name": self.config_name,
            "split": self.split,
            "row_count": self.row_count,
            "page_quota": self.page_quota,
            "query_column": self.query_column,
            "image_column": self.image_column,
            "filter_column": self.filter_column,
            "filter_value": self.filter_value,
        }


@dataclass(frozen=True, slots=True)
class LoadedTrainingSource:
    """A registered row view and its portable scientific identity."""

    rows: RowDataset
    identity: TrainingDatasetIdentity

    def sampling_kwargs(self) -> dict[str, Any]:
        """Arguments shared with :func:`reli.data.sampling.build_sampling_plan`."""

        return {
            "source_name": self.identity.source_name,
            "dataset_id": self.identity.dataset_id,
            "dataset_revision": self.identity.dataset_revision,
            "dataset_fingerprint": self.identity.dataset_fingerprint,
            "target_pages": self.identity.page_quota,
            "query_key": self.identity.query_column,
            "image_key": self.identity.image_column,
        }


_SOURCES = (
    TrainingSourceSpec(
        "colpali__pdf",
        COLPALI_TRAIN_DATASET,
        "train",
        8_000,
        filter_column="source",
        filter_value="pdf",
    ),
    TrainingSourceSpec(
        "colpali__docvqa",
        COLPALI_TRAIN_DATASET,
        "train",
        6_000,
        filter_column="source",
        filter_value="docvqa",
    ),
    TrainingSourceSpec(
        "colpali__tatdqa",
        COLPALI_TRAIN_DATASET,
        "train",
        5_000,
        filter_column="source",
        filter_value="tatdqa",
    ),
    TrainingSourceSpec(
        "colpali__infographic_vqa",
        COLPALI_TRAIN_DATASET,
        "train",
        5_000,
        filter_column="source",
        filter_value="Infographic-VQA",
    ),
    TrainingSourceSpec(
        "colpali__arxiv_qa",
        COLPALI_TRAIN_DATASET,
        "train",
        5_000,
        filter_column="source",
        filter_value="arxiv_qa",
    ),
    TrainingSourceSpec(
        "visrag_indomain__PlotQA",
        VISRAG_IN_DOMAIN_DATASET,
        "train",
        3_000,
        filter_column="source",
        filter_value="PlotQA",
    ),
    TrainingSourceSpec(
        "visrag_indomain__ArxivQA",
        VISRAG_IN_DOMAIN_DATASET,
        "train",
        1_000,
        filter_column="source",
        filter_value="ArxivQA",
    ),
    TrainingSourceSpec(
        "visrag_indomain__InfoVQA",
        VISRAG_IN_DOMAIN_DATASET,
        "train",
        1_000,
        filter_column="source",
        filter_value="InfoVQA",
    ),
    TrainingSourceSpec(
        "visrag_indomain__MP-DocVQA",
        VISRAG_IN_DOMAIN_DATASET,
        "train",
        1_000,
        filter_column="source",
        filter_value="MP-DocVQA",
    ),
    TrainingSourceSpec(
        "visrag_indomain__SlideVQA",
        VISRAG_IN_DOMAIN_DATASET,
        "train",
        4_000,
        filter_column="source",
        filter_value="SlideVQA",
    ),
    TrainingSourceSpec(
        "visrag_indomain__ChartQA",
        VISRAG_IN_DOMAIN_DATASET,
        "train",
        2_000,
        filter_column="source",
        filter_value="ChartQA",
    ),
    TrainingSourceSpec(
        "visrag_synthetic__NeurIPS",
        VISRAG_SYNTHETIC_DATASET,
        "NeurIPS_Papers",
        1_000,
    ),
    TrainingSourceSpec(
        "visrag_synthetic__Manuallib",
        VISRAG_SYNTHETIC_DATASET,
        "Manuallib",
        5_000,
    ),
    TrainingSourceSpec(
        "visrag_synthetic__Textbooks",
        VISRAG_SYNTHETIC_DATASET,
        "Textbooks",
        4_000,
    ),
    TrainingSourceSpec(
        "visrag_synthetic__ICML",
        VISRAG_SYNTHETIC_DATASET,
        "ICML_Papers",
        1_000,
    ),
    TrainingSourceSpec(
        "vdr__en",
        VDR_MULTILINGUAL_DATASET,
        "train",
        3_000,
        config_name="en",
    ),
)

TRAINING_SOURCES: tuple[TrainingSourceSpec, ...] = _SOURCES
_SOURCE_BY_NAME = MappingProxyType({source.name: source for source in _SOURCES})
_REGISTERED_FILTER = object()


def get_training_source(name: str) -> TrainingSourceSpec:
    """Return one official logical source, failing closed for unknown names."""

    try:
        return _SOURCE_BY_NAME[name]
    except (KeyError, TypeError) as error:
        raise KeyError(f"Unknown ReLI training source: {name!r}") from error


def _dataset_fingerprint(rows: Any) -> str | None:
    value = getattr(rows, "_fingerprint", None)
    if value is None:
        value = getattr(rows, "fingerprint", None)
    return str(value) if value else None


def _derived_filter_fingerprint(
    parent_fingerprint: str | None,
    *,
    column: str,
    value: str,
    selected_rows: tuple[int, ...],
) -> str | None:
    if parent_fingerprint is None:
        return None
    payload = {
        "parent": parent_fingerprint,
        "filter_column": column,
        "filter_value": value,
        "selected_rows": selected_rows,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


class _IndexedRows:
    """Random-access filtered view for synthetic or lightweight datasets."""

    def __init__(
        self,
        rows: RowDataset,
        indices: tuple[int, ...],
        fingerprint: str | None,
    ) -> None:
        self._rows = rows
        self._indices = indices
        self._fingerprint = fingerprint

    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, index: int) -> Mapping[str, Any]:
        return self._rows[self._indices[index]]


def _filter_rows(
    rows: RowDataset,
    *,
    column: str | None,
    value: str | None,
) -> RowDataset:
    if column is None:
        return rows
    if value is None:
        raise ValueError("a configured filter requires a value")

    filter_method = getattr(rows, "filter", None)
    if callable(filter_method):
        try:
            return filter_method(lambda row: row[column] == value)
        except Exception as error:
            raise TrainingSourceError(
                f"Could not filter source column {column!r}"
            ) from error

    selected: list[int] = []
    try:
        for index in range(len(rows)):
            if rows[index][column] == value:
                selected.append(index)
    except Exception as error:
        raise TrainingSourceError(
            f"Could not filter source column {column!r}"
        ) from error
    selected_rows = tuple(selected)
    fingerprint = _derived_filter_fingerprint(
        _dataset_fingerprint(rows),
        column=column,
        value=value,
        selected_rows=selected_rows,
    )
    return _IndexedRows(rows, selected_rows, fingerprint)


def _select_local_split(loaded: Any, split: str) -> RowDataset:
    if isinstance(loaded, Mapping):
        if split not in loaded:
            raise TrainingSourceError(
                f"Local dataset does not contain registered split {split!r}"
            )
        return loaded[split]
    return loaded


def _validate_columns(rows: RowDataset, spec: TrainingSourceSpec) -> None:
    if len(rows) == 0:
        raise TrainingSourceError(
            f"Registered training source {spec.name!r} contains no rows"
        )
    columns = getattr(rows, "column_names", None)
    if isinstance(columns, (list, tuple, set)):
        missing = {
            spec.query_column,
            spec.image_column,
        } - set(columns)
        if missing:
            raise TrainingSourceError(
                f"Training source is missing columns: {sorted(missing)}"
            )
        return
    try:
        first = rows[0]
        missing = {
            spec.query_column,
            spec.image_column,
        } - set(first)
    except Exception as error:
        raise TrainingSourceError("Could not inspect training source rows") from error
    if missing:
        raise TrainingSourceError(
            f"Training source is missing columns: {sorted(missing)}"
        )


def load_training_source(
    name: str,
    *,
    local_path: str | Path | None = None,
    revision: str | None = None,
    query_column: str | None = None,
    image_column: str | None = None,
    source_filter: tuple[str, str] | None | object = _REGISTERED_FILTER,
    load_dataset_fn: Callable[..., Any] | None = None,
    load_from_disk_fn: Callable[[str], Any] | None = None,
) -> LoadedTrainingSource:
    """Load one official logical source from the Hub or ``load_from_disk``.

    Omitting ``source_filter`` uses the registered paper filter. Passing
    ``None`` disables filtering, while ``(column, value)`` supplies an
    explicit schema override. Local paths affect loading only and are never
    included in the returned portable identity.
    """

    registered = get_training_source(name)
    filter_column = registered.filter_column
    filter_value = registered.filter_value
    if source_filter is not _REGISTERED_FILTER:
        if source_filter is None:
            filter_column = None
            filter_value = None
        else:
            if (
                not isinstance(source_filter, tuple)
                or len(source_filter) != 2
                or not all(isinstance(value, str) and value for value in source_filter)
            ):
                raise ValueError(
                    "source_filter must be None or a pair of nonempty strings"
                )
            filter_column, filter_value = source_filter
    spec = replace(
        registered,
        query_column=(
            registered.query_column if query_column is None else query_column
        ),
        image_column=(
            registered.image_column if image_column is None else image_column
        ),
        filter_column=filter_column,
        filter_value=filter_value,
    )

    if local_path is None:
        if load_dataset_fn is None:
            try:
                from datasets import load_dataset as load_dataset_fn
            except ImportError as error:
                raise TrainingSourceError(
                    "Hugging Face datasets is required to load training sources"
                ) from error
        load_kwargs: dict[str, Any] = {"split": spec.split}
        if spec.config_name is not None:
            load_kwargs["name"] = spec.config_name
        if revision is not None:
            load_kwargs["revision"] = revision
        try:
            rows = load_dataset_fn(spec.dataset_id, **load_kwargs)
        except Exception as error:
            raise TrainingSourceError(
                f"Could not load registered dataset {spec.dataset_id!r}"
            ) from error
    else:
        if load_from_disk_fn is None:
            try:
                from datasets import load_from_disk as load_from_disk_fn
            except ImportError as error:
                raise TrainingSourceError(
                    "Hugging Face datasets is required to load local training data"
                ) from error
        try:
            loaded = load_from_disk_fn(str(Path(local_path)))
            rows = _select_local_split(loaded, spec.split)
        except TrainingSourceError:
            raise
        except Exception as error:
            raise TrainingSourceError("Could not load local training dataset") from error

    rows = _filter_rows(
        rows,
        column=spec.filter_column,
        value=spec.filter_value,
    )
    _validate_columns(rows, spec)
    fingerprint = _dataset_fingerprint(rows)
    try:
        identity = TrainingDatasetIdentity(
            source_name=spec.name,
            dataset_id=spec.dataset_id,
            dataset_revision=str(revision) if revision else None,
            dataset_fingerprint=fingerprint,
            config_name=spec.config_name,
            split=spec.split,
            row_count=len(rows),
            page_quota=spec.page_quota,
            query_column=spec.query_column,
            image_column=spec.image_column,
            filter_column=spec.filter_column,
            filter_value=spec.filter_value,
        )
    except ValueError as error:
        raise TrainingSourceError(
            "Loaded source lacks both a dataset revision and fingerprint"
        ) from error
    return LoadedTrainingSource(rows=rows, identity=identity)


__all__ = [
    "COLPALI_TRAIN_DATASET",
    "LoadedTrainingSource",
    "PUBLIC_TRAINING_DATASETS",
    "TRAINING_SOURCES",
    "TrainingDatasetIdentity",
    "TrainingSourceError",
    "TrainingSourceSpec",
    "VDR_MULTILINGUAL_DATASET",
    "VISRAG_IN_DOMAIN_DATASET",
    "VISRAG_SYNTHETIC_DATASET",
    "get_training_source",
    "load_training_source",
]
