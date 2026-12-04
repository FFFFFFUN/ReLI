"""Portable evaluation-dataset adapters for ReLI.

The public extraction pipeline consumes one small interface regardless of the
source dataset.  Heavy optional dependencies are imported only by the factory
or iterator that needs them, so importing this module does not require
``datasets``, ``pyarrow``, or Pillow.
"""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from io import BytesIO
from numbers import Integral
from pathlib import Path, PureWindowsPath
from typing import Any, Iterable, Iterator, Mapping, Sequence

from .records import PageRecord, QueryRecord, RelevanceJudgment


_PAGE_ID_COLUMNS = ("corpus_id", "corpus-id", "_id")
_QUERY_ID_COLUMNS = ("query_id", "query-id", "_id")
_PAGE_IMAGE_COLUMNS = ("image",)
_QUERY_TEXT_COLUMNS = ("query", "text")
_RELEVANCE_COLUMNS = ("score", "relevance")


class DatasetValidationError(ValueError):
    """Raised when an evaluation dataset violates the retrieval contract."""


@dataclass(frozen=True, slots=True)
class DatasetIdentity:
    """Portable public identity of an evaluation dataset."""

    id: str
    split: str
    revision: str | None = None
    fingerprint: str | None = None
    kind: str = "custom"

    def __post_init__(self) -> None:
        _validate_identity_value(self.id, field="id")
        _validate_identity_value(self.split, field="split")
        if self.kind not in {"vidore", "miracl_vision", "custom"}:
            raise DatasetValidationError(
                "dataset identity kind must be vidore, miracl_vision, or custom"
            )
        if self.revision is not None:
            _validate_identity_value(self.revision, field="revision")
        if self.fingerprint is not None:
            _validate_identity_value(self.fingerprint, field="fingerprint")
        if self.revision is None and self.fingerprint is None:
            raise DatasetValidationError(
                "dataset identity requires a public revision or fingerprint"
            )

    def to_dict(self) -> dict[str, str | None]:
        """Return the only dataset fields written to portable manifests."""

        return {
            "kind": self.kind,
            "id": self.id,
            "split": self.split,
            "revision": self.revision,
            "fingerprint": self.fingerprint,
        }


class RetrievalDataset(ABC):
    """Unified streaming interface used by evaluation embedding extraction."""

    @property
    @abstractmethod
    def identity(self) -> DatasetIdentity:
        """Return a path-free, public dataset identity."""

    @abstractmethod
    def iter_pages(self) -> Iterator[PageRecord]:
        """Yield pages in their stable corpus order."""

    @abstractmethod
    def iter_queries(self) -> Iterator[QueryRecord]:
        """Yield queries in their stable evaluation order."""

    @abstractmethod
    def iter_qrels(self) -> Iterator[RelevanceJudgment]:
        """Yield validated graded relevance judgments."""


class ViDoReBEIRDataset(RetrievalDataset):
    """A ViDoRe dataset represented by BEIR corpus/query/qrels splits."""

    def __init__(
        self,
        *,
        corpus: Any,
        queries: Any,
        qrels: Any,
        dataset_id: str,
        split: str = "test",
        revision: str | None = None,
        fingerprint: str | None = None,
    ) -> None:
        if fingerprint is None:
            fingerprint = _combined_fingerprint(
                corpus=getattr(corpus, "_fingerprint", None),
                queries=getattr(queries, "_fingerprint", None),
                qrels=getattr(qrels, "_fingerprint", None),
            )
        self._identity = DatasetIdentity(
            id=dataset_id,
            split=split,
            revision=revision,
            fingerprint=fingerprint,
            kind="vidore",
        )
        self._corpus = corpus
        self._queries = queries
        self._qrels_source = qrels

        self._page_id_column = _resolve_column(
            corpus, _PAGE_ID_COLUMNS, label="corpus ID"
        )
        self._image_column = _resolve_column(
            corpus, _PAGE_IMAGE_COLUMNS, label="page image"
        )
        self._query_id_column = _resolve_column(
            queries, _QUERY_ID_COLUMNS, label="query ID"
        )
        self._query_text_column = _resolve_column(
            queries, _QUERY_TEXT_COLUMNS, label="query text"
        )
        self._qrels_query_column = _resolve_column(
            qrels, _QUERY_ID_COLUMNS, label="qrels query ID"
        )
        self._qrels_page_column = _resolve_column(
            qrels, _PAGE_ID_COLUMNS, label="qrels page ID"
        )
        self._qrels_score_column = _resolve_column(
            qrels, _RELEVANCE_COLUMNS, label="qrels relevance"
        )

        self._page_ids = _collect_unique_ids(
            corpus, self._page_id_column, label="page"
        )
        self._query_ids = _collect_unique_ids(
            queries, self._query_id_column, label="query"
        )
        self._page_id_set = frozenset(self._page_ids)
        self._query_id_set = frozenset(self._query_ids)
        self._qrels = tuple(
            _validated_qrels(
                qrels,
                query_column=self._qrels_query_column,
                page_column=self._qrels_page_column,
                relevance_column=self._qrels_score_column,
                valid_query_ids=self._query_id_set,
                valid_page_ids=self._page_id_set,
            )
        )

    @property
    def identity(self) -> DatasetIdentity:
        return self._identity

    @classmethod
    def from_huggingface(
        cls,
        dataset_id: str,
        *,
        split: str = "test",
        revision: str | None = None,
        cache_dir: str | Path | None = None,
    ) -> "ViDoReBEIRDataset":
        """Load the three public BEIR configurations from Hugging Face."""

        try:
            from datasets import load_dataset
        except (ImportError, ModuleNotFoundError) as error:
            raise ModuleNotFoundError(
                "ViDoRe loading requires `datasets`. Install the data extra "
                'with `pip install -e ".[data]"`.'
            ) from error

        load_kwargs: dict[str, Any] = {"split": split}
        if revision is not None:
            load_kwargs["revision"] = revision
        if cache_dir is not None:
            load_kwargs["cache_dir"] = str(cache_dir)
        corpus = load_dataset(dataset_id, "corpus", **load_kwargs)
        queries = load_dataset(dataset_id, "queries", **load_kwargs)
        qrels = load_dataset(dataset_id, "qrels", **load_kwargs)
        return cls(
            corpus=corpus,
            queries=queries,
            qrels=qrels,
            dataset_id=dataset_id,
            split=split,
            revision=revision,
        )

    def iter_pages(self) -> Iterator[PageRecord]:
        for position, row in enumerate(_iter_rows(self._corpus, label="corpus")):
            page_id = _strict_id(
                row.get(self._page_id_column),
                field=f"corpus[{position}].{self._page_id_column}",
            )
            _require_ordered_id(page_id, self._page_ids, position, label="page")
            if self._image_column not in row or row[self._image_column] is None:
                raise DatasetValidationError(
                    f"corpus[{position}] has no page image"
                )
            yield PageRecord(page_id=page_id, image=row[self._image_column])

    def iter_queries(self) -> Iterator[QueryRecord]:
        for position, row in enumerate(_iter_rows(self._queries, label="queries")):
            query_id = _strict_id(
                row.get(self._query_id_column),
                field=f"queries[{position}].{self._query_id_column}",
            )
            _require_ordered_id(
                query_id, self._query_ids, position, label="query"
            )
            text = row.get(self._query_text_column)
            if not isinstance(text, str) or not text.strip():
                raise DatasetValidationError(
                    f"queries[{position}].{self._query_text_column} "
                    "must be nonempty text"
                )
            yield QueryRecord(query_id=query_id, text=text)

    def iter_qrels(self) -> Iterator[RelevanceJudgment]:
        yield from self._qrels


class MiraclVisionEnglishDataset(RetrievalDataset):
    """The local Parquet export of the MIRACL-VISION English subset.

    Only ID metadata is materialized at construction.  Page images are decoded
    sequentially, one Parquet row group at a time, during ``iter_pages``.
    """

    _FILENAMES = {
        "corpus": "corpus.parquet",
        "images": "images.parquet",
        "queries": "queries.parquet",
        "qrels": "qrels.parquet",
    }

    def __init__(
        self,
        root: str | Path,
        *,
        dataset_id: str = "nvidia/miracl-vision",
        split: str = "en",
        revision: str | None = None,
        fingerprint: str | None = None,
    ) -> None:
        if split not in {"en", "english"}:
            raise DatasetValidationError(
                "MiraclVisionEnglishDataset supports only the English split"
            )
        root_path = Path(root)
        self._paths = {
            name: root_path / filename for name, filename in self._FILENAMES.items()
        }
        missing = [
            str(path) for path in self._paths.values() if not path.is_file()
        ]
        if missing:
            raise FileNotFoundError(
                "missing MIRACL-VISION Parquet file(s): " + ", ".join(missing)
            )
        if fingerprint is None:
            fingerprint = _parquet_content_fingerprint(self._paths)
        self._identity = DatasetIdentity(
            id=dataset_id,
            split=split,
            revision=revision,
            fingerprint=fingerprint,
            kind="miracl_vision",
        )

        parquet = _import_parquet()
        self._parquet = parquet
        corpus_table = parquet.read_table(
            self._paths["corpus"],
            columns=["_id", "image_id"],
            memory_map=True,
        )
        image_name_table = parquet.read_table(
            self._paths["images"],
            columns=["file_name"],
            memory_map=True,
        )
        corpus_ids = [
            _strict_id(value, field="MIRACL-VISION corpus._id")
            for value in _table_column(corpus_table, "_id")
        ]
        corpus_image_ids = [
            _strict_id(value, field="MIRACL-VISION corpus.image_id")
            for value in _table_column(corpus_table, "image_id")
        ]
        image_names = [
            _strict_id(value, field="MIRACL-VISION images.file_name")
            for value in _table_column(image_name_table, "file_name")
        ]
        _require_unique_nonempty(corpus_ids, label="MIRACL-VISION page")
        _require_unique_nonempty(image_names, label="MIRACL-VISION image")
        if len(corpus_ids) != len(corpus_image_ids) or len(corpus_ids) != len(
            image_names
        ):
            raise DatasetValidationError(
                "MIRACL-VISION corpus and image metadata have different lengths"
            )
        for position, (corpus_image_id, image_name) in enumerate(
            zip(corpus_image_ids, image_names)
        ):
            if corpus_image_id != image_name:
                raise DatasetValidationError(
                    "MIRACL-VISION page/image identity mismatch at row "
                    f"{position}: {corpus_image_id!r} != {image_name!r}"
                )
        self._page_ids = tuple(corpus_ids)
        self._image_names = tuple(image_names)
        self._page_id_set = frozenset(self._page_ids)

        query_table = parquet.read_table(
            self._paths["queries"],
            columns=["_id", "text"],
            memory_map=True,
        )
        query_ids = [
            _strict_id(value, field="MIRACL-VISION queries._id")
            for value in _table_column(query_table, "_id")
        ]
        query_texts = list(_table_column(query_table, "text"))
        if len(query_ids) != len(query_texts):
            raise DatasetValidationError(
                "MIRACL-VISION query IDs and texts have different lengths"
            )
        _require_unique_nonempty(query_ids, label="MIRACL-VISION query")
        self._queries = tuple(
            QueryRecord(
                query_id=query_id,
                text=_strict_text(
                    text, field=f"MIRACL-VISION queries[{position}].text"
                ),
            )
            for position, (query_id, text) in enumerate(
                zip(query_ids, query_texts)
            )
        )
        self._query_id_set = frozenset(query_ids)

        qrels_table = parquet.read_table(
            self._paths["qrels"],
            columns=["query-id", "corpus-id", "score"],
            memory_map=True,
        )
        qrels_rows = _table_rows(
            qrels_table, ("query-id", "corpus-id", "score")
        )
        self._qrels = tuple(
            _validated_qrels(
                qrels_rows,
                query_column="query-id",
                page_column="corpus-id",
                relevance_column="score",
                valid_query_ids=self._query_id_set,
                valid_page_ids=self._page_id_set,
            )
        )

        self._images_file = parquet.ParquetFile(
            self._paths["images"], memory_map=True
        )
        metadata_rows = sum(
            int(self._images_file.metadata.row_group(index).num_rows)
            for index in range(self._images_file.num_row_groups)
        )
        if metadata_rows != len(self._page_ids):
            raise DatasetValidationError(
                "MIRACL-VISION image Parquet metadata row count does not "
                "match corpus metadata"
            )

    @property
    def identity(self) -> DatasetIdentity:
        return self._identity

    def iter_pages(self) -> Iterator[PageRecord]:
        position = 0
        for row_group_index in range(self._images_file.num_row_groups):
            table = self._images_file.read_row_group(
                row_group_index,
                columns=["file_name", "image"],
            )
            for row in _table_rows(table, ("file_name", "image")):
                if position >= len(self._page_ids):
                    raise DatasetValidationError(
                        "MIRACL-VISION images exceed the corpus length"
                    )
                image_name = _strict_id(
                    row["file_name"],
                    field=f"MIRACL-VISION images[{position}].file_name",
                )
                if image_name != self._image_names[position]:
                    raise DatasetValidationError(
                        "MIRACL-VISION image identity changed at row "
                        f"{position}: {image_name!r} != "
                        f"{self._image_names[position]!r}"
                    )
                yield PageRecord(
                    page_id=self._page_ids[position],
                    image=_decode_miracl_image(row["image"]),
                )
                position += 1
        if position != len(self._page_ids):
            raise DatasetValidationError(
                "MIRACL-VISION image iteration ended before the corpus"
            )

    def iter_queries(self) -> Iterator[QueryRecord]:
        yield from self._queries

    def iter_qrels(self) -> Iterator[RelevanceJudgment]:
        yield from self._qrels


def _validate_identity_value(value: str, *, field: str) -> None:
    if not isinstance(value, str) or not value or value != value.strip():
        raise DatasetValidationError(
            f"dataset identity {field} must be a nonempty string"
        )
    if (
        Path(value).is_absolute()
        or PureWindowsPath(value).is_absolute()
        or value.startswith(("./", "../", "~/", "file:"))
        or "\\" in value
    ):
        raise DatasetValidationError(
            f"dataset identity {field} must not contain a local path"
        )


def _strict_id(value: Any, *, field: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or not value.strip()
        or value != value.strip()
    ):
        raise DatasetValidationError(f"{field} must be a nonempty string ID")
    return value


def _strict_text(value: Any, *, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DatasetValidationError(f"{field} must be nonempty text")
    return value


def _strict_relevance(value: Any, *, field: str) -> int:
    if not isinstance(value, Integral) or isinstance(value, bool):
        raise DatasetValidationError(f"{field} must be an integer")
    relevance = int(value)
    if relevance < 0:
        raise DatasetValidationError(f"{field} must be nonnegative")
    return relevance


def _iter_rows(source: Iterable[Any], *, label: str) -> Iterator[Mapping[str, Any]]:
    try:
        iterator = iter(source)
    except TypeError as error:
        raise DatasetValidationError(f"{label} must be iterable") from error
    for position, row in enumerate(iterator):
        if not isinstance(row, Mapping):
            raise DatasetValidationError(
                f"{label}[{position}] must be a mapping"
            )
        yield row


def _available_columns(source: Any) -> tuple[str, ...]:
    column_names = getattr(source, "column_names", None)
    if isinstance(column_names, Sequence) and not isinstance(
        column_names, (str, bytes)
    ):
        return tuple(str(name) for name in column_names)
    try:
        if len(source) > 0:
            first = source[0]
            if isinstance(first, Mapping):
                return tuple(str(name) for name in first)
    except (KeyError, TypeError, AttributeError):
        pass
    return ()


def _resolve_column(source: Any, candidates: Sequence[str], *, label: str) -> str:
    available = _available_columns(source)
    for candidate in candidates:
        if candidate in available:
            return candidate
    raise DatasetValidationError(
        f"{label} column is missing; expected one of {tuple(candidates)}"
    )


def _column_values(source: Any, column: str, *, label: str) -> Iterable[Any]:
    try:
        values = source[column]
    except (KeyError, TypeError, IndexError):
        return (row[column] for row in _iter_rows(source, label=label))
    return values


def _collect_unique_ids(source: Any, column: str, *, label: str) -> tuple[str, ...]:
    values = tuple(
        _strict_id(value, field=f"{label}.{column}")
        for value in _column_values(source, column, label=label)
    )
    _require_unique_nonempty(values, label=label)
    return values


def _require_unique_nonempty(values: Sequence[str], *, label: str) -> None:
    if not values:
        raise DatasetValidationError(f"{label} IDs must not be empty")
    seen: set[str] = set()
    for value in values:
        if value in seen:
            raise DatasetValidationError(f"{label} contains duplicate ID {value!r}")
        seen.add(value)


def _require_ordered_id(
    value: str,
    expected: Sequence[str],
    position: int,
    *,
    label: str,
) -> None:
    if position >= len(expected) or value != expected[position]:
        raise DatasetValidationError(
            f"{label} identity changed during iteration at position {position}"
        )


def _validated_qrels(
    source: Iterable[Any],
    *,
    query_column: str,
    page_column: str,
    relevance_column: str,
    valid_query_ids: frozenset[str],
    valid_page_ids: frozenset[str],
) -> Iterator[RelevanceJudgment]:
    seen: set[tuple[str, str]] = set()
    count = 0
    for position, row in enumerate(_iter_rows(source, label="qrels")):
        query_id = _strict_id(
            row.get(query_column),
            field=f"qrels[{position}].{query_column}",
        )
        page_id = _strict_id(
            row.get(page_column),
            field=f"qrels[{position}].{page_column}",
        )
        relevance = _strict_relevance(
            row.get(relevance_column),
            field=f"qrels[{position}].{relevance_column}",
        )
        if query_id not in valid_query_ids or page_id not in valid_page_ids:
            raise DatasetValidationError(
                "qrels reference unknown IDs at row "
                f"{position}: query={query_id!r}, page={page_id!r}"
            )
        pair = (query_id, page_id)
        if pair in seen:
            raise DatasetValidationError(
                f"qrels contain duplicate query/page pair {pair!r}"
            )
        seen.add(pair)
        count += 1
        yield RelevanceJudgment(
            query_id=query_id,
            page_id=page_id,
            relevance=relevance,
        )
    if count == 0:
        raise DatasetValidationError("qrels must not be empty")


def _combined_fingerprint(**components: Any) -> str | None:
    if any(not isinstance(value, str) or not value for value in components.values()):
        return None
    encoded = json.dumps(
        components,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _parquet_content_fingerprint(paths: Mapping[str, Path]) -> str:
    """Hash a local Parquet export without recording machine-local paths.

    Each file is read sequentially in bounded chunks.  The resulting identity
    is stable across machines and changes whenever any of the four source
    files changes.
    """

    components = {
        name: _file_sha256(path)
        for name, path in sorted(paths.items())
    }
    fingerprint = _combined_fingerprint(**components)
    if fingerprint is None:  # pragma: no cover - hashes are always nonempty
        raise RuntimeError("failed to fingerprint MIRACL-VISION Parquet files")
    return fingerprint


def _file_sha256(path: Path, *, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _import_parquet():
    try:
        import pyarrow.parquet as parquet
    except (ImportError, ModuleNotFoundError) as error:
        raise ModuleNotFoundError(
            "MIRACL-VISION loading requires pyarrow. Install the data extra "
            'with `pip install -e ".[data]"`.'
        ) from error
    return parquet


def _table_column(table: Any, name: str) -> list[Any]:
    try:
        column = table[name]
    except (KeyError, TypeError, IndexError) as error:
        raise DatasetValidationError(
            f"Parquet table is missing required column {name!r}"
        ) from error
    if not hasattr(column, "to_pylist"):
        raise DatasetValidationError(
            f"Parquet column {name!r} does not support to_pylist()"
        )
    return list(column.to_pylist())


def _table_rows(table: Any, columns: Sequence[str]) -> list[dict[str, Any]]:
    values = {column: _table_column(table, column) for column in columns}
    lengths = {len(column_values) for column_values in values.values()}
    if len(lengths) != 1:
        raise DatasetValidationError("Parquet columns have different lengths")
    row_count = lengths.pop() if lengths else 0
    return [
        {column: values[column][position] for column in columns}
        for position in range(row_count)
    ]


def _decode_miracl_image(value: Any) -> Any:
    if hasattr(value, "convert"):
        return value.convert("RGB")
    image_bytes = value.get("bytes") if isinstance(value, Mapping) else None
    image_path = value.get("path") if isinstance(value, Mapping) else None
    if image_bytes is None and isinstance(value, (bytes, bytearray, memoryview)):
        image_bytes = bytes(value)
    try:
        from PIL import Image
    except (ImportError, ModuleNotFoundError) as error:
        raise ModuleNotFoundError(
            "MIRACL-VISION image decoding requires Pillow. Install the data "
            'extra with `pip install -e ".[data]"`.'
        ) from error
    if image_bytes is not None:
        with Image.open(BytesIO(image_bytes)) as image:
            return image.convert("RGB").copy()
    if isinstance(image_path, str) and image_path:
        with Image.open(image_path) as image:
            return image.convert("RGB").copy()
    raise DatasetValidationError(
        "MIRACL-VISION image row has neither image bytes nor an image path"
    )


__all__ = [
    "DatasetIdentity",
    "DatasetValidationError",
    "MiraclVisionEnglishDataset",
    "RetrievalDataset",
    "ViDoReBEIRDataset",
]
