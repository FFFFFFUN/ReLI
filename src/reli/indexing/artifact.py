"""Versioned artifact format for ReLI's page-level sparse index."""

from __future__ import annotations

import hashlib
import json
import os
import struct
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Mapping, Sequence

import numpy as np

from reli.data.artifacts import atomic_json_dump, canonical_sha256
from reli.indexing.bm25 import CsrBm25Index


SPARSE_INDEX_SCHEMA = "reli.sparse_index.v1"
MANIFEST_FILE = "manifest.json"
STATUS_FILE = "status.json"
SUCCESS_FILE = "_SUCCESS"

_ARRAY_FILES = {
    "offsets": "offsets.npy",
    "posting_document_indices": "posting_document_indices.npy",
    "term_frequencies": "term_frequencies.npy",
    "document_frequencies": "document_frequencies.npy",
    "inverse_document_frequencies": "inverse_document_frequencies.npy",
    "document_lengths": "document_lengths.npy",
}
_DOCUMENT_IDS_FILE = "document_ids.json"
_ALL_DATA_FILES = {*_ARRAY_FILES.values(), _DOCUMENT_IDS_FILE}


@dataclass(frozen=True, slots=True)
class SparseIndexConfig:
    """Scientific configuration of the persisted candidate index."""

    dictionary_size: int
    backend: str = "csr_bm25"
    score_model: str = "bm25"
    k1: float = 1.5
    b: float = 0.75

    def __post_init__(self) -> None:
        if (
            not isinstance(self.dictionary_size, int)
            or isinstance(self.dictionary_size, bool)
            or self.dictionary_size <= 0
        ):
            raise ValueError("dictionary_size must be a positive integer")
        if self.backend != "csr_bm25" or self.score_model != "bm25":
            raise ValueError("only the formal csr_bm25 backend is supported")
        if not np.isfinite(self.k1) or self.k1 < 0:
            raise ValueError("k1 must be finite and nonnegative")
        if not np.isfinite(self.b) or not 0 <= self.b <= 1:
            raise ValueError("b must be finite and in [0, 1]")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class IndexFile:
    """One checksummed file inside a sparse-index artifact."""

    path: str
    sha256: str
    size_bytes: int

    def __post_init__(self) -> None:
        _validate_relative_path(self.path, field="file.path")
        _validate_hash(self.sha256, field="file.sha256")
        if (
            not isinstance(self.size_bytes, int)
            or isinstance(self.size_bytes, bool)
            or self.size_bytes < 0
        ):
            raise ValueError("file.size_bytes must be nonnegative")

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "IndexFile":
        return cls(**dict(payload))


@dataclass(frozen=True)
class SparseIndexManifest:
    """Portable identity and integrity metadata for one sparse index."""

    source_bows_sha256: str
    config: Mapping[str, Any]
    counts: Mapping[str, int]
    files: Mapping[str, Mapping[str, Any]]
    semantic_config_hash: str
    schema: str = SPARSE_INDEX_SCHEMA
    artifact_type: str = "page_sparse_index"

    def __post_init__(self) -> None:
        if (
            self.schema != SPARSE_INDEX_SCHEMA
            or self.artifact_type != "page_sparse_index"
        ):
            raise ValueError("unsupported sparse-index artifact schema")
        _validate_hash(
            self.source_bows_sha256, field="source_bows_sha256"
        )
        _validate_hash(
            self.semantic_config_hash, field="semantic_config_hash"
        )
        try:
            canonical_config = SparseIndexConfig(
                **dict(self.config)
            ).to_dict()
        except (TypeError, ValueError) as error:
            raise ValueError("invalid sparse-index config") from error
        if dict(self.config) != canonical_config:
            raise ValueError("sparse-index config is not canonical")
        required_counts = {
            "documents",
            "postings",
            "active_features",
        }
        if set(self.counts) != required_counts or any(
            not isinstance(value, int)
            or isinstance(value, bool)
            or value < 0
            for value in self.counts.values()
        ):
            raise ValueError("invalid sparse-index counts")
        if set(self.files) != _ALL_DATA_FILES:
            raise ValueError("sparse-index file set is incomplete")
        for key, payload in self.files.items():
            entry = IndexFile.from_dict(payload)
            if entry.path != key:
                raise ValueError("sparse-index file key and path differ")
        expected = canonical_sha256(self.semantic_payload())
        if self.semantic_config_hash != expected:
            raise ValueError("sparse-index semantic_config_hash mismatch")
        _validate_portable(self.to_dict())

    def semantic_payload(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "artifact_type": self.artifact_type,
            "source_bows_sha256": self.source_bows_sha256,
            "config": dict(self.config),
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def create(
        cls,
        *,
        source_bows_sha256: str,
        config: SparseIndexConfig,
        counts: Mapping[str, int],
        files: Mapping[str, IndexFile],
    ) -> "SparseIndexManifest":
        payload = {
            "schema": SPARSE_INDEX_SCHEMA,
            "artifact_type": "page_sparse_index",
            "source_bows_sha256": source_bows_sha256,
            "config": config.to_dict(),
        }
        return cls(
            source_bows_sha256=source_bows_sha256,
            config=config.to_dict(),
            counts=dict(counts),
            files={
                key: asdict(value) for key, value in files.items()
            },
            semantic_config_hash=canonical_sha256(payload),
        )

    @classmethod
    def from_dict(
        cls, payload: Mapping[str, Any]
    ) -> "SparseIndexManifest":
        return cls(**dict(payload))


def hash_page_bows(
    document_ids: Sequence[str],
    page_bows: Sequence[Mapping[int, float]],
) -> str:
    """Hash ordered page identifiers and their active sparse weights."""

    if len(document_ids) != len(page_bows):
        raise ValueError("document_ids and page_bows must have equal length")
    digest = hashlib.sha256()
    digest.update(b"reli.page_bows.v1\0")
    for document_id, bow in zip(document_ids, page_bows):
        encoded = str(document_id).encode("utf-8")
        if not encoded:
            raise ValueError("document identifiers must be nonempty")
        digest.update(struct.pack("<Q", len(encoded)))
        digest.update(encoded)
        active: list[tuple[int, float]] = []
        for feature_raw, weight_raw in bow.items():
            feature = int(feature_raw)
            weight = float(weight_raw)
            if not np.isfinite(weight):
                raise ValueError("page feature weights must be finite")
            if weight > 0:
                active.append((feature, weight))
        active.sort(key=lambda item: item[0])
        digest.update(struct.pack("<Q", len(active)))
        for feature, weight in active:
            digest.update(struct.pack("<qd", feature, weight))
    return digest.hexdigest()


def build_sparse_index(
    root: str | Path,
    *,
    document_ids: Sequence[str],
    page_bows: Sequence[Mapping[int, float]],
    config: SparseIndexConfig,
    resume: bool = False,
    overwrite: bool = False,
) -> tuple[CsrBm25Index, SparseIndexManifest]:
    """Build and atomically commit a portable sparse-index artifact."""

    if resume and overwrite:
        raise ValueError("resume and overwrite are mutually exclusive")
    root = Path(root)
    if root.is_symlink():
        raise ValueError("sparse-index output must not be a symlink")
    source_hash = hash_page_bows(document_ids, page_bows)
    desired_hash = canonical_sha256(
        {
            "schema": SPARSE_INDEX_SCHEMA,
            "artifact_type": "page_sparse_index",
            "source_bows_sha256": source_hash,
            "config": config.to_dict(),
        }
    )
    if root.exists() and any(root.iterdir()):
        if resume and _looks_complete(root):
            index, manifest = load_sparse_index(root)
            if manifest.semantic_config_hash != desired_hash:
                raise ValueError(
                    "completed sparse index has a different scientific identity"
                )
            return index, manifest
        if not overwrite:
            raise FileExistsError(
                f"sparse-index output is not empty: {root}"
            )
        _remove_owned_files(root)

    root.mkdir(parents=True, exist_ok=True)
    (root / SUCCESS_FILE).unlink(missing_ok=True)
    _write_status(root, state="BUILDING", semantic_hash=desired_hash)
    try:
        index = CsrBm25Index.from_page_bows(
            document_ids=document_ids,
            page_bows=page_bows,
            dictionary_size=config.dictionary_size,
            k1=config.k1,
            b=config.b,
        )
        arrays = {
            "offsets": index.offsets,
            "posting_document_indices": index.posting_document_indices,
            "term_frequencies": index.term_frequencies,
            "document_frequencies": index.document_frequencies,
            "inverse_document_frequencies": (
                index.inverse_document_frequencies
            ),
            "document_lengths": index.document_lengths,
        }
        for key, array in arrays.items():
            _atomic_numpy_save(root / _ARRAY_FILES[key], array)
        atomic_json_dump(
            list(index.document_ids), root / _DOCUMENT_IDS_FILE
        )
        file_records = {
            path: _file_record(root / path) for path in _ALL_DATA_FILES
        }
        manifest = SparseIndexManifest.create(
            source_bows_sha256=source_hash,
            config=config,
            counts={
                "documents": index.number_of_documents,
                "postings": index.number_of_postings,
                "active_features": int(
                    np.count_nonzero(index.document_frequencies)
                ),
            },
            files=file_records,
        )
        if manifest.semantic_config_hash != desired_hash:
            raise AssertionError("internal sparse-index identity mismatch")
        atomic_json_dump(manifest.to_dict(), root / MANIFEST_FILE)
        _write_status(
            root,
            state="COMPLETE",
            semantic_hash=manifest.semantic_config_hash,
        )
        _atomic_text(
            root / SUCCESS_FILE,
            f"{manifest.semantic_config_hash}\n",
        )
        return index, manifest
    except BaseException:
        _write_status(root, state="FAILED", semantic_hash=desired_hash)
        (root / SUCCESS_FILE).unlink(missing_ok=True)
        raise


def load_sparse_index(
    root: str | Path,
    *,
    memory_map: bool = True,
) -> tuple[CsrBm25Index, SparseIndexManifest]:
    """Load a completed artifact after validating identity and checksums."""

    root = Path(root)
    if root.is_symlink():
        raise ValueError("refusing to load a sparse index through a symlink")
    if not root.is_dir():
        raise FileNotFoundError(f"sparse-index artifact does not exist: {root}")
    metadata_paths: dict[str, Path] = {}
    for name in (SUCCESS_FILE, MANIFEST_FILE, STATUS_FILE):
        candidate = root / name
        if not candidate.is_file():
            raise FileNotFoundError(
                f"incomplete sparse-index artifact: missing {name}"
            )
        metadata_paths[name] = _safe_artifact_file(root, name)
    success_path = metadata_paths[SUCCESS_FILE]
    manifest_path = metadata_paths[MANIFEST_FILE]
    status_path = metadata_paths[STATUS_FILE]
    manifest = SparseIndexManifest.from_dict(
        json.loads(manifest_path.read_text(encoding="utf-8"))
    )
    status = json.loads(status_path.read_text(encoding="utf-8"))
    if (
        status
        != {
            "schema": SPARSE_INDEX_SCHEMA,
            "state": "COMPLETE",
            "semantic_config_hash": manifest.semantic_config_hash,
        }
    ):
        raise ValueError("sparse-index status is not complete or compatible")
    success_hash = success_path.read_text(encoding="utf-8").strip()
    if success_hash != manifest.semantic_config_hash:
        raise ValueError("sparse-index success marker is incompatible")

    payload_paths: dict[str, Path] = {}
    for key, payload in manifest.files.items():
        entry = IndexFile.from_dict(payload)
        path = _safe_artifact_file(root, entry.path)
        if path.stat().st_size != entry.size_bytes:
            raise ValueError(f"sparse-index file size mismatch: {entry.path}")
        if _sha256_file(path) != entry.sha256:
            raise ValueError(f"sparse-index checksum mismatch: {entry.path}")
        if key != entry.path:
            raise ValueError("sparse-index file mapping is inconsistent")
        payload_paths[entry.path] = path

    mmap_mode = "r" if memory_map else None
    arrays = {
        key: np.load(
            payload_paths[relative],
            allow_pickle=False,
            mmap_mode=mmap_mode,
        )
        for key, relative in _ARRAY_FILES.items()
    }
    document_ids_payload = json.loads(
        payload_paths[_DOCUMENT_IDS_FILE].read_text(encoding="utf-8")
    )
    if not isinstance(document_ids_payload, list) or not all(
        isinstance(value, str) for value in document_ids_payload
    ):
        raise ValueError("document_ids.json must contain a string list")
    config = SparseIndexConfig(**dict(manifest.config))
    index = CsrBm25Index(
        dictionary_size=config.dictionary_size,
        document_ids=document_ids_payload,
        offsets=arrays["offsets"],
        posting_document_indices=arrays[
            "posting_document_indices"
        ],
        term_frequencies=arrays["term_frequencies"],
        document_frequencies=arrays["document_frequencies"],
        inverse_document_frequencies=arrays[
            "inverse_document_frequencies"
        ],
        document_lengths=arrays["document_lengths"],
        average_document_length=(
            float(np.mean(arrays["document_lengths"]))
            if arrays["document_lengths"].size
            else 0.0
        ),
        k1=config.k1,
        b=config.b,
    )
    expected_counts = {
        "documents": index.number_of_documents,
        "postings": index.number_of_postings,
        "active_features": int(
            np.count_nonzero(index.document_frequencies)
        ),
    }
    if dict(manifest.counts) != expected_counts:
        raise ValueError("sparse-index counts do not match its arrays")
    return index, manifest


def _file_record(path: Path) -> IndexFile:
    return IndexFile(
        path=path.name,
        sha256=_sha256_file(path),
        size_bytes=path.stat().st_size,
    )


def _safe_artifact_file(root: Path, relative: str) -> Path:
    """Resolve one regular artifact file without following symlinks."""

    _validate_relative_path(relative, field="artifact file")
    candidate = root / relative
    if candidate.is_symlink():
        raise ValueError(
            f"sparse-index artifact file must not be a symlink: {relative}"
        )
    if not candidate.is_file():
        raise FileNotFoundError(
            f"sparse-index artifact file is missing: {relative}"
        )
    resolved_root = root.resolve(strict=True)
    resolved_candidate = candidate.resolve(strict=True)
    try:
        resolved_candidate.relative_to(resolved_root)
    except ValueError as error:
        raise ValueError(
            f"sparse-index artifact file escapes its root: {relative}"
        ) from error
    return candidate


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_numpy_save(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            np.save(handle, array, allow_pickle=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _atomic_text(path: Path, value: str) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _write_status(root: Path, *, state: str, semantic_hash: str) -> None:
    if state not in {"BUILDING", "COMPLETE", "FAILED"}:
        raise ValueError("invalid sparse-index state")
    atomic_json_dump(
        {
            "schema": SPARSE_INDEX_SCHEMA,
            "state": state,
            "semantic_config_hash": semantic_hash,
        },
        root / STATUS_FILE,
    )


def _looks_complete(root: Path) -> bool:
    return all(
        (root / name).is_file()
        for name in (MANIFEST_FILE, STATUS_FILE, SUCCESS_FILE)
    )


def _remove_owned_files(root: Path) -> None:
    for name in {
        MANIFEST_FILE,
        STATUS_FILE,
        SUCCESS_FILE,
        *_ALL_DATA_FILES,
    }:
        (root / name).unlink(missing_ok=True)


def _validate_hash(value: str, *, field: str) -> None:
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"{field} must be a SHA-256 digest")
    try:
        int(value, 16)
    except ValueError as error:
        raise ValueError(f"{field} must be a SHA-256 digest") from error


def _validate_relative_path(value: str, *, field: str) -> None:
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError(f"{field} must be a POSIX relative path")
    path = PurePosixPath(value)
    if (
        path.is_absolute()
        or any(part in {"", ".", ".."} for part in path.parts)
        or path.as_posix() != value
    ):
        raise ValueError(f"{field} must remain inside the artifact root")


def _validate_portable(value: Any, *, location: str = "manifest") -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            _validate_portable(child, location=f"{location}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            _validate_portable(child, location=f"{location}[{index}]")
    elif isinstance(value, str) and (
        Path(value).is_absolute() or PureWindowsPath(value).is_absolute()
    ):
        raise ValueError(f"{location} contains an absolute path")
