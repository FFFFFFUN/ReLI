"""Portable, memory-mapped dense page embeddings for serving.

The source ``reli.embedding.v1`` artifact remains the canonical extraction
output.  This module derives a serving-only corpus store from its page
embeddings: every page-token vector is L2-normalized, converted to FP16, and
written once in corpus order.  Query embeddings are deliberately excluded.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from reli.data.artifacts import canonical_sha256
from reli.data.readers import ShardedEmbeddingReader


DENSE_STORE_SCHEMA = "reli.dense_page_store.v1"
MANIFEST_FILE = "manifest.json"
STATUS_FILE = "status.json"
SUCCESS_FILE = "_SUCCESS"
PAGE_IDS_FILE = "page_ids.json"
PAGE_OFFSETS_FILE = "page_offsets.i64.bin"
EMBEDDINGS_FILE = "embeddings.f16.bin"

_FLOAT16_DTYPE = np.dtype("<f2")
_INT64_DTYPE = np.dtype("<i8")
_PAYLOAD_FILES = (
    PAGE_IDS_FILE,
    PAGE_OFFSETS_FILE,
    EMBEDDINGS_FILE,
)
_ALL_FILES = {
    MANIFEST_FILE,
    STATUS_FILE,
    SUCCESS_FILE,
    *_PAYLOAD_FILES,
}
_MANIFEST_FIELDS = {
    "schema",
    "artifact_type",
    "layout",
    "endianness",
    "embedding_dtype",
    "offset_dtype",
    "normalization",
    "source_embedding_semantic_hash",
    "input_dim",
    "page_count",
    "token_count",
    "page_ids_sha256",
    "artifact_identity",
    "files",
}


def build_dense_page_store(
    root: str | Path,
    source: ShardedEmbeddingReader,
    *,
    page_batch_size: int = 32,
) -> dict[str, Any]:
    """Build a completed normalized FP16 dense-page serving artifact.

    Pages are read from a completed :class:`ShardedEmbeddingReader` in bounded
    batches.  Their order and token order are preserved exactly.  The
    destination is committed atomically and must not already exist.
    """

    if not isinstance(source, ShardedEmbeddingReader):
        raise TypeError("source must be a completed ShardedEmbeddingReader")
    if (
        not isinstance(page_batch_size, int)
        or isinstance(page_batch_size, bool)
        or page_batch_size <= 0
    ):
        raise ValueError("page_batch_size must be a positive integer")
    destination = Path(root)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"dense-page destination exists: {destination}")
    page_ids = tuple(source.page_ids)
    if not page_ids:
        raise ValueError("dense-page source contains no pages")
    if any(not isinstance(page_id, str) or not page_id for page_id in page_ids):
        raise ValueError("dense-page source contains an invalid page ID")
    if len(set(page_ids)) != len(page_ids):
        raise ValueError("dense-page source contains duplicate page IDs")

    input_dim = int(source.manifest.backbone["embed_dim"])
    if input_dim <= 0:
        raise ValueError("source input dimension must be positive")
    source_hash = str(source.manifest.semantic_config_hash)
    _validate_sha256(
        source_hash,
        field="source_embedding_semantic_hash",
    )

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=destination.parent,
        )
    )
    try:
        manifest = _write_dense_page_store(
            temporary,
            source=source,
            page_ids=page_ids,
            input_dim=input_dim,
            source_hash=source_hash,
            page_batch_size=page_batch_size,
        )
        os.replace(temporary, destination)
        _fsync_directory(destination.parent)
        return manifest
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def _write_dense_page_store(
    root: Path,
    *,
    source: ShardedEmbeddingReader,
    page_ids: tuple[str, ...],
    input_dim: int,
    source_hash: str,
    page_batch_size: int,
) -> dict[str, Any]:
    offsets = [0]
    with (root / EMBEDDINGS_FILE).open("wb") as embedding_handle:
        for batch_start in range(0, len(page_ids), page_batch_size):
            pages: list[torch.Tensor] = []
            lengths: list[int] = []
            batch_stop = min(batch_start + page_batch_size, len(page_ids))
            for position in range(batch_start, batch_stop):
                page, _ = source.load_page_at(position)
                _validate_source_page(
                    page,
                    input_dim=input_dim,
                    page_id=page_ids[position],
                )
                pages.append(page.detach().to(device="cpu", dtype=torch.float32))
                lengths.append(int(page.shape[0]))
            batch = torch.cat(pages, dim=0)
            norms = torch.linalg.vector_norm(batch, ord=2, dim=1, keepdim=True)
            if not bool(torch.isfinite(norms).all()):
                raise ValueError("page-token norms must be finite")
            if bool(torch.any(norms <= 0)):
                raise ValueError("zero-norm page-token embeddings cannot be normalized")
            normalized = batch / norms
            packed = normalized.to(torch.float16).contiguous()
            if not bool(torch.isfinite(packed).all()):
                raise ValueError("normalized FP16 page-token embeddings must be finite")
            encoded = packed.numpy().astype(_FLOAT16_DTYPE, copy=False)
            embedding_handle.write(encoded.tobytes(order="C"))
            for length in lengths:
                offsets.append(offsets[-1] + length)
        embedding_handle.flush()
        os.fsync(embedding_handle.fileno())

    _write_json(root / PAGE_IDS_FILE, list(page_ids))
    _write_binary_array(
        root / PAGE_OFFSETS_FILE,
        np.asarray(offsets, dtype=_INT64_DTYPE),
    )
    page_ids_sha256 = _page_ids_sha256(page_ids)
    scientific_identity = {
        "schema": DENSE_STORE_SCHEMA,
        "artifact_type": "normalized_dense_page_store",
        "layout": "contiguous-page-offset-packed",
        "endianness": "little",
        "embedding_dtype": "float16",
        "offset_dtype": "int64",
        "normalization": "l2",
        "source_embedding_semantic_hash": source_hash,
        "input_dim": input_dim,
        "page_count": len(page_ids),
        "token_count": offsets[-1],
        "page_ids_sha256": page_ids_sha256,
    }
    artifact_identity = canonical_sha256(scientific_identity)
    file_rows = {
        name: {
            "path": name,
            "bytes": (root / name).stat().st_size,
            "sha256": _sha256_file(root / name),
        }
        for name in _PAYLOAD_FILES
    }
    manifest = {
        **scientific_identity,
        "artifact_identity": artifact_identity,
        "files": file_rows,
    }
    _write_json(root / MANIFEST_FILE, manifest)
    _write_json(
        root / STATUS_FILE,
        {
            "schema": DENSE_STORE_SCHEMA,
            "status": "COMPLETE",
            "artifact_identity": artifact_identity,
        },
    )
    with (root / SUCCESS_FILE).open("w", encoding="utf-8") as handle:
        handle.write(f"{artifact_identity}\n")
        handle.flush()
        os.fsync(handle.fileno())
    _fsync_directory(root)
    return manifest


def _validate_source_page(
    page: torch.Tensor,
    *,
    input_dim: int,
    page_id: str,
) -> None:
    if (
        not isinstance(page, torch.Tensor)
        or page.ndim != 2
        or page.shape[0] <= 0
        or page.shape[1] != input_dim
    ):
        raise ValueError(
            f"page {page_id!r} must contain a nonempty [tokens, {input_dim}] tensor"
        )
    if not page.is_floating_point():
        raise TypeError(f"page {page_id!r} embeddings must be floating point")
    if not bool(torch.isfinite(page).all()):
        raise ValueError(f"page {page_id!r} contains nonfinite embeddings")


class DensePageStore:
    """Read-only mmap access to normalized FP16 page-token embeddings."""

    def __init__(self, root: str | Path, *, verify_sha256: bool = True) -> None:
        self.root = Path(root)
        if self.root.is_symlink() or not self.root.is_dir():
            raise FileNotFoundError(
                f"dense-page artifact directory is invalid: {self.root}"
            )
        self._validate_root_entries()
        for name in (MANIFEST_FILE, STATUS_FILE, SUCCESS_FILE):
            _require_regular_file(self.root / name, description=name)

        self.manifest = _load_json(self.root / MANIFEST_FILE)
        self._validate_manifest()
        status = _load_json(self.root / STATUS_FILE)
        if not isinstance(status, Mapping) or set(status) != {
            "schema",
            "status",
            "artifact_identity",
        }:
            raise ValueError("dense-page status has an invalid structure")
        success = (self.root / SUCCESS_FILE).read_text(encoding="utf-8").strip()
        if (
            status.get("schema") != DENSE_STORE_SCHEMA
            or status.get("status") != "COMPLETE"
            or status.get("artifact_identity") != self.artifact_identity
            or success != self.artifact_identity
        ):
            raise ValueError("dense-page manifest, status, and _SUCCESS disagree")
        self._validate_files(verify_sha256=bool(verify_sha256))

        page_ids = _load_json(self.root / PAGE_IDS_FILE)
        if (
            not isinstance(page_ids, list)
            or len(page_ids) != self.page_count
            or any(not isinstance(page_id, str) or not page_id for page_id in page_ids)
            or len(set(page_ids)) != len(page_ids)
        ):
            raise ValueError("invalid dense-page identity mapping")
        self.page_ids = tuple(page_ids)
        if _page_ids_sha256(self.page_ids) != self.manifest["page_ids_sha256"]:
            raise ValueError("dense-page identity checksum mismatch")
        self._page_positions = {
            page_id: position for position, page_id in enumerate(self.page_ids)
        }

        self._offsets: np.memmap | None = np.memmap(
            self.root / PAGE_OFFSETS_FILE,
            mode="r",
            dtype=_INT64_DTYPE,
            shape=(self.page_count + 1,),
        )
        if (
            int(self._offsets[0]) != 0
            or int(self._offsets[-1]) != self.token_count
            or bool(np.any(self._offsets[1:] <= self._offsets[:-1]))
        ):
            raise ValueError("invalid dense-page offsets")
        self._embeddings: np.memmap | None = np.memmap(
            self.root / EMBEDDINGS_FILE,
            mode="r",
            dtype=_FLOAT16_DTYPE,
            shape=(self.token_count, self.input_dim),
        )

    def _validate_root_entries(self) -> None:
        names: set[str] = set()
        for path in self.root.iterdir():
            if path.is_symlink():
                raise ValueError(f"dense-page artifact contains a symlink: {path}")
            if not path.is_file():
                raise ValueError(
                    f"dense-page artifact contains a non-file entry: {path}"
                )
            names.add(path.name)
        if names != _ALL_FILES:
            missing = sorted(_ALL_FILES - names)
            unexpected = sorted(names - _ALL_FILES)
            raise FileNotFoundError(
                "dense-page artifact file set is incomplete: "
                f"missing={missing}, unexpected={unexpected}"
            )

    def _validate_manifest(self) -> None:
        manifest = self.manifest
        if not isinstance(manifest, Mapping) or set(manifest) != _MANIFEST_FIELDS:
            raise ValueError("dense-page manifest has an invalid structure")
        expected_constants = {
            "schema": DENSE_STORE_SCHEMA,
            "artifact_type": "normalized_dense_page_store",
            "layout": "contiguous-page-offset-packed",
            "endianness": "little",
            "embedding_dtype": "float16",
            "offset_dtype": "int64",
            "normalization": "l2",
        }
        if any(manifest.get(key) != value for key, value in expected_constants.items()):
            raise ValueError("unsupported dense-page artifact format")
        _validate_sha256(
            manifest.get("source_embedding_semantic_hash"),
            field="source_embedding_semantic_hash",
        )
        _validate_sha256(
            manifest.get("page_ids_sha256"),
            field="page_ids_sha256",
        )
        for field in ("input_dim", "page_count", "token_count"):
            value = manifest.get(field)
            if (
                not isinstance(value, int)
                or isinstance(value, bool)
                or value <= 0
            ):
                raise ValueError(f"dense-page {field} must be a positive integer")
        self.input_dim = int(manifest["input_dim"])
        self.page_count = int(manifest["page_count"])
        self.token_count = int(manifest["token_count"])
        self.source_embedding_semantic_hash = str(
            manifest["source_embedding_semantic_hash"]
        )
        self.artifact_identity = str(manifest.get("artifact_identity", ""))
        _validate_sha256(self.artifact_identity, field="artifact_identity")
        scientific_identity = {
            key: manifest[key]
            for key in (
                "schema",
                "artifact_type",
                "layout",
                "endianness",
                "embedding_dtype",
                "offset_dtype",
                "normalization",
                "source_embedding_semantic_hash",
                "input_dim",
                "page_count",
                "token_count",
                "page_ids_sha256",
            )
        }
        if canonical_sha256(scientific_identity) != self.artifact_identity:
            raise ValueError("dense-page artifact identity mismatch")

    def _validate_files(self, *, verify_sha256: bool) -> None:
        rows = self.manifest.get("files")
        if not isinstance(rows, Mapping) or set(rows) != set(_PAYLOAD_FILES):
            raise ValueError("dense-page manifest has an invalid file allowlist")
        expected_sizes = {
            PAGE_OFFSETS_FILE: (self.page_count + 1) * _INT64_DTYPE.itemsize,
            EMBEDDINGS_FILE: (
                self.token_count * self.input_dim * _FLOAT16_DTYPE.itemsize
            ),
        }
        for name in _PAYLOAD_FILES:
            row = rows[name]
            if not isinstance(row, Mapping) or set(row) != {
                "path",
                "bytes",
                "sha256",
            }:
                raise ValueError(f"invalid dense-page file record: {name}")
            relative = _validate_relative_path(row.get("path"), field=f"files.{name}")
            if relative != name:
                raise ValueError(f"dense-page file record does not match {name}")
            path = _safe_artifact_path(self.root, relative)
            _require_regular_file(path, description=name)
            size = row.get("bytes")
            if (
                not isinstance(size, int)
                or isinstance(size, bool)
                or size < 0
                or size != path.stat().st_size
            ):
                raise ValueError(f"dense-page file size mismatch: {name}")
            if name in expected_sizes and size != expected_sizes[name]:
                raise ValueError(f"dense-page payload shape mismatch: {name}")
            _validate_sha256(row.get("sha256"), field=f"files.{name}.sha256")
            if verify_sha256 and _sha256_file(path) != row["sha256"]:
                raise ValueError(f"dense-page file checksum mismatch: {name}")

    @property
    def serialized_bytes(self) -> int:
        """Total bytes occupied by the complete serialized artifact."""

        return sum((self.root / name).stat().st_size for name in _ALL_FILES)

    def page_position(self, page: str | int) -> int:
        """Resolve a page ID or corpus-order position."""

        if isinstance(page, bool):
            raise TypeError("page must be a page ID or integer position")
        if isinstance(page, int):
            position = page
        elif isinstance(page, str):
            try:
                position = self._page_positions[page]
            except KeyError as error:
                raise KeyError(f"unknown dense-page ID: {page!r}") from error
        else:
            raise TypeError("page must be a page ID or integer position")
        if position < 0 or position >= self.page_count:
            raise IndexError(f"dense-page position out of range: {position}")
        return int(position)

    def load_page(self, page: str | int) -> torch.Tensor:
        """Load one page as a bounded CPU FP16 tensor."""

        position = self.page_position(page)
        offsets, embeddings = self._open_arrays()
        start = int(offsets[position])
        stop = int(offsets[position + 1])
        # Copy only the requested page.  This keeps callers from mutating a
        # read-only mmap while preserving out-of-core corpus access.
        return torch.from_numpy(np.array(embeddings[start:stop], copy=True))

    def load_page_at(self, position: int) -> torch.Tensor:
        """Load one page by its corpus-order position."""

        return self.load_page(position)

    def load_pages(
        self,
        pages: Sequence[str | int],
    ) -> tuple[torch.Tensor, ...]:
        """Load requested pages in order, preserving duplicate requests."""

        return tuple(self.load_page(page) for page in pages)

    def _open_arrays(self) -> tuple[np.memmap, np.memmap]:
        if self._offsets is None or self._embeddings is None:
            raise RuntimeError("dense-page store is closed")
        return self._offsets, self._embeddings

    def close(self) -> None:
        """Close the mmap handles.  Calling ``close`` repeatedly is safe."""

        for name in ("_offsets", "_embeddings"):
            array = getattr(self, name, None)
            if array is not None:
                mmap = getattr(array, "_mmap", None)
                if mmap is not None:
                    mmap.close()
                setattr(self, name, None)

    def __enter__(self) -> "DensePageStore":
        return self

    def __exit__(self, *unused: object) -> None:
        self.close()


def _page_ids_sha256(page_ids: Sequence[str]) -> str:
    return hashlib.sha256(
        json.dumps(
            list(page_ids),
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_sha256(value: object, *, field: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"{field} must be a SHA-256 hex digest")
    try:
        int(value, 16)
    except ValueError as error:
        raise ValueError(f"{field} must be a SHA-256 hex digest") from error
    return value


def _validate_relative_path(value: object, *, field: str) -> str:
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError(f"{field} must be a nonempty POSIX relative path")
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError(f"{field} escapes the artifact root")
    if path.as_posix() != value:
        raise ValueError(f"{field} must be a canonical POSIX path")
    return value


def _safe_artifact_path(root: Path, relative: str) -> Path:
    path = root / _validate_relative_path(relative, field="artifact path")
    resolved = path.resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError as error:
        raise ValueError("artifact path escapes its root") from error
    return path


def _require_regular_file(path: Path, *, description: str) -> None:
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(f"dense-page file is missing: {description}")


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_json(path: Path, payload: Any) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, ensure_ascii=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def _write_binary_array(path: Path, array: np.ndarray) -> None:
    with path.open("wb") as handle:
        handle.write(array.tobytes(order="C"))
        handle.flush()
        os.fsync(handle.fileno())


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


__all__ = [
    "DENSE_STORE_SCHEMA",
    "DensePageStore",
    "build_dense_page_store",
]
