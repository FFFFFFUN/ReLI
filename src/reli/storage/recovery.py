"""Portable storage for ReLI's token-level ``K_r`` recovery codes.

The artifact realizes the recovery side of the dual-budget representation:
candidate pages are gathered in shortlist order, then decoded by Eq. (6) only
when Stage 2 reranks them. Coordinates use signed 16-bit integers and
activation values use IEEE FP16, matching the evaluated serving format.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch


RECOVERY_SCHEMA = "reli.recovery_codes.v1"
MANIFEST_FILE = "manifest.json"
STATUS_FILE = "status.json"
SUCCESS_FILE = "_SUCCESS"
PAGE_IDS_FILE = "page_ids.json"
PAGE_OFFSETS_FILE = "page_offsets.i64.bin"
INDICES_FILE = "indices.i16.bin"
VALUES_FILE = "values.f16.bin"

_INT16_DTYPE = np.dtype("<i2")
_FLOAT16_DTYPE = np.dtype("<f2")
_INT64_DTYPE = np.dtype("<i8")
_PAYLOAD_FILES = (
    PAGE_IDS_FILE,
    PAGE_OFFSETS_FILE,
    INDICES_FILE,
    VALUES_FILE,
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_sha256(payload: Mapping[str, Any]) -> str:
    _validate_portable(payload)
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _validate_portable(value: Any, *, location: str = "metadata") -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{location} keys must be strings")
            _validate_portable(child, location=f"{location}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            _validate_portable(child, location=f"{location}[{index}]")
    elif isinstance(value, str):
        if Path(value).is_absolute() or PureWindowsPath(value).is_absolute():
            raise ValueError(f"{location} contains an absolute path")
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{location} contains a nonfinite number")
    elif value is not None and not isinstance(value, (bool, int, float)):
        raise ValueError(f"{location} contains a non-JSON value")


def _safe_artifact_path(root: Path, relative: str) -> Path:
    if not isinstance(relative, str) or not relative or "\\" in relative:
        raise ValueError(f"invalid artifact path: {relative!r}")
    posix = PurePosixPath(relative)
    if posix.is_absolute() or any(part in {"", ".", ".."} for part in posix.parts):
        raise ValueError(f"artifact path escapes its root: {relative!r}")
    path = (root / relative).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError as error:
        raise ValueError(f"artifact path escapes its root: {relative!r}") from error
    return path


def _write_json(path: Path, payload: Any) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, ensure_ascii=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


@dataclass(frozen=True, slots=True)
class RecoveryCodePage:
    """One page's ``K_r`` codes in their original token and ranked-code order."""

    page_id: str
    indices: torch.Tensor
    values: torch.Tensor


@dataclass(frozen=True, slots=True)
class GatheredRecoveryCodes:
    """Shortlisted recovery codes concatenated in Stage-1 candidate order."""

    page_ids: tuple[str, ...]
    page_positions: tuple[int, ...]
    lengths: tuple[int, ...]
    indices: torch.Tensor
    values: torch.Tensor

    @property
    def token_offsets(self) -> tuple[int, ...]:
        offsets = [0]
        for length in self.lengths:
            offsets.append(offsets[-1] + int(length))
        return tuple(offsets)


def write_recovery_code_store(
    root: str | Path,
    pages: Iterable[RecoveryCodePage],
    *,
    recovery_k: int,
    dictionary_size: int,
    input_dim: int,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Write a completed ``reli.recovery_codes.v1`` artifact atomically.

    The input may contain wider or higher-precision tensors.  Exactly the first
    ``recovery_k`` coordinates and values are serialized, preserving their
    existing order.  The final artifact never records machine-local paths.
    """

    destination = Path(root)
    if destination.exists():
        raise FileExistsError(f"recovery-code destination exists: {destination}")
    k = int(recovery_k)
    latent_count = int(dictionary_size)
    dense_dimension = int(input_dim)
    if k <= 0:
        raise ValueError("recovery_k must be positive")
    if latent_count <= 0 or latent_count > 32768:
        raise ValueError("dictionary_size must be in [1, 32768] for int16 codes")
    if k > latent_count:
        raise ValueError("recovery_k cannot exceed dictionary_size")
    if dense_dimension <= 0:
        raise ValueError("input_dim must be positive")
    portable_metadata = dict(metadata or {})
    _validate_portable(portable_metadata)

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=destination.parent,
        )
    )
    try:
        manifest = _write_temporary_artifact(
            temporary,
            pages,
            recovery_k=k,
            dictionary_size=latent_count,
            input_dim=dense_dimension,
            metadata=portable_metadata,
        )
        os.replace(temporary, destination)
        _fsync_directory(destination.parent)
        return manifest
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def _write_temporary_artifact(
    root: Path,
    pages: Iterable[RecoveryCodePage],
    *,
    recovery_k: int,
    dictionary_size: int,
    input_dim: int,
    metadata: Mapping[str, Any],
) -> dict[str, Any]:
    page_ids: list[str] = []
    seen_page_ids: set[str] = set()
    offsets = [0]
    with (root / INDICES_FILE).open("wb") as index_handle, (
        root / VALUES_FILE
    ).open("wb") as value_handle:
        for position, page in enumerate(pages):
            if not isinstance(page, RecoveryCodePage):
                raise TypeError("pages must contain RecoveryCodePage values")
            page_id = page.page_id
            if not isinstance(page_id, str) or not page_id:
                raise ValueError(f"page {position} has an invalid page_id")
            if page_id in seen_page_ids:
                raise ValueError(f"duplicate page_id: {page_id!r}")
            seen_page_ids.add(page_id)
            indices, values = _pack_page(
                page.indices,
                page.values,
                recovery_k=recovery_k,
                dictionary_size=dictionary_size,
                page_position=position,
            )
            index_handle.write(indices.numpy().tobytes(order="C"))
            value_handle.write(values.numpy().tobytes(order="C"))
            page_ids.append(page_id)
            offsets.append(offsets[-1] + int(indices.shape[0]))
        for handle in (index_handle, value_handle):
            handle.flush()
            os.fsync(handle.fileno())

    _write_json(root / PAGE_IDS_FILE, page_ids)
    np.asarray(offsets, dtype=_INT64_DTYPE).tofile(root / PAGE_OFFSETS_FILE)
    with (root / PAGE_OFFSETS_FILE).open("rb") as handle:
        os.fsync(handle.fileno())

    page_ids_sha256 = hashlib.sha256(
        json.dumps(
            page_ids,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    scientific_identity = {
        "schema": RECOVERY_SCHEMA,
        "recovery_k": recovery_k,
        "dictionary_size": dictionary_size,
        "input_dim": input_dim,
        "page_count": len(page_ids),
        "token_count": offsets[-1],
        "page_ids_sha256": page_ids_sha256,
        "metadata": dict(metadata),
    }
    artifact_identity = _canonical_sha256(scientific_identity)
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
        "layout": "page-offset-packed",
        "endianness": "little",
        "index_dtype": "int16",
        "value_dtype": "float16",
        "offset_dtype": "int64",
        "files": file_rows,
    }
    _write_json(root / MANIFEST_FILE, manifest)
    _write_json(
        root / STATUS_FILE,
        {
            "schema": RECOVERY_SCHEMA,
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


def _pack_page(
    indices: torch.Tensor,
    values: torch.Tensor,
    *,
    recovery_k: int,
    dictionary_size: int,
    page_position: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not isinstance(indices, torch.Tensor) or not isinstance(values, torch.Tensor):
        raise TypeError(f"page {page_position} codes must be tensors")
    if (
        indices.ndim != 2
        or values.ndim != 2
        or indices.shape != values.shape
        or indices.shape[1] < recovery_k
    ):
        raise ValueError(
            f"page {page_position} codes must have matching [tokens, K>=recovery_k] shape"
        )
    index_prefix = indices[:, :recovery_k].detach().to("cpu").contiguous()
    value_prefix = values[:, :recovery_k].detach().to("cpu").contiguous()
    if index_prefix.numel():
        if index_prefix.is_floating_point() or index_prefix.is_complex():
            raise TypeError(f"page {page_position} indices must be integral")
        minimum = int(index_prefix.min())
        maximum = int(index_prefix.max())
        if minimum < 0 or maximum >= dictionary_size or maximum > 32767:
            raise ValueError(
                f"page {page_position} index range [{minimum}, {maximum}] "
                f"is incompatible with dictionary_size={dictionary_size}"
            )
    packed_indices = index_prefix.to(torch.int16)
    if not torch.equal(packed_indices.to(index_prefix.dtype), index_prefix):
        raise ValueError(f"page {page_position} indices do not round-trip through int16")
    packed_values = value_prefix.to(torch.float16)
    if not bool(torch.isfinite(packed_values).all()):
        raise ValueError(f"page {page_position} contains nonfinite FP16 values")
    if bool(torch.any(packed_values < 0)):
        raise ValueError(
            f"page {page_position} contains negative recovery activations"
        )
    return packed_indices, packed_values


class PackedRecoveryCodeStore:
    """Read-only mmap access to the token-level recovery store used in Stage 2."""

    def __init__(self, root: str | Path, *, verify_sha256: bool = True) -> None:
        self.root = Path(root)
        required = [
            self.root / MANIFEST_FILE,
            self.root / STATUS_FILE,
            self.root / SUCCESS_FILE,
        ]
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                "recovery-code artifact is incomplete: " + ", ".join(missing)
            )
        self.manifest = _load_json(self.root / MANIFEST_FILE)
        self._validate_manifest()
        status = _load_json(self.root / STATUS_FILE)
        success = (self.root / SUCCESS_FILE).read_text(encoding="utf-8").strip()
        if (
            status.get("schema") != RECOVERY_SCHEMA
            or status.get("status") != "COMPLETE"
            or status.get("artifact_identity") != self.artifact_identity
            or success != self.artifact_identity
        ):
            raise ValueError("recovery-code manifest, status, and _SUCCESS disagree")
        self._validate_files(verify_sha256=bool(verify_sha256))

        self.page_ids = tuple(_load_json(self.root / PAGE_IDS_FILE))
        if (
            len(self.page_ids) != self.page_count
            or any(not isinstance(page_id, str) or not page_id for page_id in self.page_ids)
            or len(set(self.page_ids)) != len(self.page_ids)
        ):
            raise ValueError("invalid recovery-code page identity mapping")
        actual_page_hash = hashlib.sha256(
            json.dumps(
                self.page_ids,
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        if actual_page_hash != self.manifest["page_ids_sha256"]:
            raise ValueError("recovery-code page identity checksum mismatch")
        self._page_positions = {
            page_id: position for position, page_id in enumerate(self.page_ids)
        }
        self._offsets = np.memmap(
            self.root / PAGE_OFFSETS_FILE,
            mode="r",
            dtype=_INT64_DTYPE,
            shape=(self.page_count + 1,),
        )
        if (
            int(self._offsets[0]) != 0
            or int(self._offsets[-1]) != self.token_count
            or bool(np.any(self._offsets[1:] < self._offsets[:-1]))
        ):
            raise ValueError("invalid recovery-code page offsets")
        self._indices = np.memmap(
            self.root / INDICES_FILE,
            mode="r",
            dtype=_INT16_DTYPE,
            shape=(self.token_count, self.recovery_k),
        )
        self._values = np.memmap(
            self.root / VALUES_FILE,
            mode="r",
            dtype=_FLOAT16_DTYPE,
            shape=(self.token_count, self.recovery_k),
        )

    def _validate_manifest(self) -> None:
        manifest = self.manifest
        if manifest.get("schema") != RECOVERY_SCHEMA:
            raise ValueError("unsupported recovery-code schema")
        if manifest.get("layout") != "page-offset-packed":
            raise ValueError("unsupported recovery-code layout")
        if manifest.get("endianness") != "little":
            raise ValueError("unsupported recovery-code endianness")
        expected_dtypes = {
            "index_dtype": "int16",
            "value_dtype": "float16",
            "offset_dtype": "int64",
        }
        if any(manifest.get(key) != value for key, value in expected_dtypes.items()):
            raise ValueError("unsupported recovery-code dtypes")
        integer_fields = (
            "recovery_k",
            "dictionary_size",
            "input_dim",
            "page_count",
            "token_count",
        )
        if any(
            not isinstance(manifest.get(field), int)
            or isinstance(manifest.get(field), bool)
            or int(manifest[field]) < (0 if field in {"page_count", "token_count"} else 1)
            for field in integer_fields
        ):
            raise ValueError("invalid recovery-code manifest counts")
        self.recovery_k = int(manifest["recovery_k"])
        self.dictionary_size = int(manifest["dictionary_size"])
        self.input_dim = int(manifest["input_dim"])
        self.page_count = int(manifest["page_count"])
        self.token_count = int(manifest["token_count"])
        if (
            self.dictionary_size > 32768
            or self.recovery_k > self.dictionary_size
        ):
            raise ValueError("recovery-code dimensions exceed packed representation")
        self.artifact_identity = str(manifest.get("artifact_identity", ""))
        scientific_identity = {
            "schema": RECOVERY_SCHEMA,
            "recovery_k": self.recovery_k,
            "dictionary_size": self.dictionary_size,
            "input_dim": self.input_dim,
            "page_count": self.page_count,
            "token_count": self.token_count,
            "page_ids_sha256": manifest.get("page_ids_sha256"),
            "metadata": manifest.get("metadata"),
        }
        if _canonical_sha256(scientific_identity) != self.artifact_identity:
            raise ValueError("recovery-code artifact identity mismatch")

    def _validate_files(self, *, verify_sha256: bool) -> None:
        rows = self.manifest.get("files")
        if not isinstance(rows, Mapping) or set(rows) != set(_PAYLOAD_FILES):
            raise ValueError("recovery-code manifest has an invalid file allowlist")
        expected_sizes = {
            PAGE_OFFSETS_FILE: (self.page_count + 1) * _INT64_DTYPE.itemsize,
            INDICES_FILE: (
                self.token_count * self.recovery_k * _INT16_DTYPE.itemsize
            ),
            VALUES_FILE: (
                self.token_count * self.recovery_k * _FLOAT16_DTYPE.itemsize
            ),
        }
        for name in _PAYLOAD_FILES:
            row = rows[name]
            if not isinstance(row, Mapping) or row.get("path") != name:
                raise ValueError(f"invalid recovery-code file record: {name}")
            path = _safe_artifact_path(self.root, str(row["path"]))
            if not path.is_file() or path.is_symlink():
                raise FileNotFoundError(f"recovery-code file is missing: {path}")
            if int(row.get("bytes", -1)) != path.stat().st_size:
                raise ValueError(f"recovery-code file size mismatch: {name}")
            if name in expected_sizes and path.stat().st_size != expected_sizes[name]:
                raise ValueError(f"recovery-code payload shape mismatch: {name}")
            if verify_sha256 and _sha256_file(path) != row.get("sha256"):
                raise ValueError(f"recovery-code file checksum mismatch: {name}")

    @property
    def serialized_bytes(self) -> int:
        """Total bytes of this serialized recovery-code artifact."""

        return sum(
            path.stat().st_size
            for path in self.root.iterdir()
            if path.is_file()
        )

    def page_position(self, page: str | int) -> int:
        if isinstance(page, bool):
            raise TypeError("page must be a page ID or integer position")
        if isinstance(page, int):
            position = page
        elif isinstance(page, str):
            try:
                position = self._page_positions[page]
            except KeyError as error:
                raise KeyError(f"unknown recovery-code page ID: {page!r}") from error
        else:
            raise TypeError("page must be a page ID or integer position")
        if position < 0 or position >= self.page_count:
            raise IndexError(f"recovery-code page position out of range: {position}")
        return int(position)

    def page_codes(
        self,
        page: str | int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return read-only mmap views for one page."""

        position = self.page_position(page)
        start = int(self._offsets[position])
        stop = int(self._offsets[position + 1])
        return self._indices[start:stop], self._values[start:stop]

    def gather(
        self,
        pages: Sequence[str | int],
    ) -> GatheredRecoveryCodes:
        """Gather shortlisted ``K_r`` codes for candidate reconstruction.

        Candidate-page order, duplicate candidates, token order within each
        page, and the stored Top-K prefix order are all preserved.
        """

        positions = tuple(self.page_position(page) for page in pages)
        page_ids = tuple(self.page_ids[position] for position in positions)
        lengths = tuple(
            int(self._offsets[position + 1] - self._offsets[position])
            for position in positions
        )
        total_tokens = sum(lengths)
        gathered_indices = np.empty(
            (total_tokens, self.recovery_k),
            dtype=_INT16_DTYPE,
        )
        gathered_values = np.empty(
            (total_tokens, self.recovery_k),
            dtype=_FLOAT16_DTYPE,
        )
        cursor = 0
        for position, length in zip(positions, lengths):
            start = int(self._offsets[position])
            stop = start + length
            gathered_indices[cursor : cursor + length] = self._indices[start:stop]
            gathered_values[cursor : cursor + length] = self._values[start:stop]
            cursor += length
        return GatheredRecoveryCodes(
            page_ids=page_ids,
            page_positions=positions,
            lengths=lengths,
            indices=torch.from_numpy(gathered_indices),
            values=torch.from_numpy(gathered_values),
        )

    def close(self) -> None:
        for array in (self._offsets, self._indices, self._values):
            mmap = getattr(array, "_mmap", None)
            if mmap is not None:
                mmap.close()

    def __enter__(self) -> "PackedRecoveryCodeStore":
        return self

    def __exit__(self, *unused: object) -> None:
        self.close()


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


__all__ = [
    "GatheredRecoveryCodes",
    "PackedRecoveryCodeStore",
    "RECOVERY_SCHEMA",
    "RecoveryCodePage",
    "write_recovery_code_store",
]
