"""Versioned, sharded embedding artifacts used throughout ReLI."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Mapping, Sequence

import torch


EMBEDDING_SCHEMA = "reli.embedding.v1"
EMBEDDING_LAYOUT = "sharded"
MANIFEST_FILE = "manifest.json"
STATUS_FILE = "status.json"
SUCCESS_FILE = "_SUCCESS"

_REQUIRED_COUNTS = {
    "pages",
    "queries",
    "qrels",
    "page_tokens",
    "query_tokens",
}
_REQUIRED_FILES = {
    "page_index": "page_index.json",
    "query_index": "query_index.json",
    "qrels": "qrels.json",
}
_DATASET_KINDS = {"training", "vidore", "miracl_vision", "custom"}


def canonical_sha256(payload: Mapping[str, Any]) -> str:
    """Hash a portable JSON-compatible configuration deterministically."""

    _validate_portable(payload)
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _is_absolute_path(value: str) -> bool:
    return Path(value).is_absolute() or PureWindowsPath(value).is_absolute()


def _validate_portable(value: Any, *, location: str = "manifest") -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            _validate_portable(child, location=f"{location}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            _validate_portable(child, location=f"{location}[{index}]")
    elif isinstance(value, str) and _is_absolute_path(value):
        raise ValueError(f"{location} contains an absolute path: {value!r}")


def _validate_sha256(value: str, *, field: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"{field} must be a SHA-256 hex digest")
    try:
        int(value, 16)
    except ValueError as error:
        raise ValueError(f"{field} must be a SHA-256 hex digest") from error
    return value


def _validate_relative_posix_path(value: str, *, field: str) -> str:
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError(f"{field} must be a nonempty POSIX relative path")
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError(f"{field} must not escape the artifact root: {value!r}")
    if path.as_posix() != value:
        raise ValueError(f"{field} must be a canonical POSIX path: {value!r}")
    return value


def _atomic_path(destination: Path) -> tuple[int, Path]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    return tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=destination.parent,
    )


def atomic_json_dump(payload: Any, path: Path) -> None:
    """Atomically replace a JSON file in its destination directory."""

    path = Path(path)
    descriptor, temporary = _atomic_path(path)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def _atomic_torch_save(payload: Mapping[str, Any], destination: Path) -> None:
    descriptor, temporary = _atomic_path(destination)
    os.close(descriptor)
    try:
        torch.save(dict(payload), temporary)
        with Path(temporary).open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


@dataclass(frozen=True, slots=True)
class ShardIndexEntry:
    """Location of one page or query tensor inside a shard."""

    item_id: str
    shard: str
    item_index: int
    offset: int
    n_tokens: int

    def __post_init__(self) -> None:
        if not isinstance(self.item_id, str) or not self.item_id:
            raise ValueError("item_id must be a nonempty string")
        _validate_relative_posix_path(self.shard, field="shard")
        if (
            not isinstance(self.item_index, int)
            or not isinstance(self.offset, int)
            or not isinstance(self.n_tokens, int)
            or min(self.item_index, self.offset) < 0
            or self.n_tokens <= 0
        ):
            raise ValueError("invalid shard index entry")


@dataclass(frozen=True)
class EmbeddingManifest:
    """Portable scientific identity and counts for one embedding artifact."""

    artifact_type: str
    semantic_config_hash: str
    dataset: Mapping[str, Any]
    backbone: Mapping[str, Any]
    selection: Mapping[str, Any]
    counts: Mapping[str, int]
    files: Mapping[str, str]
    schema: str = EMBEDDING_SCHEMA
    layout: str = EMBEDDING_LAYOUT

    def __post_init__(self) -> None:
        if self.artifact_type not in {"training", "evaluation"}:
            raise ValueError("artifact_type must be 'training' or 'evaluation'")
        if self.schema != EMBEDDING_SCHEMA or self.layout != EMBEDDING_LAYOUT:
            raise ValueError("unsupported embedding artifact schema or layout")
        _validate_sha256(
            self.semantic_config_hash,
            field="semantic_config_hash",
        )
        self._validate_dataset()
        self._validate_backbone()
        self._validate_selection()
        if set(self.counts) != _REQUIRED_COUNTS:
            raise ValueError(
                f"manifest counts must contain exactly {sorted(_REQUIRED_COUNTS)}"
            )
        if any(
            not isinstance(value, int) or isinstance(value, bool) or value < 0
            for value in self.counts.values()
        ):
            raise ValueError("artifact counts must be nonnegative integers")
        if dict(self.files) != _REQUIRED_FILES:
            raise ValueError(f"manifest files must equal {_REQUIRED_FILES}")
        for name, relative in self.files.items():
            _validate_relative_posix_path(relative, field=f"files.{name}")
        _validate_portable(self.to_dict())
        expected_hash = canonical_sha256(self.semantic_payload())
        if self.semantic_config_hash != expected_hash:
            raise ValueError(
                "semantic_config_hash does not match the manifest configuration"
            )

    def _validate_dataset(self) -> None:
        required = {"kind", "id", "split"}
        if not required.issubset(self.dataset):
            raise ValueError(f"dataset must contain {sorted(required)}")
        if self.dataset["kind"] not in _DATASET_KINDS:
            raise ValueError(
                f"dataset.kind must be one of {sorted(_DATASET_KINDS)}"
            )
        for field in ("id", "split"):
            value = self.dataset[field]
            if not isinstance(value, str) or not value:
                raise ValueError(f"dataset.{field} must be a nonempty string")
        if not any(self.dataset.get(field) for field in ("revision", "fingerprint")):
            raise ValueError("dataset must record a revision or fingerprint")

    def _validate_backbone(self) -> None:
        required = {
            "key",
            "model_id",
            "revision",
            "embed_dim",
            "dtype",
            "normalized",
            "page_token_mode",
        }
        if not required.issubset(self.backbone):
            raise ValueError(f"backbone must contain {sorted(required)}")
        for field in ("key", "model_id", "revision"):
            value = self.backbone[field]
            if not isinstance(value, str) or not value:
                raise ValueError(f"backbone.{field} must be a nonempty string")
        if (
            not isinstance(self.backbone["embed_dim"], int)
            or isinstance(self.backbone["embed_dim"], bool)
            or self.backbone["embed_dim"] <= 0
        ):
            raise ValueError("backbone.embed_dim must be a positive integer")
        if self.backbone["dtype"] != "bfloat16":
            raise ValueError("embedding artifacts must store bfloat16 tensors")
        if not isinstance(self.backbone["normalized"], bool):
            raise ValueError("backbone.normalized must be boolean")
        if self.backbone["page_token_mode"] not in {"all_valid", "visual_only"}:
            raise ValueError("unsupported backbone.page_token_mode")

    def _validate_selection(self) -> None:
        if not isinstance(self.selection, Mapping):
            raise ValueError("selection must be a mapping")
        if self.artifact_type == "training":
            plan_hash = self.selection.get("sampling_plan_hash")
            _validate_sha256(plan_hash, field="selection.sampling_plan_hash")

    def semantic_payload(self) -> dict[str, Any]:
        """Return the configuration whose digest identifies compatible runs."""

        return {
            "schema": self.schema,
            "layout": self.layout,
            "artifact_type": self.artifact_type,
            "dataset": dict(self.dataset),
            "backbone": dict(self.backbone),
            "selection": dict(self.selection),
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def create(
        cls,
        *,
        artifact_type: str,
        dataset: Mapping[str, Any],
        backbone: Mapping[str, Any],
        selection: Mapping[str, Any],
        counts: Mapping[str, int],
        files: Mapping[str, str] | None = None,
    ) -> "EmbeddingManifest":
        semantic_payload = {
            "schema": EMBEDDING_SCHEMA,
            "layout": EMBEDDING_LAYOUT,
            "artifact_type": artifact_type,
            "dataset": dict(dataset),
            "backbone": dict(backbone),
            "selection": dict(selection),
        }
        return cls(
            artifact_type=artifact_type,
            semantic_config_hash=canonical_sha256(semantic_payload),
            dataset=dict(dataset),
            backbone=dict(backbone),
            selection=dict(selection),
            counts=dict(counts),
            files=dict(files or _REQUIRED_FILES),
        )

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "EmbeddingManifest":
        return cls(**dict(payload))


class EmbeddingShardWriter:
    """Write variable-length CPU BF16 embeddings into atomic tensor shards."""

    def __init__(
        self,
        root: Path,
        *,
        kind: str,
        embed_dim: int,
        tokens_per_shard: int,
        resume: bool = False,
    ) -> None:
        if kind not in {"page", "query"}:
            raise ValueError("kind must be 'page' or 'query'")
        if int(embed_dim) <= 0 or int(tokens_per_shard) <= 0:
            raise ValueError("embed_dim and tokens_per_shard must be positive")
        self.root = Path(root)
        self.kind = kind
        self.embed_dim = int(embed_dim)
        self.tokens_per_shard = int(tokens_per_shard)
        self.directory = self.root / f"{kind}_embeddings"
        self.directory.mkdir(parents=True, exist_ok=True)
        self._embeddings: list[torch.Tensor] = []
        self._visual_masks: list[torch.Tensor] = []
        self._item_ids: list[str] = []
        self._buffer_tokens = 0
        self._shard_id = 0
        self._entries: list[ShardIndexEntry] = []
        self._seen_ids: set[str] = set()
        self._closed = False
        if resume:
            self._resume_existing_shards()

    @property
    def entries(self) -> tuple[ShardIndexEntry, ...]:
        return tuple(self._entries)

    @property
    def total_tokens(self) -> int:
        return sum(entry.n_tokens for entry in self._entries) + self._buffer_tokens

    def __contains__(self, item_id: str) -> bool:
        return item_id in self._seen_ids

    def _resume_existing_shards(self) -> None:
        shard_paths = sorted(self.directory.glob("shard_*.pt"))
        for expected_id, path in enumerate(shard_paths):
            expected_name = f"shard_{expected_id:05d}.pt"
            if path.name != expected_name:
                raise ValueError(
                    f"{self.kind} shards are not contiguous at {path.name!r}"
                )
            try:
                payload = torch.load(
                    path,
                    map_location="cpu",
                    weights_only=True,
                    mmap=True,
                )
            except TypeError:
                payload = torch.load(path, map_location="cpu", weights_only=True)
            item_ids = payload.get("item_ids") if isinstance(payload, Mapping) else None
            offsets = payload.get("offsets") if isinstance(payload, Mapping) else None
            embeddings = (
                payload.get("embeddings") if isinstance(payload, Mapping) else None
            )
            if (
                not isinstance(payload, Mapping)
                or payload.get("schema") != EMBEDDING_SCHEMA
                or payload.get("kind") != self.kind
                or payload.get("embed_dim") != self.embed_dim
                or not isinstance(item_ids, list)
                or not isinstance(offsets, torch.Tensor)
                or offsets.dtype != torch.int64
                or offsets.ndim != 1
                or len(offsets) != len(item_ids) + 1
                or not isinstance(embeddings, torch.Tensor)
                or embeddings.ndim != 2
                or embeddings.dtype != torch.bfloat16
                or embeddings.shape[1] != self.embed_dim
                or int(offsets[0]) != 0
                or int(offsets[-1]) != embeddings.shape[0]
                or bool(torch.any(offsets[1:] < offsets[:-1]))
            ):
                raise ValueError(f"invalid resumable shard: {path.name}")
            visual_mask = payload.get("visual_mask")
            if self.kind == "page":
                if (
                    not isinstance(visual_mask, torch.Tensor)
                    or visual_mask.dtype != torch.bool
                    or visual_mask.ndim != 1
                    or visual_mask.shape[0] != embeddings.shape[0]
                ):
                    raise ValueError(f"invalid page mask in {path.name}")
            elif visual_mask is not None:
                raise ValueError(f"query shard contains a mask: {path.name}")
            relative = f"{self.kind}_embeddings/{path.name}"
            for item_index, item_id in enumerate(item_ids):
                if not isinstance(item_id, str) or not item_id or item_id in self._seen_ids:
                    raise ValueError(f"invalid or duplicate ID in {path.name}")
                start = int(offsets[item_index])
                stop = int(offsets[item_index + 1])
                if stop <= start:
                    raise ValueError(f"empty item in resumable shard: {path.name}")
                self._entries.append(
                    ShardIndexEntry(
                        item_id=item_id,
                        shard=relative,
                        item_index=item_index,
                        offset=start,
                        n_tokens=stop - start,
                    )
                )
                self._seen_ids.add(item_id)
        self._shard_id = len(shard_paths)

    def _validate_tensor(
        self,
        item_id: str,
        embeddings: torch.Tensor,
        visual_mask: torch.Tensor | None,
    ) -> tuple[str, torch.Tensor, torch.Tensor | None]:
        if not isinstance(item_id, str):
            raise TypeError(f"{self.kind} id must be a string")
        if not item_id or item_id in self._seen_ids:
            raise ValueError(f"duplicate or empty {self.kind} id: {item_id!r}")
        if not isinstance(embeddings, torch.Tensor) or embeddings.ndim != 2:
            raise ValueError("embeddings must be a rank-2 torch.Tensor")
        if embeddings.device.type != "cpu" or embeddings.dtype != torch.bfloat16:
            raise ValueError("embeddings must be CPU torch.bfloat16 tensors")
        if embeddings.shape[0] <= 0 or embeddings.shape[1] != self.embed_dim:
            raise ValueError("embedding shape does not match the artifact contract")
        if not bool(torch.isfinite(embeddings).all()):
            raise ValueError("embeddings contain NaN or Inf")
        if self.kind == "page":
            if (
                not isinstance(visual_mask, torch.Tensor)
                or visual_mask.device.type != "cpu"
                or visual_mask.dtype != torch.bool
                or visual_mask.ndim != 1
                or visual_mask.shape[0] != embeddings.shape[0]
            ):
                raise ValueError("page visual_mask must be aligned CPU torch.bool")
        elif visual_mask is not None:
            raise ValueError("query shards do not accept visual masks")
        return item_id, embeddings.contiguous(), visual_mask

    def add(
        self,
        item_id: str,
        embeddings: torch.Tensor,
        *,
        visual_mask: torch.Tensor | None = None,
    ) -> None:
        if self._closed:
            raise RuntimeError("cannot add to a closed shard writer")
        item_id, embeddings, visual_mask = self._validate_tensor(
            item_id,
            embeddings,
            visual_mask,
        )
        n_tokens = int(embeddings.shape[0])
        if self._embeddings and self._buffer_tokens + n_tokens > self.tokens_per_shard:
            self.flush()
        self._item_ids.append(item_id)
        self._embeddings.append(embeddings)
        if visual_mask is not None:
            self._visual_masks.append(visual_mask.contiguous())
        self._buffer_tokens += n_tokens
        self._seen_ids.add(item_id)

    def flush(self) -> None:
        if not self._embeddings:
            return
        shard_name = f"shard_{self._shard_id:05d}.pt"
        relative_path = f"{self.kind}_embeddings/{shard_name}"
        destination = self.root / relative_path

        lengths = [int(tensor.shape[0]) for tensor in self._embeddings]
        offsets = [0]
        for length in lengths:
            offsets.append(offsets[-1] + length)
        payload: dict[str, Any] = {
            "schema": EMBEDDING_SCHEMA,
            "kind": self.kind,
            "embed_dim": self.embed_dim,
            "embeddings": torch.cat(self._embeddings, dim=0),
            "item_ids": list(self._item_ids),
            "offsets": torch.tensor(offsets, dtype=torch.int64),
        }
        if self.kind == "page":
            payload["visual_mask"] = torch.cat(self._visual_masks, dim=0)

        _atomic_torch_save(payload, destination)
        for item_index, (item_id, offset, length) in enumerate(
            zip(self._item_ids, offsets[:-1], lengths)
        ):
            self._entries.append(
                ShardIndexEntry(
                    item_id=item_id,
                    shard=relative_path,
                    item_index=item_index,
                    offset=offset,
                    n_tokens=length,
                )
            )
        self._shard_id += 1
        self._embeddings.clear()
        self._visual_masks.clear()
        self._item_ids.clear()
        self._buffer_tokens = 0

    def close(self) -> tuple[ShardIndexEntry, ...]:
        if not self._closed:
            self.flush()
            self._closed = True
        return self.entries

    def __enter__(self) -> "EmbeddingShardWriter":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        if exc_type is None:
            self.close()


def begin_artifact(
    root: Path,
    *,
    semantic_config_hash: str,
    resume: bool = False,
) -> bool:
    """Prepare an artifact directory.

    Returns ``False`` only when ``resume=True`` finds the same completed
    artifact. Otherwise the directory is placed in ``RUNNING`` state.
    """

    _validate_sha256(semantic_config_hash, field="semantic_config_hash")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    status_path = root / STATUS_FILE
    existing_files = tuple(root.iterdir())
    if existing_files and not status_path.is_file():
        raise FileExistsError(
            "output directory is nonempty but has no ReLI artifact status"
        )
    if status_path.is_file():
        status = _load_status(root)
        if status.get("schema") != EMBEDDING_SCHEMA:
            raise ValueError("existing artifact uses a different schema")
        if status.get("semantic_config_hash") != semantic_config_hash:
            raise ValueError("existing artifact has a different semantic identity")
        if not resume:
            raise FileExistsError(
                "output directory already contains an artifact; use --resume "
                "for a compatible run or choose a new directory"
            )
        if (
            status.get("status") == "COMPLETE"
            and (root / SUCCESS_FILE).is_file()
            and (root / SUCCESS_FILE).read_text(encoding="utf-8").strip()
            == semantic_config_hash
        ):
            return False
    (root / SUCCESS_FILE).unlink(missing_ok=True)
    atomic_json_dump(
        {
            "schema": EMBEDDING_SCHEMA,
            "status": "RUNNING",
            "semantic_config_hash": semantic_config_hash,
        },
        root / STATUS_FILE,
    )
    return True


def fail_artifact(
    root: Path,
    *,
    phase: str,
    error: BaseException | str,
    semantic_config_hash: str,
) -> None:
    """Record a portable failure status without serializing local paths."""

    _validate_sha256(semantic_config_hash, field="semantic_config_hash")
    error_type = (
        error.__class__.__name__ if isinstance(error, BaseException) else "RunError"
    )
    atomic_json_dump(
        {
            "schema": EMBEDDING_SCHEMA,
            "status": "FAILED",
            "phase": str(phase),
            "error_type": error_type,
            "message": f"Embedding extraction failed during {phase}.",
            "semantic_config_hash": semantic_config_hash,
        },
        Path(root) / STATUS_FILE,
    )
    (Path(root) / SUCCESS_FILE).unlink(missing_ok=True)


def _load_status(root: Path) -> Mapping[str, Any]:
    path = root / STATUS_FILE
    if not path.is_file():
        raise FileNotFoundError(f"missing artifact status: {path}")
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, Mapping):
        raise ValueError("artifact status must be a JSON object")
    return payload


def _validate_commit_indexes(
    *,
    root: Path,
    kind: str,
    entries: Sequence[ShardIndexEntry],
    embed_dim: int,
) -> int:
    seen: set[str] = set()
    shards: dict[str, list[ShardIndexEntry]] = {}
    total_tokens = 0
    for entry in entries:
        if entry.item_id in seen:
            raise ValueError(f"{kind} index contains duplicate IDs")
        seen.add(entry.item_id)
        shards.setdefault(entry.shard, []).append(entry)
        total_tokens += entry.n_tokens

    for relative, shard_entries in shards.items():
        path = root / _validate_relative_posix_path(relative, field="shard")
        if not path.is_file():
            raise FileNotFoundError(f"missing {kind} embedding shard: {relative}")
        try:
            payload = torch.load(
                path,
                map_location="cpu",
                weights_only=True,
                mmap=True,
            )
        except TypeError:
            payload = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(payload, Mapping):
            raise ValueError(f"invalid {kind} embedding shard: {relative}")
        item_ids = payload.get("item_ids")
        offsets = payload.get("offsets")
        embeddings = payload.get("embeddings")
        if (
            payload.get("schema") != EMBEDDING_SCHEMA
            or payload.get("kind") != kind
            or payload.get("embed_dim") != embed_dim
            or not isinstance(item_ids, list)
            or not isinstance(offsets, torch.Tensor)
            or not isinstance(embeddings, torch.Tensor)
            or offsets.dtype != torch.int64
            or offsets.ndim != 1
            or len(offsets) != len(item_ids) + 1
            or embeddings.ndim != 2
            or embeddings.dtype != torch.bfloat16
            or embeddings.shape[1] != embed_dim
            or int(offsets[0]) != 0
            or int(offsets[-1]) != embeddings.shape[0]
            or bool(torch.any(offsets[1:] < offsets[:-1]))
        ):
            raise ValueError(f"invalid {kind} embedding shard: {relative}")
        visual_mask = payload.get("visual_mask")
        if kind == "page":
            if (
                not isinstance(visual_mask, torch.Tensor)
                or visual_mask.dtype != torch.bool
                or visual_mask.ndim != 1
                or visual_mask.shape[0] != embeddings.shape[0]
            ):
                raise ValueError(f"invalid page mask in shard: {relative}")
        elif visual_mask is not None:
            raise ValueError(f"query shard contains a visual mask: {relative}")
        for entry in shard_entries:
            if (
                entry.item_index >= len(item_ids)
                or item_ids[entry.item_index] != entry.item_id
                or int(offsets[entry.item_index]) != entry.offset
                or int(offsets[entry.item_index + 1])
                != entry.offset + entry.n_tokens
            ):
                raise ValueError(
                    f"{kind} index does not match shard for {entry.item_id!r}"
                )
    return total_tokens


def commit_artifact(
    root: Path,
    *,
    manifest: EmbeddingManifest,
    page_index: Sequence[ShardIndexEntry],
    query_index: Sequence[ShardIndexEntry],
    qrels: Mapping[str, Mapping[str, int]],
) -> None:
    """Validate and publish a complete artifact."""

    root = Path(root)
    status = _load_status(root)
    if (
        status.get("schema") != EMBEDDING_SCHEMA
        or status.get("status") != "RUNNING"
        or status.get("semantic_config_hash") != manifest.semantic_config_hash
    ):
        raise ValueError("artifact status does not match the manifest identity")

    page_rows = tuple(page_index)
    query_rows = tuple(query_index)
    page_ids = {entry.item_id for entry in page_rows}
    query_ids = {entry.item_id for entry in query_rows}
    page_tokens = _validate_commit_indexes(
        root=root,
        kind="page",
        entries=page_rows,
        embed_dim=int(manifest.backbone["embed_dim"]),
    )
    query_tokens = _validate_commit_indexes(
        root=root,
        kind="query",
        entries=query_rows,
        embed_dim=int(manifest.backbone["embed_dim"]),
    )

    normalized_qrels: dict[str, dict[str, int]] = {}
    for query_id, relevant in qrels.items():
        if not isinstance(query_id, str) or query_id not in query_ids:
            raise ValueError(f"qrels reference unknown query ID: {query_id!r}")
        normalized_qrels[query_id] = {}
        for page_id, relevance in relevant.items():
            if not isinstance(page_id, str) or page_id not in page_ids:
                raise ValueError(f"qrels reference unknown page ID: {page_id!r}")
            if not isinstance(relevance, int) or isinstance(relevance, bool):
                raise ValueError("qrels relevance values must be integers")
            normalized_qrels[query_id][page_id] = relevance
    qrel_count = sum(len(relevant) for relevant in normalized_qrels.values())
    actual_counts = {
        "pages": len(page_rows),
        "queries": len(query_rows),
        "qrels": qrel_count,
        "page_tokens": page_tokens,
        "query_tokens": query_tokens,
    }
    if dict(manifest.counts) != actual_counts:
        raise ValueError(
            f"manifest counts do not match artifact contents: {actual_counts}"
        )

    atomic_json_dump([asdict(entry) for entry in page_rows], root / "page_index.json")
    atomic_json_dump(
        [asdict(entry) for entry in query_rows],
        root / "query_index.json",
    )
    atomic_json_dump(normalized_qrels, root / "qrels.json")
    atomic_json_dump(manifest.to_dict(), root / MANIFEST_FILE)
    atomic_json_dump(
        {
            "schema": EMBEDDING_SCHEMA,
            "status": "COMPLETE",
            "semantic_config_hash": manifest.semantic_config_hash,
        },
        root / STATUS_FILE,
    )
    descriptor, temporary = _atomic_path(root / SUCCESS_FILE)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(f"{manifest.semantic_config_hash}\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, root / SUCCESS_FILE)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
