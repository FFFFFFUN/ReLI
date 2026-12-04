"""Strict loading for a completed ReLI serving bundle."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from reli.backbones import get_backbone_spec
from reli.data.artifacts import canonical_sha256
from reli.storage.recovery import PackedRecoveryCodeStore

from .artifact import SparseIndexManifest, load_sparse_index
from .bm25 import CsrBm25Index
from .build import (
    INDEX_BUNDLE_SCHEMA,
    MANIFEST_FILE,
    RECOVERY_DIRECTORY,
    RESOLVED_CONFIG_FILE,
    SPARSE_INDEX_DIRECTORY,
    STATUS_FILE,
    SUCCESS_FILE,
)
from .config import (
    BUILD_INDEX_SCHEMA,
    AggregationConfig,
    BM25Config,
    BuildIndexConfig,
    RecoveryStoreConfig,
)


@dataclass(slots=True)
class LoadedIndexBundle:
    """Validated serving artifacts and their shared scientific identity."""

    root: Path
    manifest: Mapping[str, Any]
    config: BuildIndexConfig
    index: CsrBm25Index
    sparse_manifest: SparseIndexManifest
    recovery_store: PackedRecoveryCodeStore

    def close(self) -> None:
        self.recovery_store.close()

    def __enter__(self) -> "LoadedIndexBundle":
        return self

    def __exit__(self, *unused: object) -> None:
        self.close()


@dataclass(frozen=True, slots=True)
class LoadedSparseAccessBundle:
    """Validated root identity and page-level sparse access index."""

    root: Path
    manifest: Mapping[str, Any]
    config: BuildIndexConfig
    index: CsrBm25Index
    sparse_manifest: SparseIndexManifest


def load_index_bundle(
    root: str | Path,
    *,
    checkpoint: str | Path | None = None,
) -> LoadedIndexBundle:
    """Load one complete bundle and reject mixed or incomplete artifacts.

    Passing ``checkpoint`` additionally binds the loaded bundle to that exact
    SAE checkpoint.
    """

    bundle_root = Path(root)
    if bundle_root.is_symlink():
        raise ValueError("index-bundle root must not be a symlink")
    if not bundle_root.is_dir():
        raise FileNotFoundError(
            f"index-bundle directory does not exist: {bundle_root}"
        )
    required_files = (
        MANIFEST_FILE,
        STATUS_FILE,
        RESOLVED_CONFIG_FILE,
        SUCCESS_FILE,
    )
    for name in required_files:
        path = bundle_root / name
        if not path.is_file() or path.is_symlink():
            raise FileNotFoundError(
                f"index bundle is incomplete: missing {name}"
            )
    for name in (RECOVERY_DIRECTORY, SPARSE_INDEX_DIRECTORY):
        path = bundle_root / name
        if not path.is_dir() or path.is_symlink():
            raise FileNotFoundError(
                f"index bundle is incomplete: missing {name}"
            )
        _reject_symlinks(path)

    manifest = _load_mapping(bundle_root / MANIFEST_FILE)
    resolved = _load_mapping(bundle_root / RESOLVED_CONFIG_FILE)
    status = _load_mapping(bundle_root / STATUS_FILE)
    success = (bundle_root / SUCCESS_FILE).read_text(
        encoding="utf-8"
    ).strip()
    _validate_root_records(
        manifest=manifest,
        resolved=resolved,
        status=status,
        success=success,
    )
    config = _parse_resolved_config(resolved)

    expected_checkpoint_hash = str(manifest["checkpoint_sha256"])
    if checkpoint is not None:
        checkpoint_path = Path(checkpoint)
        if checkpoint_path.is_symlink():
            raise ValueError(
                "refusing to load an SAE checkpoint through a symlink"
            )
        if _sha256_file(checkpoint_path) != expected_checkpoint_hash:
            raise ValueError(
                "checkpoint does not match the index bundle"
            )

    artifacts = manifest["artifacts"]
    recovery_record = artifacts["recovery_codes"]
    sparse_record = artifacts["sparse_index"]
    recovery_store = PackedRecoveryCodeStore(
        bundle_root / RECOVERY_DIRECTORY,
        verify_sha256=True,
    )
    try:
        index, sparse_manifest = load_sparse_index(
            bundle_root / SPARSE_INDEX_DIRECTORY
        )
        _validate_children(
            manifest=manifest,
            config=config,
            recovery_record=recovery_record,
            sparse_record=sparse_record,
            recovery_store=recovery_store,
            index=index,
            sparse_manifest=sparse_manifest,
        )
        return LoadedIndexBundle(
            root=bundle_root,
            manifest=manifest,
            config=config,
            index=index,
            sparse_manifest=sparse_manifest,
            recovery_store=recovery_store,
        )
    except BaseException:
        recovery_store.close()
        raise


def load_sparse_access_bundle(
    root: str | Path,
    *,
    checkpoint: str | Path | None = None,
) -> LoadedSparseAccessBundle:
    """Load only the root metadata and sparse index needed for access.

    This view intentionally has no dependency on the packed recovery-code
    store. It is the serving bundle used by the Stored-Dense control.
    """

    bundle_root = Path(root)
    if bundle_root.is_symlink():
        raise ValueError("index-bundle root must not be a symlink")
    if not bundle_root.is_dir():
        raise FileNotFoundError(
            f"index-bundle directory does not exist: {bundle_root}"
        )
    for name in (
        MANIFEST_FILE,
        STATUS_FILE,
        RESOLVED_CONFIG_FILE,
        SUCCESS_FILE,
    ):
        path = bundle_root / name
        if not path.is_file() or path.is_symlink():
            raise FileNotFoundError(
                f"index bundle is incomplete: missing {name}"
            )
    sparse_root = bundle_root / SPARSE_INDEX_DIRECTORY
    if not sparse_root.is_dir() or sparse_root.is_symlink():
        raise FileNotFoundError(
            f"index bundle is incomplete: missing {SPARSE_INDEX_DIRECTORY}"
        )
    _reject_symlinks(sparse_root)

    manifest = _load_mapping(bundle_root / MANIFEST_FILE)
    resolved = _load_mapping(bundle_root / RESOLVED_CONFIG_FILE)
    status = _load_mapping(bundle_root / STATUS_FILE)
    success = (bundle_root / SUCCESS_FILE).read_text(
        encoding="utf-8"
    ).strip()
    _validate_root_records(
        manifest=manifest,
        resolved=resolved,
        status=status,
        success=success,
    )
    config = _parse_resolved_config(resolved)
    expected_checkpoint_hash = str(manifest["checkpoint_sha256"])
    if checkpoint is not None:
        checkpoint_path = Path(checkpoint)
        if checkpoint_path.is_symlink():
            raise ValueError(
                "refusing to load an SAE checkpoint through a symlink"
            )
        if _sha256_file(checkpoint_path) != expected_checkpoint_hash:
            raise ValueError("checkpoint does not match the index bundle")

    index, sparse_manifest = load_sparse_index(sparse_root)
    _validate_sparse_access_child(
        manifest=manifest,
        config=config,
        index=index,
        sparse_manifest=sparse_manifest,
    )
    return LoadedSparseAccessBundle(
        root=bundle_root,
        manifest=manifest,
        config=config,
        index=index,
        sparse_manifest=sparse_manifest,
    )


def _validate_root_records(
    *,
    manifest: Mapping[str, Any],
    resolved: Mapping[str, Any],
    status: Mapping[str, Any],
    success: str,
) -> None:
    expected_fields = {
        "schema",
        "source_embedding_hash",
        "checkpoint_sha256",
        "config",
        "semantic_config_hash",
        "backbone",
        "counts",
        "artifacts",
    }
    if set(manifest) != expected_fields:
        raise ValueError("index-bundle manifest has unexpected fields")
    if manifest.get("schema") != INDEX_BUNDLE_SCHEMA:
        raise ValueError("unsupported index-bundle schema")
    for field in (
        "source_embedding_hash",
        "checkpoint_sha256",
        "semantic_config_hash",
    ):
        _validate_sha256(manifest.get(field), field=field)
    if manifest.get("config") != resolved:
        raise ValueError(
            "index-bundle manifest and resolved config disagree"
        )
    identity_payload = {
        "schema": manifest["schema"],
        "source_embedding_hash": manifest["source_embedding_hash"],
        "checkpoint_sha256": manifest["checkpoint_sha256"],
        "config": manifest["config"],
    }
    identity = str(manifest["semantic_config_hash"])
    if canonical_sha256(identity_payload) != identity:
        raise ValueError("index-bundle semantic identity mismatch")
    if status != {
        "schema": INDEX_BUNDLE_SCHEMA,
        "status": "COMPLETE",
        "semantic_config_hash": identity,
    }:
        raise ValueError("index-bundle status is not complete or compatible")
    if success != identity:
        raise ValueError("index-bundle success marker is incompatible")

    backbone = manifest.get("backbone")
    if (
        not isinstance(backbone, Mapping)
        or set(backbone)
        != {"key", "input_dim", "dictionary_size"}
        or not isinstance(backbone.get("key"), str)
        or not backbone["key"]
        or not _positive_int(backbone.get("input_dim"))
        or not _positive_int(backbone.get("dictionary_size"))
    ):
        raise ValueError("index-bundle backbone record is invalid")
    counts = manifest.get("counts")
    if (
        not isinstance(counts, Mapping)
        or set(counts) != {"pages", "page_tokens", "postings"}
        or any(
            not isinstance(value, int)
            or isinstance(value, bool)
            or value < 0
            for value in counts.values()
        )
    ):
        raise ValueError("index-bundle counts are invalid")
    artifacts = manifest.get("artifacts")
    if (
        not isinstance(artifacts, Mapping)
        or set(artifacts) != {"recovery_codes", "sparse_index"}
    ):
        raise ValueError("index-bundle artifact mapping is invalid")
    _validate_child_record(
        artifacts["recovery_codes"],
        path=RECOVERY_DIRECTORY,
        schema="reli.recovery_codes.v1",
    )
    _validate_child_record(
        artifacts["sparse_index"],
        path=SPARSE_INDEX_DIRECTORY,
        schema="reli.sparse_index.v1",
    )


def _validate_child_record(
    value: Any,
    *,
    path: str,
    schema: str,
) -> None:
    if (
        not isinstance(value, Mapping)
        or set(value) != {"path", "schema", "identity"}
        or value.get("path") != path
        or value.get("schema") != schema
    ):
        raise ValueError("index-bundle child artifact record is invalid")
    _validate_sha256(
        value.get("identity"),
        field=f"artifacts.{path}.identity",
    )


def _validate_children(
    *,
    manifest: Mapping[str, Any],
    config: BuildIndexConfig,
    recovery_record: Mapping[str, Any],
    sparse_record: Mapping[str, Any],
    recovery_store: PackedRecoveryCodeStore,
    index: CsrBm25Index,
    sparse_manifest: SparseIndexManifest,
) -> None:
    if (
        recovery_record["identity"]
        != recovery_store.artifact_identity
        or sparse_record["identity"]
        != sparse_manifest.semantic_config_hash
    ):
        raise ValueError(
            "index-bundle child artifact identities disagree"
        )
    if tuple(index.document_ids) != tuple(recovery_store.page_ids):
        raise ValueError(
            "index-bundle children use different page order"
        )

    backbone = manifest["backbone"]
    backbone_spec = get_backbone_spec(config.backbone)
    if (
        backbone["key"] != config.backbone
        or int(backbone["input_dim"]) != backbone_spec.expected_dim
        or int(backbone["input_dim"]) != recovery_store.input_dim
        or int(backbone["dictionary_size"])
        != recovery_store.dictionary_size
        or index.dictionary_size != recovery_store.dictionary_size
    ):
        raise ValueError(
            "index-bundle backbone, dimensions, or dictionary disagree"
        )
    if recovery_store.recovery_k != config.recovery_budget:
        raise ValueError(
            "index-bundle recovery budget disagrees with its store"
        )
    if (
        config.access_budget > recovery_store.dictionary_size
        or config.recovery_budget > recovery_store.dictionary_size
    ):
        raise ValueError("index-bundle budgets exceed its dictionary")
    sparse_config = sparse_manifest.config
    if dict(sparse_config) != {
        "dictionary_size": recovery_store.dictionary_size,
        "backend": "csr_bm25",
        "score_model": "bm25",
        "k1": config.bm25.k1,
        "b": config.bm25.b,
    }:
        raise ValueError(
            "index-bundle sparse-index configuration disagrees"
        )

    metadata = recovery_store.manifest.get("metadata")
    expected_metadata = {
        "source_embedding_hash": manifest["source_embedding_hash"],
        "checkpoint_sha256": manifest["checkpoint_sha256"],
        "backbone": config.backbone,
        "access_budget": config.access_budget,
        "page_feature_budget": config.page_feature_budget,
        "aggregation": config.aggregation.pooling,
    }
    if metadata != expected_metadata:
        raise ValueError(
            "index-bundle recovery metadata does not match the bundle identity"
        )
    counts = manifest["counts"]
    actual_counts = {
        "pages": len(recovery_store.page_ids),
        "page_tokens": recovery_store.token_count,
        "postings": index.number_of_postings,
    }
    if counts != actual_counts:
        raise ValueError(
            "index-bundle counts disagree with child artifacts"
        )


def _validate_sparse_access_child(
    *,
    manifest: Mapping[str, Any],
    config: BuildIndexConfig,
    index: CsrBm25Index,
    sparse_manifest: SparseIndexManifest,
) -> None:
    sparse_record = manifest["artifacts"]["sparse_index"]
    if (
        sparse_record["identity"]
        != sparse_manifest.semantic_config_hash
    ):
        raise ValueError(
            "index-bundle sparse child identity disagrees"
        )
    backbone = manifest["backbone"]
    backbone_spec = get_backbone_spec(config.backbone)
    dictionary_size = int(backbone["dictionary_size"])
    if (
        backbone["key"] != config.backbone
        or int(backbone["input_dim"]) != backbone_spec.expected_dim
        or index.dictionary_size != dictionary_size
        or config.access_budget > dictionary_size
        or config.recovery_budget > dictionary_size
    ):
        raise ValueError(
            "index-bundle backbone, dimensions, or dictionary disagree"
        )
    if dict(sparse_manifest.config) != {
        "dictionary_size": dictionary_size,
        "backend": "csr_bm25",
        "score_model": "bm25",
        "k1": config.bm25.k1,
        "b": config.bm25.b,
    }:
        raise ValueError(
            "index-bundle sparse-index configuration disagrees"
        )
    counts = manifest["counts"]
    if (
        int(counts["pages"]) != index.number_of_documents
        or int(counts["postings"]) != index.number_of_postings
    ):
        raise ValueError(
            "index-bundle counts disagree with sparse access artifact"
        )


def _parse_resolved_config(
    payload: Mapping[str, Any],
) -> BuildIndexConfig:
    if set(payload) != {
        "schema",
        "backbone",
        "access_budget",
        "recovery_budget",
        "page_feature_budget",
        "aggregation",
        "bm25",
        "recovery_store",
    }:
        raise ValueError("index-bundle resolved config has unexpected fields")
    if payload.get("schema") != BUILD_INDEX_SCHEMA:
        raise ValueError("unsupported build-index config schema")
    aggregation = payload.get("aggregation")
    bm25 = payload.get("bm25")
    recovery = payload.get("recovery_store")
    if (
        not isinstance(aggregation, Mapping)
        or aggregation != {"pooling": "sum_log1p"}
        or not isinstance(bm25, Mapping)
        or set(bm25) != {"k1", "b"}
        or bm25.get("k1") != 1.5
        or bm25.get("b") != 0.75
        or not isinstance(recovery, Mapping)
        or recovery
        != {"index_dtype": "int16", "value_dtype": "float16"}
    ):
        raise ValueError("index-bundle resolved config is invalid")
    for field in (
        "access_budget",
        "recovery_budget",
        "page_feature_budget",
    ):
        if not _positive_int(payload.get(field)):
            raise ValueError(f"{field} must be a positive integer")
    backbone = payload.get("backbone")
    if not isinstance(backbone, str) or not backbone:
        raise ValueError("index-bundle backbone is invalid")
    return BuildIndexConfig(
        schema=BUILD_INDEX_SCHEMA,
        backbone=backbone,
        access_budget=int(payload["access_budget"]),
        recovery_budget=int(payload["recovery_budget"]),
        page_feature_budget=int(payload["page_feature_budget"]),
        aggregation=AggregationConfig(pooling="sum_log1p"),
        bm25=BM25Config(k1=1.5, b=0.75),
        recovery_store=RecoveryStoreConfig(
            index_dtype="int16",
            value_dtype="float16",
        ),
    )


def _load_mapping(path: Path) -> Mapping[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid JSON file: {path.name}") from error
    if not isinstance(payload, Mapping):
        raise ValueError(f"{path.name} must contain a JSON object")
    return payload


def _validate_sha256(value: Any, *, field: str) -> None:
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"{field} must be a SHA-256 digest")
    try:
        int(value, 16)
    except ValueError as error:
        raise ValueError(f"{field} must be a SHA-256 digest") from error


def _sha256_file(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"SAE checkpoint does not exist: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _reject_symlinks(root: Path) -> None:
    if any(path.is_symlink() for path in root.rglob("*")):
        raise ValueError(
            f"index-bundle child contains a symlink: {root.name}"
        )


def _positive_int(value: Any) -> bool:
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and value > 0
    )


__all__ = [
    "LoadedIndexBundle",
    "LoadedSparseAccessBundle",
    "load_index_bundle",
    "load_sparse_access_bundle",
]
