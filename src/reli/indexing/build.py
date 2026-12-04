"""End-to-end construction of ReLI's serving index bundle.

Each page is normalized and encoded once at the larger of the access and
recovery budgets. Recovery storage and sparse access then consume prefixes of
that shared activation ranking after the serving dtypes are applied.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping

import torch
import torch.nn.functional as F

from reli.backbones import get_backbone_spec
from reli.data.artifacts import atomic_json_dump, canonical_sha256
from reli.data.readers import ShardedEmbeddingReader
from reli.indexing.artifact import (
    SparseIndexConfig,
    build_sparse_index,
    load_sparse_index,
)
from reli.indexing.config import BuildIndexConfig
from reli.representation.aggregation import aggregate_page_access_codes
from reli.representation.codes import SparseTokenCodes
from reli.representation.pruning import prune_page_features
from reli.sae.checkpoint import load_sae_checkpoint
from reli.sae.model import TopKSparseAutoencoder
from reli.storage.recovery import (
    PackedRecoveryCodeStore,
    RecoveryCodePage,
    write_recovery_code_store,
)


INDEX_BUNDLE_SCHEMA = "reli.index_bundle.v1"
MANIFEST_FILE = "manifest.json"
STATUS_FILE = "status.json"
RESOLVED_CONFIG_FILE = "resolved_config.json"
SUCCESS_FILE = "_SUCCESS"
RECOVERY_DIRECTORY = "recovery_codes"
SPARSE_INDEX_DIRECTORY = "sparse_index"


@dataclass(frozen=True, slots=True)
class IndexBuildResult:
    """Portable summary of a completed index bundle."""

    semantic_config_hash: str
    recovery_artifact_identity: str
    sparse_index_identity: str
    pages: int
    page_tokens: int
    postings: int


def build_index_bundle(
    config: BuildIndexConfig,
    *,
    embedding_dir: str | Path,
    checkpoint: str | Path,
    output_dir: str | Path,
    device: str | torch.device | None = None,
    resume: bool = False,
) -> IndexBuildResult:
    """Build recovery storage and the page-level sparse candidate index."""

    embedding_root = Path(embedding_dir)
    checkpoint_path = Path(checkpoint)
    output_root = Path(output_dir)
    _validate_config(config)
    if checkpoint_path.is_symlink():
        raise ValueError("refusing to load an SAE checkpoint through a symlink")
    checkpoint_sha256 = _sha256_file(checkpoint_path)
    resolved_config = _resolved_config(config)

    phase = "input validation"
    with ShardedEmbeddingReader(embedding_root) as reader:
        if reader.manifest.artifact_type != "evaluation":
            raise ValueError(
                "build-index requires an evaluation embedding artifact"
            )
        _validate_embedding_identity(config, reader)
        identity_payload = {
            "schema": INDEX_BUNDLE_SCHEMA,
            "source_embedding_hash": (
                reader.manifest.semantic_config_hash
            ),
            "checkpoint_sha256": checkpoint_sha256,
            "config": resolved_config,
        }
        identity = canonical_sha256(identity_payload)
        state = _begin_bundle(
            output_root,
            identity=identity,
            resolved_config=resolved_config,
            resume=bool(resume),
        )
        if state == "COMPLETE":
            return _validate_complete_bundle(
                output_root,
                expected_identity=identity,
                expected_config=resolved_config,
                expected_page_ids=reader.page_ids,
            )

        try:
            phase = "checkpoint loading"
            payload = load_sae_checkpoint(
                checkpoint_path,
                map_location="cpu",
            )
            model = _load_model(
                payload,
                config=config,
                reader=reader,
                device=device,
            )

            phase = "recovery-code construction"
            wider_access_page_bows: list[dict[int, float]] | None = (
                [] if config.access_budget > config.recovery_budget else None
            )
            recovery_manifest = write_recovery_code_store(
                output_root / RECOVERY_DIRECTORY,
                _encoded_pages(
                    reader,
                    model,
                    maximum_budget=max(
                        config.access_budget,
                        config.recovery_budget,
                    ),
                    recovery_budget=config.recovery_budget,
                    access_budget=config.access_budget,
                    page_feature_budget=config.page_feature_budget,
                    wider_access_page_bows=wider_access_page_bows,
                    device=next(model.parameters()).device,
                ),
                recovery_k=config.recovery_budget,
                dictionary_size=model.dict_size,
                input_dim=model.input_dim,
                metadata={
                    "source_embedding_hash": (
                        reader.manifest.semantic_config_hash
                    ),
                    "checkpoint_sha256": checkpoint_sha256,
                    "backbone": config.backbone,
                    "access_budget": config.access_budget,
                    "page_feature_budget": config.page_feature_budget,
                    "aggregation": config.aggregation.pooling,
                },
            )

            phase = "sparse access aggregation"
            if config.access_budget <= config.recovery_budget:
                page_bows = _page_bows_from_packed_store(
                    output_root / RECOVERY_DIRECTORY,
                    access_budget=config.access_budget,
                    page_feature_budget=config.page_feature_budget,
                    expected_page_ids=reader.page_ids,
                )
            else:
                if (
                    wider_access_page_bows is None
                    or len(wider_access_page_bows) != len(reader.page_ids)
                ):
                    raise RuntimeError(
                        "wider access codes were not produced for every page"
                    )
                page_bows = wider_access_page_bows

            phase = "sparse-index construction"
            sparse_index, sparse_manifest = build_sparse_index(
                output_root / SPARSE_INDEX_DIRECTORY,
                document_ids=reader.page_ids,
                page_bows=page_bows,
                config=SparseIndexConfig(
                    dictionary_size=model.dict_size,
                    k1=config.bm25.k1,
                    b=config.bm25.b,
                ),
            )
            if sparse_index.document_ids != reader.page_ids:
                raise RuntimeError(
                    "sparse index changed the source page-ID order"
                )

            phase = "bundle commit"
            manifest = {
                **identity_payload,
                "semantic_config_hash": identity,
                "backbone": {
                    "key": config.backbone,
                    "input_dim": model.input_dim,
                    "dictionary_size": model.dict_size,
                },
                "counts": {
                    "pages": len(reader.page_ids),
                    "page_tokens": int(
                        reader.manifest.counts["page_tokens"]
                    ),
                    "postings": sparse_index.number_of_postings,
                },
                "artifacts": {
                    "recovery_codes": {
                        "path": RECOVERY_DIRECTORY,
                        "schema": recovery_manifest["schema"],
                        "identity": recovery_manifest[
                            "artifact_identity"
                        ],
                    },
                    "sparse_index": {
                        "path": SPARSE_INDEX_DIRECTORY,
                        "schema": sparse_manifest.schema,
                        "identity": sparse_manifest.semantic_config_hash,
                    },
                },
            }
            atomic_json_dump(manifest, output_root / MANIFEST_FILE)
            _write_status(
                output_root,
                state="COMPLETE",
                identity=identity,
            )
            _atomic_text(output_root / SUCCESS_FILE, f"{identity}\n")
            return IndexBuildResult(
                semantic_config_hash=identity,
                recovery_artifact_identity=recovery_manifest[
                    "artifact_identity"
                ],
                sparse_index_identity=sparse_manifest.semantic_config_hash,
                pages=len(reader.page_ids),
                page_tokens=int(
                    reader.manifest.counts["page_tokens"]
                ),
                postings=sparse_index.number_of_postings,
            )
        except BaseException as error:
            if output_root.is_dir():
                _write_status(
                    output_root,
                    state="FAILED",
                    identity=identity,
                    phase=phase,
                    error_type=error.__class__.__name__,
                )
                (output_root / SUCCESS_FILE).unlink(missing_ok=True)
            raise


def _validate_config(config: BuildIndexConfig) -> None:
    if config.schema != "reli.build-index.v1":
        raise ValueError("unsupported build-index configuration schema")
    for field, value in (
        ("access_budget", config.access_budget),
        ("recovery_budget", config.recovery_budget),
        ("page_feature_budget", config.page_feature_budget),
    ):
        if (
            not isinstance(value, int)
            or isinstance(value, bool)
            or value <= 0
        ):
            raise ValueError(f"{field} must be a positive integer")
    if config.aggregation.pooling != "sum_log1p":
        raise ValueError("index construction requires sum_log1p pooling")
    if config.recovery_store.index_dtype != "int16":
        raise ValueError("recovery indices must use int16")
    if config.recovery_store.value_dtype != "float16":
        raise ValueError("recovery values must use float16")
    if config.bm25.k1 != 1.5 or config.bm25.b != 0.75:
        raise ValueError(
            "paper-profile index construction requires BM25 k1=1.5 and b=0.75"
        )


def _validate_embedding_identity(
    config: BuildIndexConfig,
    reader: ShardedEmbeddingReader,
) -> None:
    backbone = reader.manifest.backbone
    spec = get_backbone_spec(config.backbone)
    if backbone["key"] != config.backbone:
        raise ValueError(
            "embedding artifact backbone does not match build-index config"
        )
    if int(backbone["embed_dim"]) != spec.expected_dim:
        raise ValueError(
            "embedding dimension does not match the registered backbone"
        )
    if tuple(reader.page_ids) != tuple(
        entry.item_id for entry in reader.page_index
    ):
        raise ValueError("embedding page IDs are inconsistent")


def _load_model(
    payload: Mapping[str, Any],
    *,
    config: BuildIndexConfig,
    reader: ShardedEmbeddingReader,
    device: str | torch.device | None,
) -> TopKSparseAutoencoder:
    model_config = payload["model_config"]
    required = {
        "input_dim",
        "dict_size",
        "top_k",
        "dead_threshold_steps",
        "architecture",
    }
    if set(model_config) != required:
        raise ValueError("SAE checkpoint model_config is not canonical")
    if model_config["architecture"] != "topk_sae":
        raise ValueError("unsupported SAE checkpoint architecture")
    input_dim = int(model_config["input_dim"])
    dictionary_size = int(model_config["dict_size"])
    if input_dim != int(reader.manifest.backbone["embed_dim"]):
        raise ValueError(
            "SAE input dimension does not match embedding dimension"
        )
    if dictionary_size <= 0 or dictionary_size > 32768:
        raise ValueError(
            "SAE dictionary is incompatible with packed int16 codes"
        )
    maximum_budget = max(
        config.access_budget,
        config.recovery_budget,
    )
    if maximum_budget > dictionary_size:
        raise ValueError("requested code budget exceeds SAE dictionary size")

    args = payload.get("args")
    training_config = (
        args.get("config")
        if isinstance(args, Mapping)
        else None
    )
    if (
        not isinstance(training_config, Mapping)
        or training_config.get("backbone") != config.backbone
    ):
        raise ValueError(
            "SAE checkpoint backbone does not match build-index config"
        )
    resolved_device = torch.device(
        device
        if device is not None
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model = TopKSparseAutoencoder(
        input_dim=input_dim,
        dict_size=dictionary_size,
        top_k=int(model_config["top_k"]),
        dead_threshold_steps=int(
            model_config["dead_threshold_steps"]
        ),
    )
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.to(resolved_device)
    model.eval()
    model.requires_grad_(False)
    return model


@torch.inference_mode()
def _encoded_pages(
    reader: ShardedEmbeddingReader,
    model: TopKSparseAutoencoder,
    *,
    maximum_budget: int,
    recovery_budget: int,
    access_budget: int,
    page_feature_budget: int,
    wider_access_page_bows: list[dict[int, float]] | None,
    device: torch.device,
) -> Iterator[RecoveryCodePage]:
    for page_id in reader.page_ids:
        embeddings, _ = reader.load_page(page_id)
        dense = F.normalize(
            embeddings.to(device=device, dtype=torch.float32),
            p=2,
            dim=-1,
        )
        indices, values, _ = model.encode_topk(
            dense,
            top_k=maximum_budget,
        )
        packed_indices = indices.to(
            device="cpu",
            dtype=torch.int16,
        ).contiguous()
        packed_values = values.to(
            device="cpu",
            dtype=torch.float16,
        ).contiguous()
        if not torch.equal(
            packed_indices.to(dtype=indices.dtype, device=indices.device),
            indices,
        ):
            raise ValueError(
                f"indices for {page_id!r} do not round-trip through int16"
            )
        if wider_access_page_bows is not None:
            codes = SparseTokenCodes(
                indices=packed_indices[:, :access_budget],
                values=packed_values[:, :access_budget],
                dict_size=model.dict_size,
            )
            wider_access_page_bows.append(
                prune_page_features(
                    aggregate_page_access_codes(codes),
                    budget=page_feature_budget,
                ).as_mapping()
            )
        yield RecoveryCodePage(
            page_id=page_id,
            indices=packed_indices[:, :recovery_budget],
            values=packed_values[:, :recovery_budget],
        )


def _page_bows_from_packed_store(
    root: Path,
    *,
    access_budget: int,
    page_feature_budget: int,
    expected_page_ids: tuple[str, ...],
) -> list[dict[int, float]]:
    page_bows: list[dict[int, float]] = []
    with PackedRecoveryCodeStore(root) as store:
        if store.page_ids != expected_page_ids:
            raise RuntimeError(
                "recovery store changed the source page-ID order"
            )
        if store.recovery_k < access_budget:
            raise RuntimeError(
                "packed recovery store does not contain the access prefix"
            )
        for page_id in store.page_ids:
            indices, values = store.page_codes(page_id)
            # Copies make the read-only mmap views safe Torch inputs.  Values
            # remain FP16 so aggregation observes the serialized serving data.
            codes = SparseTokenCodes(
                indices=torch.from_numpy(
                    indices[:, :access_budget].copy()
                ),
                values=torch.from_numpy(
                    values[:, :access_budget].copy()
                ),
                dict_size=store.dictionary_size,
            )
            pooled = aggregate_page_access_codes(codes)
            pruned = prune_page_features(
                pooled,
                budget=page_feature_budget,
            )
            page_bows.append(pruned.as_mapping())
    return page_bows


def _resolved_config(config: BuildIndexConfig) -> dict[str, Any]:
    return asdict(config)


def _begin_bundle(
    root: Path,
    *,
    identity: str,
    resolved_config: Mapping[str, Any],
    resume: bool,
) -> str:
    if root.is_symlink():
        raise ValueError("index-bundle output must not be a symlink")
    if root.exists() and any(root.iterdir()):
        if not resume:
            raise FileExistsError(
                f"index-bundle output is not empty: {root}"
            )
        status_path = root / STATUS_FILE
        if not status_path.is_file():
            raise ValueError(
                "cannot resume an index bundle without status.json"
            )
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if (
            status.get("schema") != INDEX_BUNDLE_SCHEMA
            or status.get("semantic_config_hash") != identity
        ):
            raise ValueError(
                "index-bundle resume identity does not match the inputs"
            )
        if status.get("status") == "COMPLETE":
            return "COMPLETE"
        if status.get("status") not in {"BUILDING", "FAILED"}:
            raise ValueError("index-bundle status is not resumable")
        _clear_partial_bundle(root)
    root.mkdir(parents=True, exist_ok=True)
    atomic_json_dump(
        dict(resolved_config),
        root / RESOLVED_CONFIG_FILE,
    )
    _write_status(root, state="BUILDING", identity=identity)
    return "BUILDING"


def _validate_complete_bundle(
    root: Path,
    *,
    expected_identity: str,
    expected_config: Mapping[str, Any],
    expected_page_ids: tuple[str, ...],
) -> IndexBuildResult:
    required = (
        MANIFEST_FILE,
        STATUS_FILE,
        RESOLVED_CONFIG_FILE,
        SUCCESS_FILE,
    )
    missing = [name for name in required if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"completed index bundle is missing: {missing}"
        )
    manifest = json.loads(
        (root / MANIFEST_FILE).read_text(encoding="utf-8")
    )
    status = json.loads(
        (root / STATUS_FILE).read_text(encoding="utf-8")
    )
    resolved = json.loads(
        (root / RESOLVED_CONFIG_FILE).read_text(encoding="utf-8")
    )
    success = (root / SUCCESS_FILE).read_text(
        encoding="utf-8"
    ).strip()
    expected_manifest_fields = {
        "schema",
        "source_embedding_hash",
        "checkpoint_sha256",
        "config",
        "semantic_config_hash",
        "backbone",
        "counts",
        "artifacts",
    }
    if set(manifest) != expected_manifest_fields:
        raise ValueError("index-bundle manifest has unexpected fields")
    manifest_identity_payload = {
        "schema": manifest.get("schema"),
        "source_embedding_hash": manifest.get(
            "source_embedding_hash"
        ),
        "checkpoint_sha256": manifest.get("checkpoint_sha256"),
        "config": manifest.get("config"),
    }
    if (
        manifest.get("schema") != INDEX_BUNDLE_SCHEMA
        or manifest.get("semantic_config_hash") != expected_identity
        or canonical_sha256(manifest_identity_payload)
        != expected_identity
        or manifest.get("config") != expected_config
        or resolved != expected_config
        or status
        != {
            "schema": INDEX_BUNDLE_SCHEMA,
            "status": "COMPLETE",
            "semantic_config_hash": expected_identity,
        }
        or success != expected_identity
    ):
        raise ValueError(
            "index-bundle manifest, status, config, and _SUCCESS disagree"
        )
    artifacts = manifest.get("artifacts")
    if (
        not isinstance(artifacts, Mapping)
        or set(artifacts) != {"recovery_codes", "sparse_index"}
    ):
        raise ValueError("index-bundle artifact mapping is invalid")
    recovery_record = artifacts.get("recovery_codes")
    sparse_record = artifacts.get("sparse_index")
    if (
        not isinstance(recovery_record, Mapping)
        or set(recovery_record) != {"path", "schema", "identity"}
        or recovery_record.get("path") != RECOVERY_DIRECTORY
        or recovery_record.get("schema") != "reli.recovery_codes.v1"
        or not isinstance(sparse_record, Mapping)
        or set(sparse_record) != {"path", "schema", "identity"}
        or sparse_record.get("path") != SPARSE_INDEX_DIRECTORY
        or sparse_record.get("schema") != "reli.sparse_index.v1"
    ):
        raise ValueError("index-bundle child artifact records are invalid")
    with PackedRecoveryCodeStore(
        root / RECOVERY_DIRECTORY
    ) as recovery:
        if recovery.page_ids != expected_page_ids:
            raise ValueError(
                "recovery store page IDs do not match embeddings"
            )
        recovery_identity = recovery.artifact_identity
        page_tokens = recovery.token_count
    sparse_index, sparse_manifest = load_sparse_index(
        root / SPARSE_INDEX_DIRECTORY
    )
    if sparse_index.document_ids != expected_page_ids:
        raise ValueError(
            "sparse index page IDs do not match embeddings"
        )
    if (
        recovery_record.get("identity")
        != recovery_identity
        or sparse_record.get("identity")
        != sparse_manifest.semantic_config_hash
    ):
        raise ValueError(
            "index-bundle child artifact identities disagree"
        )
    counts = manifest.get("counts")
    expected_counts = {
        "pages": len(expected_page_ids),
        "page_tokens": page_tokens,
        "postings": sparse_index.number_of_postings,
    }
    if counts != expected_counts:
        raise ValueError("index-bundle counts disagree with child artifacts")
    return IndexBuildResult(
        semantic_config_hash=expected_identity,
        recovery_artifact_identity=recovery_identity,
        sparse_index_identity=sparse_manifest.semantic_config_hash,
        pages=expected_counts["pages"],
        page_tokens=expected_counts["page_tokens"],
        postings=expected_counts["postings"],
    )


def _clear_partial_bundle(root: Path) -> None:
    for directory in (RECOVERY_DIRECTORY, SPARSE_INDEX_DIRECTORY):
        path = root / directory
        if path.is_symlink():
            raise ValueError("refusing to resume through artifact symlinks")
        if path.is_dir():
            shutil.rmtree(path)
        elif path.exists():
            raise ValueError(f"bundle child is not a directory: {directory}")
    for name in (MANIFEST_FILE, RESOLVED_CONFIG_FILE, SUCCESS_FILE):
        (root / name).unlink(missing_ok=True)


def _write_status(
    root: Path,
    *,
    state: str,
    identity: str,
    phase: str | None = None,
    error_type: str | None = None,
) -> None:
    payload: dict[str, Any] = {
        "schema": INDEX_BUNDLE_SCHEMA,
        "status": state,
        "semantic_config_hash": identity,
    }
    if state == "FAILED":
        payload["phase"] = str(phase)
        payload["error_type"] = str(error_type)
    atomic_json_dump(payload, root / STATUS_FILE)


def _sha256_file(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"SAE checkpoint does not exist: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_text(path: Path, value: str) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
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


__all__ = [
    "INDEX_BUNDLE_SCHEMA",
    "IndexBuildResult",
    "build_index_bundle",
]
