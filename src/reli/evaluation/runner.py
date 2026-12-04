"""Unified quality, storage, and warm-serving latency evaluation.

One invocation evaluates one serving system.  Dataset embeddings, index
bundles, dense page stores, and SAE serving state remain external artifacts;
the result directory records only their portable identities.
"""

from __future__ import annotations

import math
import platform
import statistics
import time
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Callable, Mapping, Sequence

import torch

from reli.data.artifacts import canonical_sha256
from reli.data.readers import ShardedEmbeddingReader
from reli.indexing.bundle import load_sparse_access_bundle
from reli.retrieval.system import ReLIRetrievalConfig, ReLIRetriever
from reli.storage.dense import (
    DensePageStore,
    build_dense_page_store,
)
from reli.storage.sae import (
    export_sae_serving_artifact,
    load_sae_serving_artifact,
)

from .artifacts import (
    LoadedEvaluationArtifact,
    load_evaluation_artifact,
    write_evaluation_artifact,
)
from .config import (
    EvaluationConfig,
    EvaluationDataset,
    parse_evaluation_config,
)
from .metrics import (
    aggregate_latency_repeats,
    equal_weighted_dataset_mean,
    ndcg_at_k,
)
from .sampling import (
    LatencySampleManifest,
    build_latency_sample_manifest,
)
from .systems import (
    ReLISystem,
    RetrievalSystem,
    StorageComponent,
    StorageFootprint,
    StoredDenseRetriever,
    UncompressedRetriever,
    merge_storage_components,
    reli_storage_footprint,
    stored_dense_storage_footprint,
    uncompressed_storage_footprint,
)


@dataclass(frozen=True, slots=True)
class EvaluationRuntimePaths:
    """Runtime-only artifact locations excluded from scientific config."""

    embedding_root: Path
    output_dir: Path
    index_root: Path | None = None
    checkpoint: Path | None = None
    serving_state_root: Path | None = None
    dense_store_root: Path | None = None


@dataclass(frozen=True, slots=True)
class _ServingIdentity:
    root: Path
    artifact_identity: str
    checkpoint_sha256: str
    input_dim: int
    dictionary_size: int


@dataclass(frozen=True, slots=True)
class _DatasetResources:
    dataset: EvaluationDataset
    embedding_path: Path
    index_path: Path | None
    dense_store_path: Path | None
    sample: LatencySampleManifest
    identities: Mapping[str, str]
    access_budget: int | None = None
    recovery_budget: int | None = None


@dataclass(frozen=True, slots=True)
class _DatasetEvaluation:
    per_query: tuple[dict[str, object], ...]
    per_dataset: tuple[dict[str, object], ...]
    latency_by_repeat: tuple[float, ...]
    quality: float
    quality_query_count: int
    latency_query_count: int


def run_evaluation(
    config: EvaluationConfig,
    *,
    embedding_root: str | Path,
    output_dir: str | Path,
    index_root: str | Path | None = None,
    checkpoint: str | Path | None = None,
    serving_state_root: str | Path | None = None,
    dense_store_root: str | Path | None = None,
    device: str | torch.device | None = None,
    resume: bool = False,
) -> LoadedEvaluationArtifact:
    """Evaluate one configured system and write an identity-bound artifact."""

    config = parse_evaluation_config(config.to_dict())
    if config.retrieval.rank_limit < 5:
        raise ValueError("retrieval.rank_limit must be at least 5 for nDCG@5")
    paths = _runtime_paths(
        config,
        embedding_root=embedding_root,
        output_dir=output_dir,
        index_root=index_root,
        checkpoint=checkpoint,
        serving_state_root=serving_state_root,
        dense_store_root=dense_store_root,
    )
    resolved_device = torch.device(
        device
        if device is not None
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    if resolved_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    execution = _execution_provenance(resolved_device)

    if paths.output_dir.exists():
        if paths.output_dir.is_symlink() or not paths.output_dir.is_dir():
            raise ValueError("evaluation output must be a directory")
    if paths.output_dir.exists() and not resume:
        if any(paths.output_dir.iterdir()):
            raise FileExistsError(
                f"evaluation output is not empty: {paths.output_dir}"
            )

    serving = _prepare_serving_identity(config, paths)
    resources, prepared_identities = _prepare_resources(
        config,
        paths,
        serving=serving,
    )
    input_identities = dict(prepared_identities)
    execution_identity = canonical_sha256(execution)
    input_identities["execution"] = execution_identity
    samples = tuple(resource.sample for resource in resources)
    if resume:
        completed = _load_completed_resume(
            paths.output_dir,
            config=config,
            input_identities=input_identities,
            samples=samples,
        )
        if completed is not None:
            return completed

    per_query: list[dict[str, object]] = []
    per_dataset: list[dict[str, object]] = []
    storage_rows: list[dict[str, object]] = []
    suite_storage_components: list[StorageComponent] = []
    quality_by_dataset: dict[str, float] = {}
    repeat_dataset_latency = [
        {} for _ in config.latency.repeat_seeds
    ]
    quality_query_count = 0
    latency_query_count = 0

    for resource in resources:
        reader = ShardedEmbeddingReader(resource.embedding_path)
        system: RetrievalSystem | None = None
        try:
            _validate_embedding_reader(
                reader,
                config=config,
                dataset=resource.dataset,
            )
            system, footprint = _open_system(
                config,
                resource,
                paths=paths,
                serving=serving,
                device=resolved_device,
                reader=reader,
            )
            measured = _evaluate_dataset(
                config,
                resource.dataset,
                reader,
                system,
                resource.sample,
                device=resolved_device,
            )
            per_query.extend(measured.per_query)
            per_dataset.extend(measured.per_dataset)
            quality_by_dataset[resource.dataset.name] = measured.quality
            quality_query_count += measured.quality_query_count
            latency_query_count += measured.latency_query_count
            for repeat_index, latency_ms in enumerate(
                measured.latency_by_repeat
            ):
                repeat_dataset_latency[repeat_index][
                    resource.dataset.name
                ] = latency_ms

            logical_total = _logical_total(footprint)
            suite_storage_components.extend(footprint.components)
            per_dataset.append(
                _dataset_row(
                    record_type="storage",
                    config=config,
                    dataset=resource.dataset.name,
                    query_count=0,
                    repeat_index=None,
                    repeat_seed=None,
                    ndcg_at_5=None,
                    latency_ms=None,
                    serialized_bytes=footprint.serialized_bytes,
                    logical_bytes=logical_total,
                )
            )
            storage_rows.extend(
                _storage_records(
                    config,
                    resource.dataset.name,
                    footprint,
                    logical_total=logical_total,
                )
            )
        finally:
            if system is not None:
                system.close()  # type: ignore[attr-defined]
            reader.close()

    repeat_values, latency_median = aggregate_latency_repeats(
        repeat_dataset_latency
    )
    suite_footprint = merge_storage_components(
        tuple(suite_storage_components)
    )
    per_repeat = tuple(
        {
            "system": config.system,
            "suite": config.suite,
            "repeat_index": repeat_index,
            "repeat_seed": config.latency.repeat_seeds[repeat_index],
            "dataset_count": len(config.datasets),
            "query_count": latency_query_count,
            "latency_ms": latency_ms,
        }
        for repeat_index, latency_ms in enumerate(repeat_values)
    )
    aggregate_logical = _logical_total(suite_footprint)
    aggregate = {
        "system": config.system,
        "suite": config.suite,
        "dataset_count": len(config.datasets),
        "quality_query_count": quality_query_count,
        "latency_query_count": latency_query_count,
        "ndcg_at_5": equal_weighted_dataset_mean(quality_by_dataset),
        "latency_ms": latency_median,
        "serialized_bytes": suite_footprint.serialized_bytes,
        "logical_bytes": aggregate_logical,
        "rank_limit": config.retrieval.rank_limit,
        "execution_identity": execution_identity,
        **execution,
    }
    return write_evaluation_artifact(
        paths.output_dir,
        config=config,
        input_identities=input_identities,
        sample_manifests=samples,
        per_query=per_query,
        per_dataset=per_dataset,
        per_repeat=per_repeat,
        aggregate=aggregate,
        storage=storage_rows,
        resume=resume,
    )


def _runtime_paths(
    config: EvaluationConfig,
    *,
    embedding_root: str | Path,
    output_dir: str | Path,
    index_root: str | Path | None,
    checkpoint: str | Path | None,
    serving_state_root: str | Path | None,
    dense_store_root: str | Path | None,
) -> EvaluationRuntimePaths:
    embeddings = Path(embedding_root)
    if embeddings.is_symlink() or not embeddings.is_dir():
        raise FileNotFoundError(
            f"embedding root is not a directory: {embeddings}"
        )
    requires_index = config.system in {"reli", "stored_dense"}
    requires_dense = config.system in {"uncompressed", "stored_dense"}
    if requires_index and any(
        value is None for value in (index_root, serving_state_root)
    ):
        raise ValueError(
            f"{config.system} requires index_root and serving_state_root"
        )
    if requires_dense and dense_store_root is None:
        raise ValueError(f"{config.system} requires dense_store_root")

    index = None if index_root is None else Path(index_root)
    if requires_index and (
        index is None or index.is_symlink() or not index.is_dir()
    ):
        raise FileNotFoundError(f"index root is not a directory: {index}")
    checkpoint_path = None if checkpoint is None else Path(checkpoint)
    if checkpoint_path is not None and (
        checkpoint_path.is_symlink() or not checkpoint_path.is_file()
    ):
        raise FileNotFoundError(
            f"SAE checkpoint is not a regular file: {checkpoint_path}"
        )
    return EvaluationRuntimePaths(
        embedding_root=embeddings,
        output_dir=Path(output_dir),
        index_root=index,
        checkpoint=checkpoint_path,
        serving_state_root=(
            None
            if serving_state_root is None
            else Path(serving_state_root)
        ),
        dense_store_root=(
            None if dense_store_root is None else Path(dense_store_root)
        ),
    )


def _prepare_serving_identity(
    config: EvaluationConfig,
    paths: EvaluationRuntimePaths,
) -> _ServingIdentity | None:
    if config.system == "uncompressed":
        return None
    assert paths.serving_state_root is not None
    role = "reli" if config.system == "reli" else "access"
    root = paths.serving_state_root
    if root.is_symlink():
        raise ValueError("SAE serving-state root must not be a symlink")
    if not root.exists():
        if paths.checkpoint is None:
            raise ValueError(
                "checkpoint is required to create a missing SAE serving "
                "artifact"
            )
        root.parent.mkdir(parents=True, exist_ok=True)
        artifact = export_sae_serving_artifact(
            paths.checkpoint,
            root,
            role=role,
        )
    else:
        artifact = load_sae_serving_artifact(
            root,
            expected_checkpoint=paths.checkpoint,
            expected_backbone=config.backbone,
            expected_role=role,
        )
    if artifact.backbone_key != config.backbone:
        raise ValueError(
            "SAE serving artifact backbone disagrees with evaluation config"
        )
    return _ServingIdentity(
        root=root,
        artifact_identity=artifact.artifact_identity,
        checkpoint_sha256=artifact.checkpoint_sha256,
        input_dim=artifact.input_dim,
        dictionary_size=artifact.dictionary_size,
    )


def _prepare_resources(
    config: EvaluationConfig,
    paths: EvaluationRuntimePaths,
    *,
    serving: _ServingIdentity | None,
) -> tuple[tuple[_DatasetResources, ...], dict[str, str]]:
    resources: list[_DatasetResources] = []
    all_identities: dict[str, str] = {}
    if serving is not None:
        all_identities["checkpoint"] = serving.checkpoint_sha256
        all_identities["sae_serving"] = serving.artifact_identity

    for dataset in config.datasets:
        embedding_path = _resolve_artifact_subdir(
            paths.embedding_root,
            dataset.artifact_subdir,
        )
        reader = ShardedEmbeddingReader(embedding_path)
        try:
            _validate_embedding_reader(reader, config=config, dataset=dataset)
            sample = build_latency_sample_manifest(
                reader.query_ids,
                suite=config.suite,
                dataset=dataset.name,
                query_limit=config.latency.query_limit,
                warmup_limit=config.latency.warmup_limit,
                selection_seed=config.latency.selection_seed,
                repeat_seeds=config.latency.repeat_seeds,
            )
            identities = {
                f"embeddings:{dataset.name}": (
                    reader.manifest.semantic_config_hash
                )
            }
            dense_path = _prepare_dense_store(
                config,
                paths,
                dataset,
                reader,
                identities=identities,
            )
            (
                index_path,
                access_budget,
                recovery_budget,
            ) = _prepare_index(
                config,
                paths,
                dataset,
                reader,
                dense_path=dense_path,
                serving=serving,
                identities=identities,
            )
        finally:
            reader.close()
        overlap = set(all_identities) & set(identities)
        if overlap:
            raise ValueError(
                f"duplicate evaluation input identities: {sorted(overlap)}"
            )
        all_identities.update(identities)
        resources.append(
            _DatasetResources(
                dataset=dataset,
                embedding_path=embedding_path,
                index_path=index_path,
                dense_store_path=dense_path,
                sample=sample,
                identities=identities,
                access_budget=access_budget,
                recovery_budget=recovery_budget,
            )
        )
    return tuple(resources), all_identities


def _prepare_dense_store(
    config: EvaluationConfig,
    paths: EvaluationRuntimePaths,
    dataset: EvaluationDataset,
    reader: ShardedEmbeddingReader,
    *,
    identities: dict[str, str],
) -> Path | None:
    if config.system not in {"uncompressed", "stored_dense"}:
        return None
    assert paths.dense_store_root is not None
    dense_path = _resolve_artifact_subdir(
        paths.dense_store_root,
        dataset.artifact_subdir,
    )
    if not dense_path.exists():
        dense_path.parent.mkdir(parents=True, exist_ok=True)
        build_dense_page_store(
            dense_path,
            reader,
            page_batch_size=config.retrieval.page_batch_size,
        )
    store = DensePageStore(dense_path)
    try:
        _validate_dense_store(store, reader, config=config)
        identities[f"dense_store:{dataset.name}"] = (
            store.artifact_identity
        )
    finally:
        store.close()
    return dense_path


def _prepare_index(
    config: EvaluationConfig,
    paths: EvaluationRuntimePaths,
    dataset: EvaluationDataset,
    reader: ShardedEmbeddingReader,
    *,
    dense_path: Path | None,
    serving: _ServingIdentity | None,
    identities: dict[str, str],
) -> tuple[Path | None, int | None, int | None]:
    if config.system not in {"reli", "stored_dense"}:
        return None, None, None
    assert paths.index_root is not None
    assert serving is not None
    index_path = _resolve_artifact_subdir(
        paths.index_root,
        dataset.artifact_subdir,
    )
    bundle = load_sparse_access_bundle(
        index_path,
        checkpoint=paths.checkpoint,
    )
    try:
        _validate_index_expectation(config, bundle.config)
        if bundle.config.backbone != config.backbone:
            raise ValueError(
                "index-bundle backbone disagrees with evaluation config"
            )
        if (
            bundle.manifest["source_embedding_hash"]
            != reader.manifest.semantic_config_hash
        ):
            raise ValueError(
                "index bundle was not built from the configured embeddings"
            )
        if (
            str(bundle.manifest["checkpoint_sha256"])
            != serving.checkpoint_sha256
        ):
            raise ValueError(
                "index bundle and SAE serving artifact use different "
                "checkpoints"
            )
        backbone = bundle.manifest["backbone"]
        if (
            int(backbone["input_dim"]) != serving.input_dim
            or int(backbone["dictionary_size"])
            != serving.dictionary_size
        ):
            raise ValueError(
                "index bundle and SAE serving artifact disagree"
            )
        if dense_path is not None:
            dense = DensePageStore(dense_path)
            try:
                if tuple(dense.page_ids) != tuple(bundle.index.document_ids):
                    raise ValueError(
                        "dense store and sparse index use different page order"
                    )
            finally:
                dense.close()
        identities[f"index_bundle:{dataset.name}"] = str(
            bundle.manifest["semantic_config_hash"]
        )
        access_budget = bundle.config.access_budget
        recovery_budget = bundle.config.recovery_budget
    finally:
        close = getattr(bundle, "close", None)
        if callable(close):
            close()
    return index_path, access_budget, recovery_budget


def _validate_index_expectation(
    config: EvaluationConfig,
    bundle_config: object,
) -> None:
    """Bind a serving bundle to the index identity in the run config."""

    expected = config.index
    if expected is None:
        raise ValueError(
            f"{config.system} evaluation is missing its index expectation"
        )
    observed = {
        "access_budget": getattr(bundle_config, "access_budget"),
        "recovery_budget": getattr(bundle_config, "recovery_budget"),
        "page_feature_budget": getattr(
            bundle_config,
            "page_feature_budget",
        ),
        "aggregation.pooling": getattr(
            getattr(bundle_config, "aggregation"),
            "pooling",
        ),
        "bm25.k1": getattr(getattr(bundle_config, "bm25"), "k1"),
        "bm25.b": getattr(getattr(bundle_config, "bm25"), "b"),
    }
    required = {
        "access_budget": expected.access_budget,
        "recovery_budget": expected.recovery_budget,
        "page_feature_budget": expected.page_feature_budget,
        "aggregation.pooling": expected.aggregation.pooling,
        "bm25.k1": expected.bm25.k1,
        "bm25.b": expected.bm25.b,
    }
    disagreements = [
        f"{field}: expected {required[field]!r}, got {observed[field]!r}"
        for field in required
        if observed[field] != required[field]
    ]
    if disagreements:
        raise ValueError(
            "index bundle disagrees with evaluation config ("
            + "; ".join(disagreements)
            + ")"
        )


def _validate_embedding_reader(
    reader: ShardedEmbeddingReader,
    *,
    config: EvaluationConfig,
    dataset: EvaluationDataset,
) -> None:
    if reader.manifest.artifact_type != "evaluation":
        raise ValueError(
            f"{dataset.name} is not an evaluation embedding artifact"
        )
    if reader.manifest.backbone.get("key") != config.backbone:
        raise ValueError(
            f"{dataset.name} embedding backbone disagrees with config"
        )
    if not reader.query_ids or not reader.page_ids:
        raise ValueError(f"{dataset.name} embeddings must not be empty")


def _validate_dense_store(
    store: DensePageStore,
    reader: ShardedEmbeddingReader,
    *,
    config: EvaluationConfig,
) -> None:
    if store.source_embedding_semantic_hash != (
        reader.manifest.semantic_config_hash
    ):
        raise ValueError(
            "dense page store was not built from the configured embeddings"
        )
    if tuple(store.page_ids) != tuple(reader.page_ids):
        raise ValueError(
            "dense page store and embedding artifact use different page order"
        )
    expected_dim = int(reader.manifest.backbone["embed_dim"])
    if store.input_dim != expected_dim:
        raise ValueError("dense page store has the wrong embedding dimension")
    if reader.manifest.backbone.get("key") != config.backbone:
        raise ValueError("dense page store backbone disagrees with config")


def _open_system(
    config: EvaluationConfig,
    resource: _DatasetResources,
    *,
    paths: EvaluationRuntimePaths,
    serving: _ServingIdentity | None,
    device: torch.device,
    reader: ShardedEmbeddingReader,
) -> tuple[RetrievalSystem, StorageFootprint]:
    if config.system == "uncompressed":
        assert resource.dense_store_path is not None
        dense = DensePageStore(resource.dense_store_path)
        try:
            _validate_dense_store(dense, reader, config=config)
            footprint = uncompressed_storage_footprint(dense)
            system = UncompressedRetriever(
                dense,
                page_batch_size=config.retrieval.page_batch_size,
                device=device,
            )
            return system, footprint
        except BaseException:
            dense.close()
            raise

    assert resource.index_path is not None
    assert serving is not None
    retrieval = _retrieval_config(config, resource)
    if config.system == "reli":
        retriever = ReLIRetriever.from_serving_artifacts(
            resource.index_path,
            serving.root,
            retrieval,
            device=device,
        )
        try:
            footprint = reli_storage_footprint(
                bundle_root=resource.index_path,
                sae_artifacts=(serving.root,),
            )
            return ReLISystem(retriever), footprint
        except BaseException:
            retriever.close()
            raise

    assert resource.dense_store_path is not None
    dense = DensePageStore(resource.dense_store_path)
    try:
        _validate_dense_store(dense, reader, config=config)
        system = StoredDenseRetriever.from_serving_artifacts(
            resource.index_path,
            serving.root,
            dense,
            retrieval,
            device=device,
        )
        footprint = stored_dense_storage_footprint(
            dense,
            bundle_root=resource.index_path,
            sae_artifacts=(serving.root,),
        )
        return system, footprint
    except BaseException:
        dense.close()
        raise


def _retrieval_config(
    config: EvaluationConfig,
    resource: _DatasetResources,
) -> ReLIRetrievalConfig:
    if resource.access_budget is None or resource.recovery_budget is None:
        raise ValueError("retrieval budgets are missing from dataset resources")
    return ReLIRetrievalConfig(
        access_budget=resource.access_budget,
        recovery_budget=resource.recovery_budget,
        candidate_budget=config.retrieval.candidate_budget,
        query_feature_budget=config.retrieval.query_feature_budget,
        candidate_page_batch_size=config.retrieval.page_batch_size,
        reconstruction_chunk_tokens=(
            config.retrieval.reconstruction_chunk_tokens
        ),
        reconstruction_backend=config.retrieval.reconstruction_backend,
    )


def _evaluate_dataset(
    config: EvaluationConfig,
    dataset: EvaluationDataset,
    reader: ShardedEmbeddingReader,
    system: RetrievalSystem,
    sample: LatencySampleManifest,
    *,
    device: torch.device,
    clock: Callable[[], float] = time.perf_counter,
    synchronize: Callable[[], None] | None = None,
) -> _DatasetEvaluation:
    """Run latency before quality for one already loaded serving system."""

    prepared = {
        query_id: system.prepare_query(reader.load_query(query_id))
        for query_id in reader.query_ids
    }
    sync = (
        synchronize
        if synchronize is not None
        else lambda: _synchronize_device(device)
    )
    for query_id in sample.warmup_query_ids:
        result = system.search_prepared(
            prepared[query_id],
            rank_limit=config.retrieval.rank_limit,
        )
        _materialize_host_topk(result)
    sync()

    per_query: list[dict[str, object]] = []
    per_dataset: list[dict[str, object]] = []
    latency_by_repeat: list[float] = []
    for repeat_index, query_order in enumerate(sample.repeat_query_ids):
        repeat_seed = sample.repeat_seeds[repeat_index]
        query_latencies: list[float] = []
        for order_index, query_id in enumerate(query_order):
            sync()
            started = clock()
            result = system.search_prepared(
                prepared[query_id],
                rank_limit=config.retrieval.rank_limit,
            )
            _materialize_host_topk(result)
            sync()
            latency_ms = (clock() - started) * 1000.0
            if not math.isfinite(latency_ms) or latency_ms < 0:
                raise RuntimeError("latency measurement must be finite")
            query_latencies.append(latency_ms)
            per_query.append(
                _query_row(
                    record_type="latency",
                    config=config,
                    dataset=dataset.name,
                    query_id=query_id,
                    repeat_index=repeat_index,
                    repeat_seed=repeat_seed,
                    order_index=order_index,
                    ndcg_at_5=None,
                    latency_ms=latency_ms,
                    rank_count=len(result.ranked_page_ids),
                    candidate_count=len(result.candidate_page_ids),
                )
            )
        repeat_latency = statistics.fmean(query_latencies)
        latency_by_repeat.append(repeat_latency)
        per_dataset.append(
            _dataset_row(
                record_type="latency",
                config=config,
                dataset=dataset.name,
                query_count=len(query_latencies),
                repeat_index=repeat_index,
                repeat_seed=repeat_seed,
                ndcg_at_5=None,
                latency_ms=repeat_latency,
                serialized_bytes=None,
                logical_bytes=None,
            )
        )

    if set(reader.qrels) != set(reader.query_ids):
        raise ValueError(
            f"{dataset.name} qrels must cover every evaluation query"
        )
    quality_values: list[float] = []
    for query_id in reader.query_ids:
        result = system.search_prepared(
            prepared[query_id],
            rank_limit=config.retrieval.rank_limit,
        )
        score = 100.0 * ndcg_at_k(
            result.ranked_page_ids,
            reader.qrels[query_id],
            k=5,
        )
        quality_values.append(score)
        per_query.append(
            _query_row(
                record_type="quality",
                config=config,
                dataset=dataset.name,
                query_id=query_id,
                repeat_index=None,
                repeat_seed=None,
                order_index=None,
                ndcg_at_5=score,
                latency_ms=None,
                rank_count=len(result.ranked_page_ids),
                candidate_count=len(result.candidate_page_ids),
            )
        )
    dataset_quality = statistics.fmean(quality_values)
    per_dataset.append(
        _dataset_row(
            record_type="quality",
            config=config,
            dataset=dataset.name,
            query_count=len(quality_values),
            repeat_index=None,
            repeat_seed=None,
            ndcg_at_5=dataset_quality,
            latency_ms=None,
            serialized_bytes=None,
            logical_bytes=None,
        )
    )
    return _DatasetEvaluation(
        per_query=tuple(per_query),
        per_dataset=tuple(per_dataset),
        latency_by_repeat=tuple(latency_by_repeat),
        quality=dataset_quality,
        quality_query_count=len(quality_values),
        latency_query_count=len(sample.measured_query_ids),
    )


def _materialize_host_topk(result: object) -> None:
    ranked_ids = tuple(getattr(result, "ranked_page_ids"))
    ranked_scores = tuple(
        float(value) for value in getattr(result, "ranked_scores")
    )
    if len(ranked_ids) != len(ranked_scores):
        raise RuntimeError("serving system returned an invalid ranking")
    # Constructing the tuples above makes device-backed IDs or scores an
    # explicit part of the timed query boundary.


def _synchronize_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _execution_provenance(device: torch.device) -> dict[str, object]:
    """Return non-identifying runtime facts that affect measured latency."""

    if device.type == "cuda":
        device_index = (
            torch.cuda.current_device()
            if device.index is None
            else int(device.index)
        )
        device_name = torch.cuda.get_device_name(device_index)
    else:
        device_index = device.index
        device_name = platform.processor() or platform.machine() or device.type
    return {
        "device_type": device.type,
        "device_index": device_index,
        "device_name": device_name,
        "python_version": platform.python_version(),
        "torch_version": str(torch.__version__),
        "cuda_version": (
            None if torch.version.cuda is None else str(torch.version.cuda)
        ),
    }


def _query_row(
    *,
    record_type: str,
    config: EvaluationConfig,
    dataset: str,
    query_id: str,
    repeat_index: int | None,
    repeat_seed: int | None,
    order_index: int | None,
    ndcg_at_5: float | None,
    latency_ms: float | None,
    rank_count: int,
    candidate_count: int,
) -> dict[str, object]:
    return {
        "record_type": record_type,
        "system": config.system,
        "suite": config.suite,
        "dataset": dataset,
        "query_id": query_id,
        "repeat_index": repeat_index,
        "repeat_seed": repeat_seed,
        "order_index": order_index,
        "ndcg_at_5": ndcg_at_5,
        "latency_ms": latency_ms,
        "rank_count": rank_count,
        "candidate_count": candidate_count,
    }


def _dataset_row(
    *,
    record_type: str,
    config: EvaluationConfig,
    dataset: str,
    query_count: int,
    repeat_index: int | None,
    repeat_seed: int | None,
    ndcg_at_5: float | None,
    latency_ms: float | None,
    serialized_bytes: int | None,
    logical_bytes: int | None,
) -> dict[str, object]:
    return {
        "record_type": record_type,
        "system": config.system,
        "suite": config.suite,
        "dataset": dataset,
        "repeat_index": repeat_index,
        "repeat_seed": repeat_seed,
        "query_count": query_count,
        "ndcg_at_5": ndcg_at_5,
        "latency_ms": latency_ms,
        "serialized_bytes": serialized_bytes,
        "logical_bytes": logical_bytes,
    }


def _storage_records(
    config: EvaluationConfig,
    dataset: str,
    footprint: StorageFootprint,
    *,
    logical_total: int | None,
) -> tuple[dict[str, object], ...]:
    return tuple(
        {
            "system": config.system,
            "suite": config.suite,
            "dataset": dataset,
            "component": component.name,
            "serialized_bytes": component.serialized_bytes,
            "logical_bytes": component.logical_bytes,
            "total_serialized_bytes": footprint.serialized_bytes,
            "total_logical_bytes": logical_total,
        }
        for component in footprint.components
    )


def _logical_total(footprint: StorageFootprint) -> int | None:
    values = [
        component.logical_bytes
        for component in footprint.components
        if component.logical_bytes is not None
    ]
    return None if not values else sum(values)


def _resolve_artifact_subdir(
    root: Path,
    relative: str,
) -> Path:
    """Resolve a configured POSIX subdirectory without allowing escape."""

    parts = PurePosixPath(relative).parts
    candidate = root.joinpath(*parts)
    resolved_root = root.resolve(strict=False)
    resolved_candidate = candidate.resolve(strict=False)
    try:
        resolved_candidate.relative_to(resolved_root)
    except ValueError as error:
        raise ValueError(
            f"artifact subdirectory escapes its runtime root: {relative!r}"
        ) from error
    return candidate


def _load_completed_resume(
    output_dir: Path,
    *,
    config: EvaluationConfig,
    input_identities: Mapping[str, str],
    samples: Sequence[LatencySampleManifest],
) -> LoadedEvaluationArtifact | None:
    if not output_dir.exists():
        return None
    if output_dir.is_symlink():
        raise ValueError("evaluation output must not be a symlink")
    success = output_dir / "_SUCCESS"
    if not success.is_file():
        return None
    loaded = load_evaluation_artifact(output_dir)
    if loaded.config != config:
        raise ValueError(
            "completed evaluation has a different scientific identity"
        )
    if dict(loaded.manifest["input_identities"]) != dict(
        sorted(input_identities.items())
    ):
        raise ValueError(
            "completed evaluation has a different scientific identity"
        )
    if tuple(loaded.sample_manifests) != tuple(samples):
        raise ValueError(
            "completed evaluation has a different scientific identity"
        )
    return loaded


__all__ = [
    "EvaluationRuntimePaths",
    "run_evaluation",
]
