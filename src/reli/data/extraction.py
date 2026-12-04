"""Shared embedding extraction pipeline for training and evaluation data."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Protocol, Sequence, TypeVar

from reli.backbones import FrozenVDRAdapter

from .artifacts import (
    EmbeddingManifest,
    EmbeddingShardWriter,
    begin_artifact,
    canonical_sha256,
    commit_artifact,
    fail_artifact,
)
from .readers import ShardedEmbeddingReader
from .records import PageRecord, QueryRecord, RelevanceJudgment
from .sampling import SamplingPlan
from .training_sources import LoadedTrainingSource


class RetrievalDataset(Protocol):
    """Streaming evaluation-dataset interface consumed by extraction."""

    @property
    def identity(self) -> Any: ...

    def iter_pages(self) -> Iterator[PageRecord]: ...

    def iter_queries(self) -> Iterator[QueryRecord]: ...

    def iter_qrels(self) -> Iterator[RelevanceJudgment]: ...


@dataclass(frozen=True, slots=True)
class ExtractionOptions:
    """Runtime-independent extraction parameters stored in artifact identity."""

    page_batch_size: int = 2
    query_batch_size: int = 64
    tokens_per_shard: int = 100_000
    page_token_mode: str = "all_valid"

    def __post_init__(self) -> None:
        if min(
            self.page_batch_size,
            self.query_batch_size,
            self.tokens_per_shard,
        ) <= 0:
            raise ValueError("extraction batch and shard sizes must be positive")
        if self.page_token_mode not in {"all_valid", "visual_only"}:
            raise ValueError("unsupported page_token_mode")


T = TypeVar("T")


def _batches(values: Iterable[T], batch_size: int) -> Iterator[list[T]]:
    batch: list[T] = []
    for value in values:
        batch.append(value)
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def _portable_identity(value: Any, *, context: str) -> dict[str, Any]:
    if isinstance(value, Mapping):
        payload = dict(value)
    elif hasattr(value, "to_manifest"):
        payload = dict(value.to_manifest())
    elif hasattr(value, "to_dict"):
        payload = dict(value.to_dict())
    else:
        raise TypeError(f"{context} identity must be a mapping or dataclass view")
    return payload


def _backbone_identity(
    adapter: FrozenVDRAdapter,
    options: ExtractionOptions,
) -> dict[str, Any]:
    if not adapter.is_loaded or adapter.embed_dim is None:
        raise RuntimeError("the frozen backbone adapter must be loaded first")
    key = getattr(adapter, "backbone_key", adapter.model_key)
    identity = {
        "key": str(key),
        "model_id": adapter.model_id,
        "revision": adapter.resolved_revision,
        "embed_dim": int(adapter.embed_dim),
        "dtype": "bfloat16",
        "normalized": False,
        "page_token_mode": options.page_token_mode,
    }
    if adapter.uses_max_num_visual_tokens:
        identity["max_num_visual_tokens"] = int(
            adapter.max_num_visual_tokens
        )
    return identity


def _rgb(image: Any) -> Any:
    return image.convert("RGB") if hasattr(image, "convert") else image


def _write_pages(
    records: Iterable[PageRecord],
    *,
    writer: EmbeddingShardWriter,
    adapter: FrozenVDRAdapter,
    options: ExtractionOptions,
    partition_by_source: bool = False,
) -> None:
    existing = writer.entries
    position = 0
    pending: list[PageRecord] = []
    current_source: str | None = None

    def encode_pending() -> None:
        if not pending:
            return
        outputs = adapter.encode_pages(
            [_rgb(record.image) for record in pending],
            options.page_token_mode,
        )
        for record, output in zip(pending, outputs):
            writer.add(
                record.page_id,
                output.embeddings,
                visual_mask=output.visual_mask,
            )
        pending.clear()

    for record in records:
        if partition_by_source:
            source = _training_source(record.page_id, kind="page")
            if current_source is not None and source != current_source:
                encode_pending()
                writer.flush()
            current_source = source
        if position < len(existing):
            if existing[position].item_id != record.page_id:
                raise ValueError(
                    "resumable page shards are not a prefix of the dataset order"
                )
        else:
            pending.append(record)
            if len(pending) == options.page_batch_size:
                encode_pending()
        position += 1
    encode_pending()
    if position < len(existing):
        raise ValueError("resumable page shards contain IDs beyond the dataset")


def _write_queries(
    records: Iterable[QueryRecord],
    *,
    writer: EmbeddingShardWriter,
    adapter: FrozenVDRAdapter,
    options: ExtractionOptions,
    partition_by_source: bool = False,
) -> None:
    existing = writer.entries
    position = 0
    pending: list[QueryRecord] = []
    current_source: str | None = None

    def encode_pending() -> None:
        if not pending:
            return
        outputs = adapter.encode_queries([record.text for record in pending])
        for record, output in zip(pending, outputs):
            writer.add(record.query_id, output)
        pending.clear()

    for record in records:
        if partition_by_source:
            source = _training_source(record.query_id, kind="query")
            if current_source is not None and source != current_source:
                encode_pending()
                writer.flush()
            current_source = source
        if position < len(existing):
            if existing[position].item_id != record.query_id:
                raise ValueError(
                    "resumable query shards are not a prefix of the dataset order"
                )
        else:
            pending.append(record)
            if len(pending) == options.query_batch_size:
                encode_pending()
        position += 1
    encode_pending()
    if position < len(existing):
        raise ValueError("resumable query shards contain IDs beyond the dataset")


def _training_source(item_id: str, *, kind: str) -> str:
    marker = f":{kind}:"
    if marker not in item_id:
        raise ValueError(
            f"training {kind} ID does not encode its source: {item_id!r}"
        )
    source, local_id = item_id.rsplit(marker, 1)
    if not source or not local_id:
        raise ValueError(f"invalid source-qualified {kind} ID: {item_id!r}")
    return source


def _qrels_map(
    judgments: Iterable[RelevanceJudgment],
) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = {}
    for judgment in judgments:
        relevant = qrels.setdefault(judgment.query_id, {})
        previous = relevant.get(judgment.page_id)
        if previous is not None and previous != judgment.relevance:
            raise ValueError(
                "duplicate qrels contain conflicting relevance values for "
                f"{judgment.query_id!r}, {judgment.page_id!r}"
            )
        relevant[judgment.page_id] = judgment.relevance
    return qrels


def _extract(
    *,
    root: Path,
    adapter: FrozenVDRAdapter,
    options: ExtractionOptions,
    artifact_type: str,
    dataset_identity: Mapping[str, Any],
    selection: Mapping[str, Any],
    pages: Iterable[PageRecord],
    queries: Iterable[QueryRecord],
    judgments: Iterable[RelevanceJudgment],
    resume: bool,
) -> EmbeddingManifest:
    backbone = _backbone_identity(adapter, options)
    provisional = EmbeddingManifest.create(
        artifact_type=artifact_type,
        dataset=dataset_identity,
        backbone=backbone,
        selection=selection,
        counts={
            "pages": 0,
            "queries": 0,
            "qrels": 0,
            "page_tokens": 0,
            "query_tokens": 0,
        },
    )
    should_run = begin_artifact(
        root,
        semantic_config_hash=provisional.semantic_config_hash,
        resume=resume,
    )
    if not should_run:
        return ShardedEmbeddingReader(root).manifest

    phase = "initialization"
    try:
        phase = "page extraction"
        page_writer = EmbeddingShardWriter(
            root,
            kind="page",
            embed_dim=int(adapter.embed_dim),
            tokens_per_shard=options.tokens_per_shard,
            resume=resume,
        )
        _write_pages(
            pages,
            writer=page_writer,
            adapter=adapter,
            options=options,
            partition_by_source=artifact_type == "training",
        )
        page_writer.close()

        phase = "query extraction"
        query_writer = EmbeddingShardWriter(
            root,
            kind="query",
            embed_dim=int(adapter.embed_dim),
            tokens_per_shard=options.tokens_per_shard,
            resume=resume,
        )
        _write_queries(
            queries,
            writer=query_writer,
            adapter=adapter,
            options=options,
            partition_by_source=artifact_type == "training",
        )
        query_writer.close()

        phase = "relevance validation"
        qrels = _qrels_map(judgments)
        counts = {
            "pages": len(page_writer.entries),
            "queries": len(query_writer.entries),
            "qrels": sum(len(relevant) for relevant in qrels.values()),
            "page_tokens": sum(entry.n_tokens for entry in page_writer.entries),
            "query_tokens": sum(entry.n_tokens for entry in query_writer.entries),
        }
        manifest = EmbeddingManifest.create(
            artifact_type=artifact_type,
            dataset=dataset_identity,
            backbone=backbone,
            selection=selection,
            counts=counts,
        )
        if manifest.semantic_config_hash != provisional.semantic_config_hash:
            raise RuntimeError("artifact identity changed during extraction")

        phase = "artifact commit"
        commit_artifact(
            root,
            manifest=manifest,
            page_index=page_writer.entries,
            query_index=query_writer.entries,
            qrels=qrels,
        )
        return manifest
    except BaseException as error:
        fail_artifact(
            root,
            phase=phase,
            error=error,
            semantic_config_hash=provisional.semantic_config_hash,
        )
        raise


def extract_evaluation_embeddings(
    dataset: RetrievalDataset,
    adapter: FrozenVDRAdapter,
    *,
    output_dir: Path,
    options: ExtractionOptions,
    resume: bool = False,
) -> EmbeddingManifest:
    """Extract one ViDoRe or MIRACL-VISION evaluation artifact."""

    identity = _portable_identity(dataset.identity, context="evaluation dataset")
    return _extract(
        root=Path(output_dir),
        adapter=adapter,
        options=options,
        artifact_type="evaluation",
        dataset_identity=identity,
        selection={"mode": "full"},
        pages=dataset.iter_pages(),
        queries=dataset.iter_queries(),
        judgments=dataset.iter_qrels(),
        resume=resume,
    )


def _training_records(
    sources: Sequence[tuple[LoadedTrainingSource, SamplingPlan]],
) -> tuple[
    Iterator[PageRecord],
    Iterator[QueryRecord],
    Iterator[RelevanceJudgment],
]:
    def pages() -> Iterator[PageRecord]:
        for loaded, plan in sources:
            image_key = loaded.identity.image_column
            for page in plan.pages:
                row = loaded.rows[page.source_row]
                yield PageRecord(page_id=page.page_id, image=row[image_key])

    def queries() -> Iterator[QueryRecord]:
        for _, plan in sources:
            for query in plan.queries:
                yield QueryRecord(query_id=query.query_id, text=query.text)

    def judgments() -> Iterator[RelevanceJudgment]:
        for _, plan in sources:
            for query in plan.queries:
                yield RelevanceJudgment(
                    query_id=query.query_id,
                    page_id=query.page_id,
                    relevance=1,
                )

    return pages(), queries(), judgments()


def extract_training_embeddings(
    sources: Sequence[tuple[LoadedTrainingSource, SamplingPlan]],
    adapter: FrozenVDRAdapter,
    *,
    output_dir: Path,
    options: ExtractionOptions,
    resume: bool = False,
) -> EmbeddingManifest:
    """Extract the unified, namespaced artifact for the paper training mixture."""

    if not sources:
        raise ValueError("at least one training source is required")
    source_identities = [loaded.identity.to_dict() for loaded, _ in sources]
    plan_hashes = [plan.semantic_hash for _, plan in sources]
    for loaded, plan in sources:
        if loaded.identity.source_name != plan.source_name:
            raise ValueError("training source and sampling plan names disagree")
        if loaded.identity.dataset_id != plan.dataset_id:
            raise ValueError("training source and sampling plan datasets disagree")

    mixture_fingerprint = canonical_sha256(
        {
            "sources": source_identities,
            "sampling_plan_hashes": plan_hashes,
        }
    )
    dataset_identity = {
        "kind": "training",
        "id": "reli/paper-training-mixture",
        "split": "train",
        "fingerprint": mixture_fingerprint,
        "sources": source_identities,
    }
    selection = {
        "mode": "deterministic_page_sampling",
        "sampling_plan_hash": canonical_sha256({"plans": plan_hashes}),
        "source_names": [plan.source_name for _, plan in sources],
    }
    pages, queries, judgments = _training_records(sources)
    return _extract(
        root=Path(output_dir),
        adapter=adapter,
        options=options,
        artifact_type="training",
        dataset_identity=dataset_identity,
        selection=selection,
        pages=pages,
        queries=queries,
        judgments=judgments,
        resume=resume,
    )


__all__ = [
    "ExtractionOptions",
    "RetrievalDataset",
    "extract_evaluation_embeddings",
    "extract_training_embeddings",
]
