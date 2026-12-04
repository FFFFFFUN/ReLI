"""Streaming token batches from portable ReLI embedding artifacts."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Iterator

import torch
import torch.nn.functional as F

from reli.data.artifacts import ShardIndexEntry
from reli.data.readers import ShardedEmbeddingReader

from .evidence import EvidenceReader
from .sampling import (
    DeterministicSamplingPlan,
    EvidenceAwareShardSampler,
    EvidenceSamplingConfig,
    TrainingShard,
    build_deterministic_sampling_plan,
)


def _source_name(page_id: str) -> str:
    marker = ":page:"
    if marker not in page_id:
        return "__all__"
    return page_id.rsplit(marker, 1)[0]


@dataclass(frozen=True, slots=True)
class _LogicalShard:
    shard_id: str
    source: str
    entries: tuple[ShardIndexEntry, ...]

    @property
    def n_tokens(self) -> int:
        return sum(entry.n_tokens for entry in self.entries)


@dataclass(frozen=True, slots=True)
class TrainingBatch:
    """One optimizer batch and its portable sampling identity."""

    embeddings: torch.Tensor
    evidence_weights: torch.Tensor | None
    epoch: int
    epoch_step: int
    global_step: int
    recipe_sha256: str


def _logical_shards(
    reader: ShardedEmbeddingReader,
) -> tuple[_LogicalShard, ...]:
    grouped: OrderedDict[
        tuple[str, str],
        list[ShardIndexEntry],
    ] = OrderedDict()
    for entry in reader.page_index:
        source = _source_name(entry.item_id)
        grouped.setdefault((source, entry.shard), []).append(entry)
    shards = tuple(
        _LogicalShard(
            shard_id=f"{source}/{shard}",
            source=source,
            entries=tuple(entries),
        )
        for (source, shard), entries in grouped.items()
    )
    if not shards:
        raise ValueError("training embedding artifact contains no page shards")
    if len({shard.shard_id for shard in shards}) != len(shards):
        raise ValueError("logical training shard identities are not unique")
    return shards


def _load_logical_shard(
    reader: ShardedEmbeddingReader,
    shard: _LogicalShard,
    *,
    evidence: EvidenceReader | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    embedding_parts: list[torch.Tensor] = []
    weight_parts: list[torch.Tensor] = []
    for entry in shard.entries:
        embeddings, _ = reader.load_page(entry.item_id)
        embedding_parts.append(embeddings)
        if evidence is not None:
            weight_parts.append(evidence.load_page(entry.item_id))
    embeddings = torch.cat(embedding_parts, dim=0)
    if embeddings.shape[0] != shard.n_tokens:
        raise RuntimeError("logical training shard token count changed")
    weights = (
        torch.cat(weight_parts, dim=0)
        if evidence is not None
        else torch.ones(shard.n_tokens, dtype=torch.float32)
    )
    return embeddings, weights


class TrainingTokenStream:
    """Deterministic, evidence-aware batches over page-token embeddings."""

    def __init__(
        self,
        embedding_dir,
        *,
        evidence_dir=None,
        epochs: int,
        batch_size: int,
        sampling: EvidenceSamplingConfig | None = None,
    ) -> None:
        self.reader = ShardedEmbeddingReader(embedding_dir)
        if self.reader.manifest.artifact_type != "training":
            self.reader.close()
            raise ValueError("SAE training requires a training embedding artifact")
        try:
            self.evidence = (
                EvidenceReader(evidence_dir, source=self.reader)
                if evidence_dir is not None
                else None
            )
            self.shards = _logical_shards(self.reader)
            sampling_config = sampling or EvidenceSamplingConfig()
            if self.evidence is None and sampling_config.target_fraction > 0:
                raise ValueError(
                    "evidence-aware sampling requires an evidence artifact"
                )
            self.sampler = EvidenceAwareShardSampler(sampling_config)
            self.plan = build_deterministic_sampling_plan(
                tuple(
                    TrainingShard(shard.shard_id, shard.n_tokens)
                    for shard in self.shards
                ),
                epochs=int(epochs),
                batch_size=int(batch_size),
                seed=sampling_config.seed,
            )
        except BaseException:
            self.reader.close()
            raise

    @property
    def embed_dim(self) -> int:
        return int(self.reader.manifest.backbone["embed_dim"])

    @property
    def total_steps(self) -> int:
        return self.plan.total_steps

    def iter_epoch(self, epoch: int) -> Iterator[TrainingBatch]:
        """Yield the selected one-based epoch from the frozen sampling plan."""

        if epoch <= 0 or epoch > self.plan.epochs:
            raise ValueError(f"epoch must be in [1, {self.plan.epochs}]")
        epoch_plan = self.plan.epoch_plans[epoch - 1]
        pending_embeddings: torch.Tensor | None = None
        pending_weights: torch.Tensor | None = None
        emitted = 0

        for shard_plan in epoch_plan.shards:
            logical = self.shards[shard_plan.shard_index]
            if logical.shard_id != shard_plan.shard_id:
                raise RuntimeError("training sampling plan no longer matches shards")
            embeddings, weights = _load_logical_shard(
                self.reader,
                logical,
                evidence=self.evidence,
            )
            sampled = self.sampler.sample(
                embeddings,
                weights,
                row_permutation_seed=shard_plan.row_permutation_seed,
                evidence_resample_seed=shard_plan.evidence_resample_seed,
            )
            values = sampled.embeddings
            loss_weights = sampled.loss_weights
            position = 0

            if pending_embeddings is not None:
                needed = self.plan.batch_size - pending_embeddings.shape[0]
                take = min(needed, values.shape[0])
                pending_embeddings = torch.cat(
                    [pending_embeddings, values[:take]],
                    dim=0,
                )
                assert pending_weights is not None
                pending_weights = torch.cat(
                    [pending_weights, loss_weights[:take]],
                    dim=0,
                )
                position += take
                if pending_embeddings.shape[0] == self.plan.batch_size:
                    emitted += 1
                    batch_plan = epoch_plan.batches[emitted - 1]
                    yield self._batch(
                        pending_embeddings,
                        pending_weights,
                        epoch_plan.epoch,
                        batch_plan,
                    )
                    pending_embeddings = None
                    pending_weights = None

            while position + self.plan.batch_size <= values.shape[0]:
                stop = position + self.plan.batch_size
                emitted += 1
                batch_plan = epoch_plan.batches[emitted - 1]
                yield self._batch(
                    values[position:stop],
                    loss_weights[position:stop],
                    epoch_plan.epoch,
                    batch_plan,
                )
                position = stop

            if position < values.shape[0]:
                pending_embeddings = values[position:]
                pending_weights = loss_weights[position:]

        if pending_embeddings is not None:
            assert pending_weights is not None
            emitted += 1
            batch_plan = epoch_plan.batches[emitted - 1]
            yield self._batch(
                pending_embeddings,
                pending_weights,
                epoch_plan.epoch,
                batch_plan,
            )
        if emitted != len(epoch_plan.batches):
            raise RuntimeError(
                "training batches disagree with the deterministic sampling plan"
            )

    def _batch(
        self,
        embeddings: torch.Tensor,
        weights: torch.Tensor,
        epoch: int,
        plan,
    ) -> TrainingBatch:
        if embeddings.shape[0] != plan.batch_size:
            raise RuntimeError("optimizer batch size differs from its plan")
        return TrainingBatch(
            embeddings=embeddings,
            evidence_weights=weights if self.evidence is not None else None,
            epoch=epoch,
            epoch_step=plan.epoch_step,
            global_step=plan.global_step,
            recipe_sha256=plan.recipe_sha256,
        )

    def close(self) -> None:
        if self.evidence is not None:
            self.evidence.close()
        self.reader.close()

    def __enter__(self) -> "TrainingTokenStream":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()


@torch.no_grad()
def estimate_pre_bias(
    reader: ShardedEmbeddingReader,
    *,
    max_shards_per_source: int = 2,
    normalize_embeddings: bool = True,
) -> torch.Tensor:
    """Estimate the input mean from evenly spaced shards of each source."""

    if max_shards_per_source <= 0:
        raise ValueError("max_shards_per_source must be positive")
    by_source: OrderedDict[str, list[_LogicalShard]] = OrderedDict()
    for shard in _logical_shards(reader):
        by_source.setdefault(shard.source, []).append(shard)

    total: torch.Tensor | None = None
    count = 0
    for source in sorted(by_source):
        shards = by_source[source]
        step = max(1, len(shards) // max_shards_per_source)
        for shard in shards[::step][:max_shards_per_source]:
            embeddings, _ = _load_logical_shard(
                reader,
                shard,
                evidence=None,
            )
            values = embeddings.float()
            if normalize_embeddings:
                values = F.normalize(values, dim=-1)
            shard_sum = values.sum(dim=0)
            total = shard_sum if total is None else total + shard_sum
            count += values.shape[0]
    if total is None or count == 0:
        raise RuntimeError("could not estimate pre_bias from empty artifacts")
    return total / count


__all__ = [
    "TrainingBatch",
    "TrainingTokenStream",
    "estimate_pre_bias",
]
