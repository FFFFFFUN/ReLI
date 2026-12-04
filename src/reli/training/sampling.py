"""Deterministic evidence-aware sampling for SAE training.

The sampler operates on one in-memory embedding shard at a time.  It first
applies a deterministic row permutation, then raises the share of
evidence-bearing tokens to a configured minimum without changing the shard
length.  Embeddings and weights always follow the same sampled indices.

The planning layer freezes shard order, within-shard seeds, and optimizer-batch
fragments without storing local filesystem paths.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F


SAMPLING_SCHEMA = "reli.training.sampling.v1"


def _canonical_sha256(value: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _derived_seed(
    base_seed: int,
    epoch: int,
    shard_index: int,
    role: str,
) -> int:
    payload = (
        f"{SAMPLING_SCHEMA}|{base_seed}|{epoch}|{shard_index}|{role}"
    ).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") & (
        (1 << 63) - 1
    )


def _generator(seed: int) -> torch.Generator:
    return torch.Generator(device="cpu").manual_seed(int(seed))


@dataclass(frozen=True, slots=True)
class EvidenceSamplingConfig:
    """Scientific settings for per-shard evidence-aware sampling."""

    target_fraction: float = 0.1
    positive_threshold: float = 1.0
    seed: int = 42
    normalize_embeddings: bool = True
    unit_loss_weights: bool = False

    def __post_init__(self) -> None:
        if (
            not isinstance(self.target_fraction, (int, float))
            or isinstance(self.target_fraction, bool)
            or not 0.0 <= float(self.target_fraction) <= 1.0
        ):
            raise ValueError("target_fraction must be in [0, 1]")
        if (
            not isinstance(self.positive_threshold, (int, float))
            or isinstance(self.positive_threshold, bool)
            or not math.isfinite(float(self.positive_threshold))
        ):
            raise ValueError("positive_threshold must be finite")
        if not isinstance(self.seed, int) or isinstance(self.seed, bool):
            raise ValueError("seed must be an integer")
        if not isinstance(self.normalize_embeddings, bool):
            raise ValueError("normalize_embeddings must be boolean")
        if not isinstance(self.unit_loss_weights, bool):
            raise ValueError("unit_loss_weights must be boolean")


@dataclass(frozen=True, slots=True)
class SampledShard:
    """A sampled shard and its indices into the original shard."""

    embeddings: torch.Tensor
    loss_weights: torch.Tensor
    source_indices: torch.Tensor

    def __post_init__(self) -> None:
        if self.embeddings.ndim != 2:
            raise ValueError("sampled embeddings must be rank two")
        if self.loss_weights.ndim != 1 or self.source_indices.ndim != 1:
            raise ValueError("sampled weights and indices must be rank one")
        if not (
            self.embeddings.shape[0]
            == self.loss_weights.shape[0]
            == self.source_indices.shape[0]
        ):
            raise ValueError("sampled embeddings, weights, and indices must align")
        if self.source_indices.dtype != torch.int64:
            raise ValueError("source_indices must use torch.int64")


class EvidenceAwareShardSampler:
    """Apply the formal ReLI evidence-aware sampling rule to CPU shards."""

    def __init__(self, config: EvidenceSamplingConfig | None = None) -> None:
        self.config = config or EvidenceSamplingConfig()

    def sample(
        self,
        embeddings: torch.Tensor,
        weights: torch.Tensor,
        *,
        row_permutation_seed: int,
        evidence_resample_seed: int,
    ) -> SampledShard:
        """Normalize, permute, and evidence-balance one shard.

        Positive tokens satisfy ``weight > positive_threshold``.  If a shard
        contains any positives, their target count is

        ``min(n, max(n_positive, round(n * target_fraction)))``.

        Positives are sampled with replacement only when the target exceeds
        the available count.  Negatives fill the remaining positions, and one
        final permutation removes class ordering.  The returned shard always
        has the same number of rows as the input.
        """

        _validate_shard_tensors(embeddings, weights)
        if embeddings.device.type != "cpu" or weights.device.type != "cpu":
            raise ValueError("training shard sampling requires CPU tensors")

        values = embeddings.float()
        if self.config.normalize_embeddings:
            values = F.normalize(values, dim=-1)
        loss_weights = weights.float()
        n_tokens = int(values.shape[0])
        source_indices = torch.arange(n_tokens, dtype=torch.int64)

        if n_tokens > 1:
            permutation = torch.randperm(
                n_tokens,
                generator=_generator(row_permutation_seed),
            )
            values = values[permutation]
            loss_weights = loss_weights[permutation]
            source_indices = source_indices[permutation]

        picked = _evidence_balanced_indices(
            loss_weights,
            target_fraction=float(self.config.target_fraction),
            positive_threshold=float(self.config.positive_threshold),
            generator=_generator(evidence_resample_seed),
        )
        values = values[picked]
        loss_weights = loss_weights[picked]
        source_indices = source_indices[picked]

        if self.config.unit_loss_weights:
            loss_weights = torch.ones_like(loss_weights)

        return SampledShard(
            embeddings=values,
            loss_weights=loss_weights,
            source_indices=source_indices,
        )


def _validate_shard_tensors(
    embeddings: torch.Tensor,
    weights: torch.Tensor,
) -> None:
    if not isinstance(embeddings, torch.Tensor) or embeddings.ndim != 2:
        raise ValueError("embeddings must be a rank-two tensor")
    if not isinstance(weights, torch.Tensor) or weights.ndim != 1:
        raise ValueError("weights must be a rank-one tensor")
    if embeddings.shape[0] != weights.shape[0]:
        raise ValueError("embedding and weight rows must align")
    if embeddings.shape[0] <= 0 or embeddings.shape[1] <= 0:
        raise ValueError("embedding shards must be nonempty")
    if not bool(torch.isfinite(embeddings).all()):
        raise ValueError("embeddings contain NaN or Inf")
    if not bool(torch.isfinite(weights).all()):
        raise ValueError("weights contain NaN or Inf")
    if bool(torch.any(weights < 0)):
        raise ValueError("weights must be nonnegative")


def _evidence_balanced_indices(
    weights: torch.Tensor,
    *,
    target_fraction: float,
    positive_threshold: float,
    generator: torch.Generator,
) -> torch.Tensor:
    """Return row indices implementing the formal minimum-share rule."""

    n_tokens = int(weights.shape[0])
    identity = torch.arange(n_tokens, dtype=torch.int64)
    if target_fraction <= 0.0 or n_tokens == 0:
        return identity

    positive = torch.nonzero(
        weights > positive_threshold,
        as_tuple=False,
    ).flatten()
    if positive.numel() == 0:
        return identity

    n_positive = int(positive.numel())
    target_positive = min(
        n_tokens,
        max(n_positive, int(round(n_tokens * target_fraction))),
    )
    negative = torch.nonzero(
        weights <= positive_threshold,
        as_tuple=False,
    ).flatten()

    if target_positive <= n_positive:
        positive_pick = positive[
            torch.randperm(n_positive, generator=generator)[:target_positive]
        ]
    else:
        positive_pick = positive[
            torch.randint(
                n_positive,
                (target_positive,),
                generator=generator,
            )
        ]

    n_negative = n_tokens - target_positive
    if n_negative <= 0:
        picked = positive_pick
    elif negative.numel() == 0:
        negative_pick = positive[
            torch.randint(
                n_positive,
                (n_negative,),
                generator=generator,
            )
        ]
        picked = torch.cat([positive_pick, negative_pick])
    elif n_negative <= int(negative.numel()):
        negative_pick = negative[
            torch.randperm(int(negative.numel()), generator=generator)[
                :n_negative
            ]
        ]
        picked = torch.cat([positive_pick, negative_pick])
    else:
        negative_pick = negative[
            torch.randint(
                int(negative.numel()),
                (n_negative,),
                generator=generator,
            )
        ]
        picked = torch.cat([positive_pick, negative_pick])

    return picked[
        torch.randperm(int(picked.numel()), generator=generator)
    ].long()


@dataclass(frozen=True, slots=True)
class TrainingShard:
    """Portable identity and token count of one training shard."""

    shard_id: str
    n_tokens: int

    def __post_init__(self) -> None:
        if not isinstance(self.shard_id, str) or not self.shard_id:
            raise ValueError("shard_id must be a nonempty string")
        if not isinstance(self.n_tokens, int) or isinstance(self.n_tokens, bool):
            raise ValueError("n_tokens must be an integer")
        if self.n_tokens <= 0:
            raise ValueError("n_tokens must be positive")


@dataclass(frozen=True, slots=True)
class ShardSamplingPlan:
    """Seeds assigned to one shard in one epoch."""

    shard_index: int
    shard_id: str
    row_permutation_seed: int
    evidence_resample_seed: int


@dataclass(frozen=True, slots=True)
class BatchFragment:
    """A half-open row range from one post-sampling shard."""

    shard_index: int
    row_start: int
    row_end: int

    def __post_init__(self) -> None:
        if min(self.shard_index, self.row_start) < 0:
            raise ValueError("batch fragment indexes must be nonnegative")
        if self.row_end <= self.row_start:
            raise ValueError("batch fragment must contain at least one row")

    @property
    def size(self) -> int:
        return self.row_end - self.row_start


@dataclass(frozen=True, slots=True)
class OptimizerBatchPlan:
    """One optimizer batch assembled from consecutive shard fragments."""

    epoch_step: int
    global_step: int
    batch_size: int
    fragments: tuple[BatchFragment, ...]
    recipe_sha256: str

    def __post_init__(self) -> None:
        if min(self.epoch_step, self.global_step, self.batch_size) <= 0:
            raise ValueError("optimizer batch counters must be positive")
        if not self.fragments:
            raise ValueError("optimizer batch must contain fragments")
        if sum(fragment.size for fragment in self.fragments) != self.batch_size:
            raise ValueError("optimizer batch fragments do not match batch_size")
        expected = _canonical_sha256(
            {
                "batch_size": self.batch_size,
                "fragments": [asdict(fragment) for fragment in self.fragments],
            }
        )
        if self.recipe_sha256 != expected:
            raise ValueError("optimizer batch recipe hash mismatch")


@dataclass(frozen=True, slots=True)
class EpochSamplingPlan:
    """Shard order, seeds, and batches for one epoch."""

    epoch: int
    shard_order: tuple[int, ...]
    shards: tuple[ShardSamplingPlan, ...]
    batches: tuple[OptimizerBatchPlan, ...]


@dataclass(frozen=True, slots=True)
class DeterministicSamplingPlan:
    """Portable content-addressed training-order plan."""

    shards: tuple[TrainingShard, ...]
    epochs: int
    batch_size: int
    seed: int
    epoch_plans: tuple[EpochSamplingPlan, ...]
    total_steps: int
    identity: str
    schema: str = SAMPLING_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != SAMPLING_SCHEMA:
            raise ValueError("unsupported training sampling schema")
        if not self.shards or len({shard.shard_id for shard in self.shards}) != len(
            self.shards
        ):
            raise ValueError("training shards must be nonempty and unique")
        if min(self.epochs, self.batch_size, self.total_steps) <= 0:
            raise ValueError("epochs, batch_size, and total_steps must be positive")
        if len(self.epoch_plans) != self.epochs:
            raise ValueError("epoch plan count does not match epochs")
        expected_steps = sum(len(epoch.batches) for epoch in self.epoch_plans)
        if expected_steps != self.total_steps:
            raise ValueError("total_steps does not match epoch plans")
        if self.identity != _canonical_sha256(self.identity_payload()):
            raise ValueError("training sampling plan identity mismatch")

    def identity_payload(self) -> dict[str, Any]:
        """Return the portable payload covered by ``identity``."""

        return {
            "schema": self.schema,
            "shards": [asdict(shard) for shard in self.shards],
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "seed": self.seed,
            "epoch_plans": [
                {
                    "epoch": epoch.epoch,
                    "shard_order": list(epoch.shard_order),
                    "shards": [asdict(shard) for shard in epoch.shards],
                    "batches": [
                        {
                            "epoch_step": batch.epoch_step,
                            "global_step": batch.global_step,
                            "batch_size": batch.batch_size,
                            "fragments": [
                                asdict(fragment)
                                for fragment in batch.fragments
                            ],
                            "recipe_sha256": batch.recipe_sha256,
                        }
                        for batch in epoch.batches
                    ],
                }
                for epoch in self.epoch_plans
            ],
            "total_steps": self.total_steps,
        }

    def to_dict(self) -> dict[str, Any]:
        return {**self.identity_payload(), "identity": self.identity}


def _batch_fragments(
    order: Sequence[int],
    shards: Sequence[TrainingShard],
    batch_size: int,
) -> list[tuple[int, tuple[BatchFragment, ...]]]:
    batches: list[tuple[int, tuple[BatchFragment, ...]]] = []
    current: list[BatchFragment] = []
    current_size = 0
    for shard_index in order:
        position = 0
        total = shards[shard_index].n_tokens
        while position < total:
            take = min(batch_size - current_size, total - position)
            current.append(
                BatchFragment(
                    shard_index=shard_index,
                    row_start=position,
                    row_end=position + take,
                )
            )
            position += take
            current_size += take
            if current_size == batch_size:
                batches.append((current_size, tuple(current)))
                current = []
                current_size = 0
    if current:
        batches.append((current_size, tuple(current)))
    return batches


def build_deterministic_sampling_plan(
    shards: Sequence[TrainingShard],
    *,
    epochs: int,
    batch_size: int,
    seed: int = 42,
) -> DeterministicSamplingPlan:
    """Freeze shard order, row seeds, and batch fragments for training."""

    shard_tuple = tuple(shards)
    if not shard_tuple:
        raise ValueError("at least one training shard is required")
    if len({shard.shard_id for shard in shard_tuple}) != len(shard_tuple):
        raise ValueError("training shard IDs must be unique")
    if (
        not isinstance(epochs, int)
        or isinstance(epochs, bool)
        or epochs <= 0
    ):
        raise ValueError("epochs must be a positive integer")
    if (
        not isinstance(batch_size, int)
        or isinstance(batch_size, bool)
        or batch_size <= 0
    ):
        raise ValueError("batch_size must be a positive integer")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an integer")

    rng = random.Random(seed)
    epoch_plans: list[EpochSamplingPlan] = []
    global_step = 0
    for epoch in range(1, epochs + 1):
        order = list(range(len(shard_tuple)))
        rng.shuffle(order)
        shard_plans = tuple(
            ShardSamplingPlan(
                shard_index=shard_index,
                shard_id=shard_tuple[shard_index].shard_id,
                row_permutation_seed=_derived_seed(
                    seed,
                    epoch,
                    shard_index,
                    "row_permutation",
                ),
                evidence_resample_seed=_derived_seed(
                    seed,
                    epoch,
                    shard_index,
                    "evidence_resample",
                ),
            )
            for shard_index in order
        )
        batches: list[OptimizerBatchPlan] = []
        for epoch_step, (actual_size, fragments) in enumerate(
            _batch_fragments(order, shard_tuple, batch_size),
            start=1,
        ):
            global_step += 1
            recipe = {
                "batch_size": actual_size,
                "fragments": [asdict(fragment) for fragment in fragments],
            }
            batches.append(
                OptimizerBatchPlan(
                    epoch_step=epoch_step,
                    global_step=global_step,
                    batch_size=actual_size,
                    fragments=fragments,
                    recipe_sha256=_canonical_sha256(recipe),
                )
            )
        epoch_plans.append(
            EpochSamplingPlan(
                epoch=epoch,
                shard_order=tuple(order),
                shards=shard_plans,
                batches=tuple(batches),
            )
        )

    payload = {
        "schema": SAMPLING_SCHEMA,
        "shards": [asdict(shard) for shard in shard_tuple],
        "epochs": epochs,
        "batch_size": batch_size,
        "seed": seed,
        "epoch_plans": [
            {
                "epoch": epoch.epoch,
                "shard_order": list(epoch.shard_order),
                "shards": [asdict(shard) for shard in epoch.shards],
                "batches": [
                    {
                        "epoch_step": batch.epoch_step,
                        "global_step": batch.global_step,
                        "batch_size": batch.batch_size,
                        "fragments": [
                            asdict(fragment)
                            for fragment in batch.fragments
                        ],
                        "recipe_sha256": batch.recipe_sha256,
                    }
                    for batch in epoch.batches
                ],
            }
            for epoch in epoch_plans
        ],
        "total_steps": global_step,
    }
    return DeterministicSamplingPlan(
        shards=shard_tuple,
        epochs=epochs,
        batch_size=batch_size,
        seed=seed,
        epoch_plans=tuple(epoch_plans),
        total_steps=global_step,
        identity=_canonical_sha256(payload),
    )


__all__ = [
    "SAMPLING_SCHEMA",
    "BatchFragment",
    "DeterministicSamplingPlan",
    "EpochSamplingPlan",
    "EvidenceAwareShardSampler",
    "EvidenceSamplingConfig",
    "OptimizerBatchPlan",
    "SampledShard",
    "ShardSamplingPlan",
    "TrainingShard",
    "build_deterministic_sampling_plan",
]
