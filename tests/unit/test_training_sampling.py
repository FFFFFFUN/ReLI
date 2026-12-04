from __future__ import annotations

import dataclasses
import unittest

import torch

from reli.training.sampling import (
    EvidenceAwareShardSampler,
    EvidenceSamplingConfig,
    TrainingShard,
    build_deterministic_sampling_plan,
)


class EvidenceAwareShardSamplerTest(unittest.TestCase):
    @staticmethod
    def _embeddings(count: int) -> torch.Tensor:
        rows = torch.arange(1, count + 1, dtype=torch.float32)
        return torch.stack([rows, rows + 1, rows + 2], dim=1)

    def test_minimum_ten_percent_oversamples_positive_with_replacement(self) -> None:
        embeddings = self._embeddings(20)
        weights = torch.ones(20)
        weights[7] = 4.0
        sampler = EvidenceAwareShardSampler()

        sampled = sampler.sample(
            embeddings,
            weights,
            row_permutation_seed=101,
            evidence_resample_seed=202,
        )

        self.assertEqual(sampled.embeddings.shape, (20, 3))
        self.assertEqual(sampled.loss_weights.shape, (20,))
        self.assertEqual(sampled.source_indices.shape, (20,))
        self.assertEqual(int((sampled.loss_weights > 1).sum()), 2)
        self.assertEqual(
            sampled.source_indices[sampled.loss_weights > 1].tolist(),
            [7, 7],
        )
        self.assertTrue(
            torch.allclose(
                sampled.embeddings.norm(dim=-1),
                torch.ones(20),
                atol=1e-6,
            )
        )
        self.assertTrue(
            torch.equal(
                sampled.loss_weights,
                weights[sampled.source_indices].float(),
            )
        )

    def test_existing_positive_share_is_never_reduced(self) -> None:
        embeddings = self._embeddings(10)
        weights = torch.tensor(
            [2.0, 2.5, 3.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
        )
        sampled = EvidenceAwareShardSampler().sample(
            embeddings,
            weights,
            row_permutation_seed=11,
            evidence_resample_seed=12,
        )

        self.assertEqual(int((sampled.loss_weights > 1).sum()), 3)
        self.assertEqual(len(set(sampled.source_indices.tolist())), 10)

    def test_weight_equal_to_one_is_not_positive_and_rounding_is_preserved(self) -> None:
        embeddings = self._embeddings(15)
        weights = torch.ones(15)
        weights[0] = 1.0001
        sampled = EvidenceAwareShardSampler().sample(
            embeddings,
            weights,
            row_permutation_seed=1,
            evidence_resample_seed=2,
        )

        # round(15 * .1) is 2; exactly-one weights remain negative.
        self.assertEqual(int((sampled.loss_weights > 1).sum()), 2)
        self.assertTrue(torch.all(sampled.loss_weights >= 1))

    def test_no_positive_tokens_keeps_a_permutation_without_resampling(self) -> None:
        embeddings = self._embeddings(8)
        weights = torch.ones(8)
        sampler = EvidenceAwareShardSampler()
        first = sampler.sample(
            embeddings,
            weights,
            row_permutation_seed=7,
            evidence_resample_seed=8,
        )
        second = sampler.sample(
            embeddings,
            weights,
            row_permutation_seed=7,
            evidence_resample_seed=999,
        )

        self.assertTrue(torch.equal(first.source_indices, second.source_indices))
        self.assertEqual(sorted(first.source_indices.tolist()), list(range(8)))

    def test_sampling_is_deterministic_and_embeddings_weights_stay_aligned(self) -> None:
        embeddings = self._embeddings(50)
        weights = torch.ones(50)
        weights[[3, 17]] = torch.tensor([2.0, 5.0])
        sampler = EvidenceAwareShardSampler()
        first = sampler.sample(
            embeddings,
            weights,
            row_permutation_seed=123,
            evidence_resample_seed=456,
        )
        second = sampler.sample(
            embeddings,
            weights,
            row_permutation_seed=123,
            evidence_resample_seed=456,
        )
        changed = sampler.sample(
            embeddings,
            weights,
            row_permutation_seed=123,
            evidence_resample_seed=457,
        )

        self.assertTrue(torch.equal(first.source_indices, second.source_indices))
        self.assertTrue(torch.equal(first.loss_weights, second.loss_weights))
        self.assertTrue(torch.equal(first.embeddings, second.embeddings))
        self.assertFalse(torch.equal(first.source_indices, changed.source_indices))
        self.assertTrue(
            torch.equal(
                first.loss_weights,
                weights[first.source_indices].float(),
            )
        )

    def test_unit_weights_are_applied_after_identical_resampling(self) -> None:
        embeddings = self._embeddings(30)
        weights = torch.ones(30)
        weights[5] = 7.0
        common = dict(
            target_fraction=0.1,
            positive_threshold=1.0,
            seed=42,
        )
        weighted = EvidenceAwareShardSampler(
            EvidenceSamplingConfig(**common)
        ).sample(
            embeddings,
            weights,
            row_permutation_seed=12,
            evidence_resample_seed=34,
        )
        unit = EvidenceAwareShardSampler(
            EvidenceSamplingConfig(**common, unit_loss_weights=True)
        ).sample(
            embeddings,
            weights,
            row_permutation_seed=12,
            evidence_resample_seed=34,
        )

        self.assertTrue(
            torch.equal(weighted.source_indices, unit.source_indices)
        )
        self.assertTrue(torch.equal(weighted.embeddings, unit.embeddings))
        self.assertTrue(torch.equal(unit.loss_weights, torch.ones(30)))
        self.assertFalse(
            torch.equal(weighted.loss_weights, unit.loss_weights)
        )

    def test_all_positive_and_disabled_balance_preserve_length(self) -> None:
        embeddings = self._embeddings(6)
        all_positive = torch.full((6,), 2.0)
        sampled = EvidenceAwareShardSampler().sample(
            embeddings,
            all_positive,
            row_permutation_seed=1,
            evidence_resample_seed=2,
        )
        self.assertEqual(sampled.source_indices.numel(), 6)
        self.assertEqual(sorted(sampled.source_indices.tolist()), list(range(6)))

        disabled = EvidenceAwareShardSampler(
            EvidenceSamplingConfig(target_fraction=0.0)
        ).sample(
            embeddings,
            all_positive,
            row_permutation_seed=1,
            evidence_resample_seed=2,
        )
        self.assertEqual(len(set(disabled.source_indices.tolist())), 6)

    def test_invalid_inputs_fail_closed(self) -> None:
        with self.assertRaisesRegex(ValueError, "target_fraction"):
            EvidenceSamplingConfig(target_fraction=1.1)
        with self.assertRaisesRegex(ValueError, "positive_threshold"):
            EvidenceSamplingConfig(positive_threshold=float("nan"))
        with self.assertRaisesRegex(ValueError, "seed"):
            EvidenceSamplingConfig(seed=True)

        sampler = EvidenceAwareShardSampler()
        with self.assertRaisesRegex(ValueError, "align"):
            sampler.sample(
                torch.ones(3, 2),
                torch.ones(2),
                row_permutation_seed=1,
                evidence_resample_seed=2,
            )
        with self.assertRaisesRegex(ValueError, "NaN"):
            sampler.sample(
                torch.tensor([[float("nan"), 1.0]]),
                torch.ones(1),
                row_permutation_seed=1,
                evidence_resample_seed=2,
            )
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            sampler.sample(
                torch.ones(1, 2),
                torch.tensor([-1.0]),
                row_permutation_seed=1,
                evidence_resample_seed=2,
            )


class DeterministicSamplingPlanTest(unittest.TestCase):
    def setUp(self) -> None:
        self.shards = (
            TrainingShard("page/shard-00000", 5),
            TrainingShard("page/shard-00001", 4),
            TrainingShard("page/shard-00002", 3),
            TrainingShard("page/shard-00003", 2),
        )

    def test_plan_is_deterministic_portable_and_content_addressed(self) -> None:
        first = build_deterministic_sampling_plan(
            self.shards,
            epochs=3,
            batch_size=4,
            seed=42,
        )
        second = build_deterministic_sampling_plan(
            self.shards,
            epochs=3,
            batch_size=4,
            seed=42,
        )
        changed = build_deterministic_sampling_plan(
            self.shards,
            epochs=3,
            batch_size=4,
            seed=43,
        )

        self.assertEqual(first, second)
        self.assertEqual(first.to_dict(), second.to_dict())
        self.assertNotEqual(first.identity, changed.identity)
        self.assertEqual(len(first.identity), 64)
        self.assertEqual(
            {shard.shard_id for shard in first.shards},
            {shard.shard_id for shard in self.shards},
        )

    def test_batch_fragments_cover_every_shard_once_per_epoch(self) -> None:
        plan = build_deterministic_sampling_plan(
            self.shards,
            epochs=2,
            batch_size=4,
            seed=42,
        )
        expected_steps_per_epoch = 4  # ceil(14 / 4)
        self.assertEqual(plan.total_steps, 8)

        observed_global_steps: list[int] = []
        for epoch in plan.epoch_plans:
            self.assertEqual(len(epoch.batches), expected_steps_per_epoch)
            self.assertEqual(
                [batch.batch_size for batch in epoch.batches],
                [4, 4, 4, 2],
            )
            coverage = {index: [] for index in range(len(self.shards))}
            for batch in epoch.batches:
                observed_global_steps.append(batch.global_step)
                self.assertEqual(
                    sum(fragment.size for fragment in batch.fragments),
                    batch.batch_size,
                )
                for fragment in batch.fragments:
                    coverage[fragment.shard_index].extend(
                        range(fragment.row_start, fragment.row_end)
                    )
            for index, shard in enumerate(self.shards):
                self.assertEqual(
                    coverage[index],
                    list(range(shard.n_tokens)),
                )
        self.assertEqual(observed_global_steps, list(range(1, 9)))

    def test_row_and_evidence_seeds_are_distinct_and_epoch_specific(self) -> None:
        plan = build_deterministic_sampling_plan(
            self.shards,
            epochs=2,
            batch_size=8,
            seed=42,
        )
        first_by_index = {
            shard.shard_index: shard
            for shard in plan.epoch_plans[0].shards
        }
        second_by_index = {
            shard.shard_index: shard
            for shard in plan.epoch_plans[1].shards
        }
        for index in range(len(self.shards)):
            first = first_by_index[index]
            second = second_by_index[index]
            self.assertNotEqual(
                first.row_permutation_seed,
                first.evidence_resample_seed,
            )
            self.assertNotEqual(
                first.row_permutation_seed,
                second.row_permutation_seed,
            )
            self.assertEqual(first.shard_id, self.shards[index].shard_id)

    def test_plan_and_shard_validation(self) -> None:
        with self.assertRaisesRegex(ValueError, "nonempty"):
            TrainingShard("", 1)
        with self.assertRaisesRegex(ValueError, "positive"):
            TrainingShard("shard", 0)
        with self.assertRaisesRegex(ValueError, "at least one"):
            build_deterministic_sampling_plan(
                (),
                epochs=1,
                batch_size=1,
            )
        with self.assertRaisesRegex(ValueError, "unique"):
            build_deterministic_sampling_plan(
                (
                    TrainingShard("same", 1),
                    TrainingShard("same", 2),
                ),
                epochs=1,
                batch_size=1,
            )
        for kwargs, message in (
            ({"epochs": 0, "batch_size": 1}, "epochs"),
            ({"epochs": 1, "batch_size": 0}, "batch_size"),
            ({"epochs": 1, "batch_size": 1, "seed": True}, "seed"),
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaisesRegex(ValueError, message):
                    build_deterministic_sampling_plan(
                        self.shards,
                        **kwargs,
                    )

    def test_frozen_plan_cannot_be_mutated_without_identity_failure(self) -> None:
        plan = build_deterministic_sampling_plan(
            self.shards,
            epochs=1,
            batch_size=4,
            seed=42,
        )
        with self.assertRaises(dataclasses.FrozenInstanceError):
            plan.seed = 99  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
