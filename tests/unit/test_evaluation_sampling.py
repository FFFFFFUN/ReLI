from __future__ import annotations

import hashlib
import random
import unittest

import numpy as np

from reli.evaluation.sampling import (
    LatencySampleManifest,
    build_latency_sample_manifest,
)


class EvaluationSamplingTest(unittest.TestCase):
    def test_selection_is_order_independent_and_repeat_orders_are_frozen(
        self,
    ) -> None:
        query_ids = tuple(f"q-{index:03d}" for index in range(180))
        first = build_latency_sample_manifest(
            query_ids,
            suite="vidore_v1",
            dataset="docvqa",
            query_limit=100,
            warmup_limit=50,
            selection_seed=42,
            repeat_seeds=(11, 12, 13),
        )
        second = build_latency_sample_manifest(
            tuple(reversed(query_ids)),
            suite="vidore_v1",
            dataset="docvqa",
            query_limit=100,
            warmup_limit=50,
            selection_seed=42,
            repeat_seeds=(11, 12, 13),
        )
        self.assertEqual(
            first.measured_query_ids,
            second.measured_query_ids,
        )
        self.assertNotEqual(
            first.source_query_ids_sha256,
            second.source_query_ids_sha256,
        )
        self.assertEqual(len(first.measured_query_ids), 100)
        self.assertEqual(len(first.warmup_query_ids), 50)
        self.assertFalse(
            set(first.measured_query_ids) & set(first.warmup_query_ids)
        )
        for order in first.repeat_query_ids:
            self.assertEqual(set(order), set(first.measured_query_ids))
        self.assertNotEqual(
            first.repeat_query_ids[0],
            first.repeat_query_ids[1],
        )
        expected_measured = tuple(
            sorted(
                query_ids,
                key=lambda query_id: hashlib.sha256(
                    f"42|V1|docvqa|{query_id}".encode("utf-8")
                ).digest(),
            )[:100]
        )
        self.assertEqual(first.measured_query_ids, expected_measured)
        expected_warmup = tuple(
            sorted(
                set(query_ids) - set(expected_measured),
                key=lambda query_id: hashlib.sha256(
                    f"42-warmup|V1|docvqa|{query_id}".encode("utf-8")
                ).digest(),
            )[:50]
        )
        self.assertEqual(first.warmup_query_ids, expected_warmup)
        self.assertEqual(
            first.repeat_query_ids[0],
            tuple(
                str(query_id)
                for query_id in np.random.default_rng(11).permutation(
                    expected_measured
                )
            ),
        )

    def test_round_trip_rejects_unknown_or_tampered_fields(self) -> None:
        manifest = build_latency_sample_manifest(
            ("q1", "q2", "q3", "q4"),
            suite="vidore_v1",
            dataset="small",
            query_limit=2,
            warmup_limit=1,
            repeat_seeds=(1, 2, 3),
        )
        self.assertEqual(
            LatencySampleManifest.from_dict(manifest.to_dict()),
            manifest,
        )
        payload = manifest.to_dict()
        payload["qrels"] = {"q1": {"p1": 1}}
        with self.assertRaisesRegex(ValueError, "unexpected fields"):
            LatencySampleManifest.from_dict(payload)

        payload = manifest.to_dict()
        payload["measured_query_ids"][0] = "changed"
        with self.assertRaisesRegex(
            ValueError,
            "permutation|identity mismatch",
        ):
            LatencySampleManifest.from_dict(payload)

    def test_selection_never_requires_relevance_labels(self) -> None:
        # The public API receives only query identifiers. A changed seed changes
        # the sample without any qrel-dependent branch.
        first = build_latency_sample_manifest(
            tuple(f"q{index}" for index in range(20)),
            suite="vidore_v1",
            dataset="dataset",
            query_limit=5,
            warmup_limit=3,
            selection_seed=1,
        )
        second = build_latency_sample_manifest(
            tuple(f"q{index}" for index in range(20)),
            suite="vidore_v1",
            dataset="dataset",
            query_limit=5,
            warmup_limit=3,
            selection_seed=2,
        )
        self.assertNotEqual(
            first.measured_query_ids,
            second.measured_query_ids,
        )

    def test_small_dataset_uses_every_query_without_overlap(self) -> None:
        manifest = build_latency_sample_manifest(
            ("q1", "q2"),
            suite="vidore_v1",
            dataset="small",
            query_limit=100,
            warmup_limit=50,
        )
        self.assertEqual(set(manifest.measured_query_ids), {"q1", "q2"})
        self.assertTrue(manifest.warmup_reuses_measured)
        self.assertEqual(
            manifest.warmup_query_ids,
            manifest.measured_query_ids,
        )

    def test_miracl_protocol_matches_formal_hash_and_shuffle(self) -> None:
        query_ids = tuple(f"query-{index:03d}" for index in range(120))
        manifest = build_latency_sample_manifest(
            query_ids,
            suite="miracl_vision_en",
            dataset="english",
            query_limit=100,
            warmup_limit=50,
            selection_seed=20260722,
            repeat_seeds=(20260722, 20260723, 20260724),
        )
        expected = tuple(
            sorted(
                query_ids,
                key=lambda query_id: (
                    hashlib.sha256(
                        (
                            "20260722|miracl-vision-en|query|"
                            f"{query_id}"
                        ).encode("utf-8")
                    ).digest(),
                    query_id,
                ),
            )[:100]
        )
        self.assertEqual(manifest.measured_query_ids, expected)
        self.assertEqual(
            manifest.warmup_query_ids,
            tuple(sorted(set(query_ids) - set(expected))),
        )
        shuffled = list(expected)
        random.Random(20260722).shuffle(shuffled)
        self.assertEqual(manifest.repeat_query_ids[0], tuple(shuffled))

    def test_rejects_duplicate_queries_and_invalid_repeat_seeds(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicates"):
            build_latency_sample_manifest(
                ("q1", "q1"),
                suite="vidore_v1",
                dataset="dataset",
            )
        with self.assertRaisesRegex(ValueError, "three unique"):
            build_latency_sample_manifest(
                ("q1",),
                suite="vidore_v1",
                dataset="dataset",
                repeat_seeds=(1, 1, 2),
            )


if __name__ == "__main__":
    unittest.main()
