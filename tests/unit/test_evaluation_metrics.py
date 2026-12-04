from __future__ import annotations

import math
import unittest

from reli.evaluation.metrics import (
    aggregate_latency_repeats,
    equal_weighted_dataset_mean,
    mean_query_ndcg,
    median_over_repeats,
    ndcg_at_k,
)


class EvaluationMetricsTest(unittest.TestCase):
    def test_ndcg_uses_graded_exponential_gain(self) -> None:
        qrels = {"high": 3, "low": 1, "irrelevant": 0}
        self.assertEqual(ndcg_at_k(("high", "low"), qrels), 1.0)
        expected = (
            1.0 + 7.0 / math.log2(3)
        ) / (
            7.0 + 1.0 / math.log2(3)
        )
        self.assertAlmostEqual(
            ndcg_at_k(("low", "high"), qrels),
            expected,
        )

    def test_ndcg_without_positive_judgments_is_zero(self) -> None:
        self.assertEqual(
            ndcg_at_k(("page-a",), {"page-a": 0}),
            0.0,
        )
        self.assertEqual(ndcg_at_k(("unknown",), {}), 0.0)

    def test_query_mean_uses_all_and_only_judged_queries(self) -> None:
        rankings = {
            "q1": ("p1",),
            "q2": ("wrong",),
        }
        qrels = {
            "q1": {"p1": 1},
            "q2": {"p2": 1},
        }
        self.assertEqual(mean_query_ndcg(rankings, qrels), 0.5)
        with self.assertRaisesRegex(ValueError, "same queries"):
            mean_query_ndcg({"q1": ("p1",)}, qrels)

    def test_dataset_and_repeat_aggregation_match_protocol(self) -> None:
        # Dataset A gets one equal vote despite having more queries upstream.
        self.assertEqual(
            equal_weighted_dataset_mean({"a": 10.0, "b": 30.0}),
            20.0,
        )
        repeats, final = aggregate_latency_repeats(
            (
                {"a": 10.0, "b": 30.0},
                {"a": 20.0, "b": 40.0},
                {"a": 30.0, "b": 50.0},
            )
        )
        self.assertEqual(repeats, (20.0, 30.0, 40.0))
        self.assertEqual(final, 30.0)
        self.assertEqual(median_over_repeats((5.0, 1.0, 3.0)), 3.0)

    def test_rejects_invalid_rankings_and_repeat_cohorts(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicates"):
            ndcg_at_k(("p1", "p1"), {"p1": 1})
        with self.assertRaisesRegex(ValueError, "same dataset names"):
            aggregate_latency_repeats(
                ({"a": 1.0}, {"b": 2.0})
            )
        with self.assertRaisesRegex(ValueError, "finite"):
            equal_weighted_dataset_mean({"a": float("nan")})


if __name__ == "__main__":
    unittest.main()
