from __future__ import annotations

import unittest

import numpy as np

from reli.representation.aggregation import SparseAccessVector
from reli.representation.pruning import (
    DEFAULT_PAGE_FEATURE_BUDGET,
    DEFAULT_QUERY_FEATURE_BUDGET,
    prune_page_features,
    prune_query_features,
)


def _vector(feature_ids, weights) -> SparseAccessVector:
    return SparseAccessVector(
        feature_ids=np.asarray(feature_ids, dtype=np.int32),
        weights=np.asarray(weights, dtype=np.float32),
    )


class FeaturePruningTest(unittest.TestCase):
    def test_page_pruning_uses_weight_and_breaks_ties_by_feature_id(self):
        vector = _vector([1, 2, 3, 4], [5.0, 4.0, 4.0, 1.0])
        pruned = prune_page_features(vector, budget=2)
        self.assertEqual(pruned.feature_ids.tolist(), [1, 2])
        self.assertEqual(pruned.weights.tolist(), [5.0, 4.0])

    def test_query_pruning_uses_pooled_weight_times_idf(self):
        vector = _vector([1, 2, 3, 4], [5.0, 2.0, 1.0, 8.0])
        idf = np.asarray([0.0, 0.2, 2.0, 3.0, 0.1], dtype=np.float32)
        pruned = prune_query_features(vector, idf, budget=2)

        # Scores are [1.0, 4.0, 3.0, 0.8], so features 2 and 3 remain.
        self.assertEqual(pruned.feature_ids.tolist(), [2, 3])
        self.assertEqual(pruned.weights.tolist(), [2.0, 1.0])

    def test_query_active_mask_is_applied_before_budget(self):
        vector = _vector([1, 2, 3], [5.0, 4.0, 3.0])
        idf = np.ones(4, dtype=np.float32)
        active = np.asarray([False, False, True, True])
        pruned = prune_query_features(
            vector,
            idf,
            budget=2,
            active_mask=active,
        )
        self.assertEqual(pruned.feature_ids.tolist(), [2, 3])

    def test_default_feature_budgets_are_paper_settings(self):
        self.assertEqual(DEFAULT_PAGE_FEATURE_BUDGET, 1500)
        self.assertEqual(DEFAULT_QUERY_FEATURE_BUDGET, 70)

        page = _vector(
            np.arange(1600),
            np.arange(1, 1601, dtype=np.float32),
        )
        query = _vector(
            np.arange(100),
            np.arange(1, 101, dtype=np.float32),
        )
        page_pruned = prune_page_features(page)
        query_pruned = prune_query_features(
            query,
            np.ones(100, dtype=np.float32),
        )
        self.assertEqual(len(page_pruned), 1500)
        self.assertEqual(page_pruned.feature_ids[0], 100)
        self.assertEqual(len(query_pruned), 70)
        self.assertEqual(query_pruned.feature_ids[0], 30)

    def test_invalid_pruning_inputs_fail_closed(self):
        vector = _vector([1], [1.0])
        with self.assertRaises(ValueError):
            prune_page_features(vector, budget=0)
        with self.assertRaises(TypeError):
            prune_query_features(vector, np.ones(2, dtype=np.int32))
        with self.assertRaises(ValueError):
            prune_query_features(vector, np.asarray([1.0], dtype=np.float32))
        with self.assertRaises(ValueError):
            prune_query_features(
                vector,
                np.ones(2, dtype=np.float32),
                idf_power=-1,
            )


if __name__ == "__main__":
    unittest.main()
