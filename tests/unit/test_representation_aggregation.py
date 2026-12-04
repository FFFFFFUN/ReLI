from __future__ import annotations

import math
import unittest

import numpy as np
import torch

from reli.representation.aggregation import (
    SparseAccessVector,
    aggregate_page_access_codes,
    aggregate_query_access_codes,
)
from reli.representation.codes import SparseTokenCodes


class SparseAggregationTest(unittest.TestCase):
    def setUp(self):
        self.codes = SparseTokenCodes(
            indices=torch.tensor(
                [
                    [2, 1, 4],
                    [1, 3, 3],
                ],
                dtype=torch.long,
            ),
            values=torch.tensor(
                [
                    [1.0, 2.0, 0.0],
                    [3.0, 4.0, 5.0],
                ]
            ),
            dict_size=6,
        )

    def test_page_and_query_use_sum_of_log1p(self):
        page = aggregate_page_access_codes(self.codes)
        query = aggregate_query_access_codes(self.codes)

        self.assertTrue(np.array_equal(page.feature_ids, np.array([1, 2, 3])))
        expected = np.asarray(
            [
                math.log1p(2.0) + math.log1p(3.0),
                math.log1p(1.0),
                math.log1p(4.0) + math.log1p(5.0),
            ],
            dtype=np.float32,
        )
        self.assertTrue(np.allclose(page.weights, expected, atol=1e-7))
        self.assertTrue(np.array_equal(query.feature_ids, page.feature_ids))
        self.assertTrue(np.array_equal(query.weights, page.weights))

    def test_zero_activations_do_not_create_features(self):
        codes = SparseTokenCodes(
            indices=torch.tensor([[1, 2], [2, 3]], dtype=torch.long),
            values=torch.zeros(2, 2),
            dict_size=4,
        )
        vector = aggregate_page_access_codes(codes)
        self.assertEqual(len(vector), 0)
        self.assertEqual(vector.feature_ids.dtype, np.int32)
        self.assertEqual(vector.weights.dtype, np.float32)

    def test_canonical_vector_is_sorted_and_round_trips(self):
        vector = SparseAccessVector.from_mapping({7: 0.5, 2: 3.0, 4: 0.0})
        self.assertEqual(vector.feature_ids.tolist(), [2, 7])
        self.assertEqual(vector.as_mapping(), {2: 3.0, 7: 0.5})
        with self.assertRaises(ValueError):
            SparseAccessVector(
                feature_ids=np.asarray([2, 1], dtype=np.int32),
                weights=np.asarray([1.0, 2.0], dtype=np.float32),
            )


if __name__ == "__main__":
    unittest.main()
