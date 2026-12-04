from __future__ import annotations

import unittest

import torch

from reli.representation.codes import (
    SparseTokenCodes,
    access_code_prefix,
    recovery_code_prefix,
    select_nonnegative_topk,
)


class SparseTokenCodesTest(unittest.TestCase):
    def test_topk_matches_sae_relu_convention(self):
        pre_activations = torch.tensor(
            [
                [2.0, -4.0, 1.5, 0.5],
                [-3.0, -1.0, -2.0, -4.0],
            ]
        )
        codes = select_nonnegative_topk(pre_activations, 3)

        expected_values, expected_indices = torch.topk(
            pre_activations,
            k=3,
            dim=-1,
        )
        self.assertTrue(torch.equal(codes.indices, expected_indices))
        self.assertTrue(
            torch.equal(codes.values, torch.relu(expected_values))
        )
        self.assertEqual(codes.dict_size, 4)
        self.assertEqual(codes.n_tokens, 2)
        self.assertEqual(codes.budget, 3)

    def test_access_and_recovery_are_prefixes_of_one_ranking(self):
        ranked = SparseTokenCodes(
            indices=torch.tensor([[7, 2, 5, 3]], dtype=torch.long),
            values=torch.tensor([[4.0, 3.0, 2.0, 1.0]]),
            dict_size=8,
        )
        access = access_code_prefix(ranked, 2)
        recovery = recovery_code_prefix(ranked, 4)

        self.assertEqual(access.indices.tolist(), [[7, 2]])
        self.assertEqual(recovery.indices.tolist(), [[7, 2, 5, 3]])
        self.assertEqual(access.values.tolist(), [[4.0, 3.0]])
        self.assertEqual(recovery.values.tolist(), [[4.0, 3.0, 2.0, 1.0]])

    def test_empty_token_sequence_is_supported(self):
        codes = select_nonnegative_topk(torch.empty(0, 6), 2)
        self.assertEqual(tuple(codes.indices.shape), (0, 2))
        self.assertEqual(tuple(codes.values.shape), (0, 2))

    def test_invalid_codes_fail_closed(self):
        with self.assertRaises(TypeError):
            SparseTokenCodes(torch.zeros(1, 2), torch.zeros(1, 2))
        with self.assertRaises(TypeError):
            SparseTokenCodes(
                torch.zeros(1, 2, dtype=torch.long),
                torch.zeros(1, 2, dtype=torch.long),
            )
        with self.assertRaises(ValueError):
            SparseTokenCodes(
                torch.tensor([[-1]], dtype=torch.long),
                torch.ones(1, 1),
            )
        with self.assertRaises(ValueError):
            SparseTokenCodes(
                torch.tensor([[3]], dtype=torch.long),
                torch.ones(1, 1),
                dict_size=3,
            )
        with self.assertRaises(ValueError):
            SparseTokenCodes(
                torch.zeros(1, 2, dtype=torch.long),
                torch.tensor([[1.0, -1.0]]),
            )
        with self.assertRaises(ValueError):
            select_nonnegative_topk(torch.ones(1, 3), 4)


if __name__ == "__main__":
    unittest.main()
