from __future__ import annotations

import unittest

import torch

from reli.retrieval.maxsim import (
    maxsim_score,
    maxsim_scores,
    maxsim_scores_padded,
    stable_rank,
)


class MaxSimTest(unittest.TestCase):
    def test_maxsim_matches_manual_token_maxima(self) -> None:
        query = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        page = torch.tensor(
            [[0.8, 0.2], [0.1, 0.7], [-1.0, -1.0]]
        )

        score = maxsim_score(query, page)

        self.assertAlmostEqual(score.item(), 1.5)

    def test_padded_batch_ignores_negative_padding(self) -> None:
        query = torch.tensor([[1.0, 0.0]])
        pages = torch.tensor(
            [
                [[-0.5, 0.0], [0.0, 0.0]],
                [[0.2, 0.0], [0.4, 0.0]],
            ]
        )
        lengths = torch.tensor([1, 2])

        scores = maxsim_scores_padded(query, pages, lengths)

        self.assertTrue(torch.equal(scores, torch.tensor([-0.5, 0.4])))

    def test_variable_length_batch_matches_individual_scoring(
        self,
    ) -> None:
        generator = torch.Generator().manual_seed(4)
        query = torch.randn(3, 5, generator=generator)
        pages = [
            torch.randn(2, 5, generator=generator),
            torch.randn(7, 5, generator=generator),
            torch.randn(1, 5, generator=generator),
        ]

        batched = maxsim_scores(query, pages)
        separate = torch.stack(
            [maxsim_score(query, page) for page in pages]
        )

        self.assertTrue(torch.allclose(batched, separate, rtol=0, atol=1e-6))

    def test_stable_rank_preserves_input_order_for_ties(self) -> None:
        ranked_ids, ranked_scores = stable_rank(
            ["page-c", "page-a", "page-b"],
            torch.tensor([0.5, 1.0, 1.0]),
            limit=2,
        )

        self.assertEqual(ranked_ids, ("page-a", "page-b"))
        self.assertTrue(
            torch.equal(ranked_scores, torch.tensor([1.0, 1.0]))
        )

    def test_maxsim_rejects_invalid_shapes(self) -> None:
        with self.assertRaisesRegex(ValueError, "shape"):
            maxsim_score(torch.ones(2), torch.ones(2, 2))


if __name__ == "__main__":
    unittest.main()
