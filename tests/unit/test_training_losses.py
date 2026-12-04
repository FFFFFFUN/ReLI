from __future__ import annotations

import unittest

import torch

from reli.training.losses import (
    EvidenceGuidedReconstructionLoss,
    build_act_from_topk,
    dead_latent_aux_loss,
    reconstruction_loss,
    weighted_reconstruction_loss,
)


class TrainingLossesTest(unittest.TestCase):
    def test_reconstruction_loss_sums_dimensions_then_averages_tokens(self):
        target = torch.zeros(2, 2)
        reconstruction = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        self.assertEqual(
            reconstruction_loss(reconstruction, target).item(),
            (1.0 + 4.0 + 9.0 + 16.0) / 2.0,
        )

    def test_weighted_loss_uses_weight_mass_and_detaches_weights(self):
        target = torch.zeros(2, 2)
        reconstruction = torch.tensor(
            [[1.0, 2.0], [3.0, 4.0]],
            requires_grad=True,
        )
        weights = torch.tensor([1.0, 3.0], requires_grad=True)
        loss = weighted_reconstruction_loss(reconstruction, target, weights)
        expected = (5.0 * 1.0 + 25.0 * 3.0) / 4.0
        self.assertAlmostEqual(loss.item(), expected)
        loss.backward()
        self.assertIsNotNone(reconstruction.grad)
        self.assertIsNone(weights.grad)

        zeros = weighted_reconstruction_loss(
            reconstruction.detach(),
            target,
            torch.zeros(2),
        )
        self.assertEqual(zeros.item(), 0.0)

    def test_public_egr_module_matches_weighted_function(self):
        target = torch.zeros(2, 2)
        reconstruction = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        weights = torch.tensor([1.0, 3.0])
        torch.testing.assert_close(
            EvidenceGuidedReconstructionLoss()(
                reconstruction,
                target,
                weights,
            ),
            weighted_reconstruction_loss(
                reconstruction,
                target,
                weights,
            ),
        )

    def test_dead_latent_aux_loss_matches_manual_reconstruction(self):
        pre_act = torch.tensor([[3.0, 2.0, -1.0]])
        dead_mask = torch.tensor([True, True, False])
        residual = torch.tensor([[1.0, 2.0]])
        decoder_weight = torch.tensor(
            [
                [1.0, 0.0, 5.0],
                [0.0, 1.0, 6.0],
            ]
        )
        loss = dead_latent_aux_loss(
            pre_act,
            dead_mask,
            residual,
            decoder_weight,
            k_aux=1,
        )
        # The strongest dead latent reconstructs [3, 0].
        self.assertEqual(loss.item(), (3.0 - 1.0) ** 2 + (0.0 - 2.0) ** 2)
        no_dead = dead_latent_aux_loss(
            pre_act,
            torch.zeros(3, dtype=torch.bool),
            residual,
            decoder_weight,
        )
        self.assertEqual(no_dead.item(), 0.0)
        self.assertEqual(no_dead.device, residual.device)

    def test_build_act_uses_ranked_prefix(self):
        pre_act = torch.zeros(2, 5)
        indices = torch.tensor([[4, 1, 3], [0, 2, 1]])
        values = torch.tensor([[5.0, 4.0, 3.0], [2.0, 1.0, 0.5]])
        act = build_act_from_topk(pre_act, indices, values, 2)
        self.assertTrue(
            torch.equal(
                act,
                torch.tensor(
                    [
                        [0.0, 4.0, 0.0, 0.0, 5.0],
                        [2.0, 0.0, 1.0, 0.0, 0.0],
                    ]
                ),
            )
        )
        with self.assertRaises(ValueError):
            build_act_from_topk(pre_act, indices, values, 4)


if __name__ == "__main__":
    unittest.main()
