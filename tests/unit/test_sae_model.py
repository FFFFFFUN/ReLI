from __future__ import annotations

import unittest

import torch

from reli.sae.model import SAEForwardOutput, TopKSparseAutoencoder


class TopKSparseAutoencoderTest(unittest.TestCase):
    def test_checkpoint_keys_config_and_decoder_normalization(self):
        torch.manual_seed(7)
        model = TopKSparseAutoencoder(
            input_dim=3,
            dict_size=5,
            top_k=2,
            dead_threshold_steps=9,
        )
        self.assertEqual(
            set(model.state_dict()),
            {
                "pre_bias",
                "steps_since_fired",
                "encoder.weight",
                "encoder.bias",
                "decoder.weight",
            },
        )
        self.assertTrue(
            torch.allclose(
                model.decoder.weight.norm(dim=0),
                torch.ones(5),
                atol=1e-6,
            )
        )
        self.assertEqual(
            model.model_config(),
            {
                "input_dim": 3,
                "dict_size": 5,
                "top_k": 2,
                "dead_threshold_steps": 9,
                "architecture": "topk_sae",
            },
        )

    def test_encode_relu_topk_and_sparse_decode_match_dense_decode(self):
        model = TopKSparseAutoencoder(
            input_dim=2,
            dict_size=4,
            top_k=2,
            init_decoder_from_encoder=False,
        )
        with torch.no_grad():
            model.pre_bias.copy_(torch.tensor([0.5, -0.5]))
            model.encoder.weight.copy_(
                torch.tensor(
                    [
                        [1.0, 0.0],
                        [0.0, 1.0],
                        [-1.0, 0.0],
                        [0.0, -1.0],
                    ]
                )
            )
            model.encoder.bias.copy_(torch.tensor([0.0, 0.0, -3.0, -4.0]))
            model.decoder.weight.copy_(
                torch.tensor(
                    [
                        [1.0, 2.0, 3.0, 4.0],
                        [5.0, 6.0, 7.0, 8.0],
                    ]
                )
            )

        x = torch.tensor([[2.5, 0.5], [0.0, 1.0]])
        indices, values, pre_act = model.encode_topk(x)
        dense_act, dense_pre_act = model.encode_dense(x)
        self.assertTrue(torch.equal(pre_act, dense_pre_act))
        self.assertTrue(bool((values >= 0).all()))
        self.assertEqual(
            (dense_act > 0).sum(dim=-1).tolist(),
            [2, 1],
        )
        self.assertTrue(
            torch.allclose(
                model.decode_topk(indices, values),
                model.decode(dense_act),
            )
        )

        prefix_act = torch.zeros_like(pre_act)
        prefix_act.scatter_(-1, indices[:, :1], values[:, :1])
        self.assertTrue(
            torch.allclose(
                model.decode_topk(indices, values, k=1),
                model.decode(prefix_act),
            )
        )

    def test_forward_and_dead_latent_counters(self):
        model = TopKSparseAutoencoder(
            input_dim=2,
            dict_size=3,
            top_k=1,
            dead_threshold_steps=2,
        )
        output = model(torch.ones(2, 2))
        self.assertIsInstance(output, SAEForwardOutput)
        self.assertEqual(output.act.shape, (2, 3))
        self.assertEqual(output.reconstruction.shape, (2, 2))

        first = torch.tensor([[1.0, 0.0, 0.0]])
        model.update_dead_neuron_stats(first)
        self.assertEqual(model.steps_since_fired.tolist(), [0, 1, 1])
        model.update_dead_neuron_stats(first)
        self.assertEqual(model.get_dead_mask().tolist(), [False, True, True])
        second = torch.tensor([[0.0, 2.0, 0.0]])
        model.update_dead_neuron_stats(second)
        self.assertEqual(model.steps_since_fired.tolist(), [1, 0, 3])

    def test_invalid_budgets_and_sparse_shapes_fail_closed(self):
        with self.assertRaises(ValueError):
            TopKSparseAutoencoder(input_dim=2, dict_size=3, top_k=4)
        model = TopKSparseAutoencoder(input_dim=2, dict_size=3, top_k=1)
        with self.assertRaises(ValueError):
            model.encode_topk(torch.ones(1, 2), top_k=0)
        with self.assertRaises(ValueError):
            model.decode_topk(
                torch.zeros(1, 2, dtype=torch.long),
                torch.zeros(1, 1),
            )
        with self.assertRaises(TypeError):
            model.decode_topk(torch.zeros(1, 1), torch.zeros(1, 1))


if __name__ == "__main__":
    unittest.main()
