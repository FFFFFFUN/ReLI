from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from reli.sae.checkpoint import save_sae_checkpoint
from reli.sae.inference import SparseQueryEncoder
from reli.sae.model import TopKSparseAutoencoder
from reli.storage.sae import export_sae_serving_artifact


def _model(*, dtype: torch.dtype = torch.float32) -> TopKSparseAutoencoder:
    model = TopKSparseAutoencoder(
        input_dim=4,
        dict_size=7,
        top_k=3,
        dead_threshold_steps=11,
    ).to(dtype=dtype)
    with torch.no_grad():
        model.pre_bias.copy_(
            torch.tensor([0.25, -0.5, 0.75, -1.0], dtype=dtype)
        )
        model.encoder.weight.copy_(
            torch.arange(28, dtype=dtype).reshape(7, 4) / 13 - 0.8
        )
        model.encoder.bias.copy_(
            torch.linspace(-0.4, 0.5, 7, dtype=dtype)
        )
    return model.eval()


def _encoder(model: TopKSparseAutoencoder) -> SparseQueryEncoder:
    return SparseQueryEncoder(
        model.pre_bias,
        model.encoder.weight,
        model.encoder.bias,
    )


class SparseQueryEncoderTest(unittest.TestCase):
    def test_exactly_matches_training_model_for_multiple_budgets(self) -> None:
        model = _model()
        encoder = _encoder(model)
        x = torch.tensor(
            [
                [0.25, 1.0, -0.5, 2.0],
                [-1.0, 0.5, 1.25, -0.75],
                [2.0, -1.5, 0.0, 0.5],
            ]
        )

        for top_k in (1, 2, 4, 7):
            expected = model.encode_topk(x, top_k=top_k)
            actual = encoder.encode_topk(x, top_k=top_k)
            for expected_tensor, actual_tensor in zip(expected, actual):
                self.assertTrue(torch.equal(actual_tensor, expected_tensor))

        self.assertEqual(
            set(encoder.state_dict()),
            {"pre_bias", "encoder_weight", "encoder_bias"},
        )
        self.assertFalse(encoder.training)

    def test_constructor_clones_state_and_encoding_is_immutable(self) -> None:
        model = _model()
        source = (
            model.pre_bias.detach().clone(),
            model.encoder.weight.detach().clone(),
            model.encoder.bias.detach().clone(),
        )
        encoder = SparseQueryEncoder(*source)
        before = {
            name: tensor.clone()
            for name, tensor in encoder.state_dict().items()
        }

        source[0].add_(100)
        source[1].zero_()
        source[2].sub_(100)
        x = torch.arange(12, dtype=torch.float32).reshape(3, 4) / 5
        outputs = encoder.encode_topk(x, top_k=3)

        for name, tensor in encoder.state_dict().items():
            self.assertTrue(torch.equal(tensor, before[name]))
            self.assertFalse(tensor.requires_grad)
        for tensor in outputs:
            self.assertFalse(tensor.requires_grad)
        with self.assertRaises(RuntimeError):
            encoder.train()
        self.assertIs(encoder.train(False), encoder)
        self.assertFalse(encoder.training)

    def test_dtype_and_device_movement_on_cpu(self) -> None:
        model = _model()
        encoder = _encoder(model).to(device="cpu", dtype=torch.float64)
        reference = model.to(device="cpu", dtype=torch.float64)
        x = torch.randn(5, 4, dtype=torch.float64)

        expected = reference.encode_topk(x, top_k=5)
        actual = encoder.encode_topk(x, top_k=5)
        self.assertEqual(encoder.pre_bias.device.type, "cpu")
        self.assertEqual(encoder.pre_bias.dtype, torch.float64)
        for expected_tensor, actual_tensor in zip(expected, actual):
            self.assertTrue(torch.equal(actual_tensor, expected_tensor))

    def test_serving_artifacts_for_both_roles_are_accepted(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "sae.pt"
            model = _model()
            save_sae_checkpoint(
                model,
                checkpoint,
                epoch=1,
                global_step=2,
                args={"config": {"backbone": "argus9b"}},
            )

            for role in ("access", "reli"):
                artifact = export_sae_serving_artifact(
                    checkpoint,
                    root / role,
                    role=role,
                )
                encoder = SparseQueryEncoder.from_serving_artifact(
                    artifact,
                    device="cpu",
                )
                self.assertEqual(encoder.input_dim, artifact.input_dim)
                self.assertEqual(
                    encoder.dict_size,
                    artifact.dictionary_size,
                )
                self.assertEqual(
                    set(encoder.state_dict()),
                    {"pre_bias", "encoder_weight", "encoder_bias"},
                )
                x = torch.randn(3, 4)
                expected = model.encode_topk(x, top_k=3)
                actual = encoder.encode_topk(x, top_k=3)
                for expected_tensor, actual_tensor in zip(expected, actual):
                    self.assertTrue(
                        torch.equal(actual_tensor, expected_tensor)
                    )

    def test_serving_artifact_is_promoted_to_formal_fp32_encoder(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "sae.pt"
            model = _model(dtype=torch.float16)
            save_sae_checkpoint(
                model,
                checkpoint,
                epoch=1,
                global_step=2,
                args={"config": {"backbone": "argus9b"}},
            )
            artifact = export_sae_serving_artifact(
                checkpoint,
                root / "access",
                role="access",
            )
            encoder = SparseQueryEncoder.from_serving_artifact(artifact)

            self.assertEqual(encoder.pre_bias.dtype, torch.float32)
            self.assertEqual(encoder.encoder_weight.dtype, torch.float32)
            self.assertEqual(encoder.encoder_bias.dtype, torch.float32)

    def test_invalid_constructor_tensors_fail_closed(self) -> None:
        pre_bias = torch.zeros(4)
        weight = torch.zeros(7, 4)
        bias = torch.zeros(7)

        invalid_cases = (
            (([0.0], weight, bias), TypeError),
            ((pre_bias.reshape(2, 2), weight, bias), ValueError),
            ((pre_bias, weight.reshape(2, 14), bias), ValueError),
            ((pre_bias, weight, bias.reshape(1, 7)), ValueError),
            ((torch.zeros(0), torch.zeros(7, 0), bias), ValueError),
            ((pre_bias, torch.zeros(0, 4), torch.zeros(0)), ValueError),
            ((pre_bias, torch.zeros(6, 4), bias), ValueError),
            ((pre_bias.double(), weight, bias), TypeError),
            ((pre_bias, weight[:, ::2], bias), ValueError),
            ((pre_bias, weight, torch.tensor([0.0] * 6 + [float("nan")])), ValueError),
        )
        for values, error_type in invalid_cases:
            with self.subTest(values=tuple(type(value) for value in values)):
                with self.assertRaises(error_type):
                    SparseQueryEncoder(*values)

    def test_invalid_inputs_and_budgets_fail_closed(self) -> None:
        encoder = _encoder(_model())
        valid = torch.zeros(2, 4)

        with self.assertRaises(TypeError):
            encoder.encode_topk([[0.0] * 4], top_k=1)
        with self.assertRaises(ValueError):
            encoder.encode_topk(torch.zeros(4), top_k=1)
        with self.assertRaises(ValueError):
            encoder.encode_topk(torch.zeros(0, 4), top_k=1)
        with self.assertRaises(ValueError):
            encoder.encode_topk(torch.zeros(2, 3), top_k=1)
        with self.assertRaises(ValueError):
            encoder.encode_topk(torch.zeros(4, 4)[::2], top_k=1)
        with self.assertRaises(TypeError):
            encoder.encode_topk(valid.double(), top_k=1)
        with self.assertRaises(ValueError):
            encoder.encode_topk(
                torch.tensor(
                    [[0.0, 0.0, float("inf"), 0.0]],
                    dtype=torch.float32,
                ),
                top_k=1,
            )
        for budget, error_type in (
            (True, TypeError),
            (1.5, TypeError),
            (0, ValueError),
            (8, ValueError),
        ):
            with self.subTest(top_k=budget):
                with self.assertRaises(error_type):
                    encoder.encode_topk(valid, top_k=budget)

    def test_non_artifact_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            SparseQueryEncoder.from_serving_artifact(object())  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
