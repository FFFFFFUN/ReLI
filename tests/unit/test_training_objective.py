from __future__ import annotations

import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is not installed")
class RecoveryObjectiveTests(unittest.TestCase):
    def setUp(self) -> None:
        assert torch is not None
        from reli.sae import TopKSparseAutoencoder
        from reli.training.schedules import BoundaryAdaptiveSchedule

        torch.manual_seed(4)
        self.model = TopKSparseAutoencoder(
            input_dim=3,
            dict_size=8,
            top_k=2,
            dead_threshold_steps=2,
        )
        self.schedule = BoundaryAdaptiveSchedule(
            start_top_k=4,
            end_top_k=2,
            loss_encode_top_k=4,
            anneal_fraction=0.5,
            companion_multiplier=2,
            companion_weight=0.125,
        )
        self.inputs = torch.randn(5, 3)

    def test_complete_objective_matches_explicit_weighted_sum(self) -> None:
        from reli.training.objective import recovery_objective

        evidence = torch.tensor([1.0, 2.0, 1.0, 3.0, 1.0])
        output = recovery_objective(
            self.model,
            self.inputs,
            step_index=5,
            total_steps=10,
            schedule=self.schedule,
            fixed_top_ks=(1, 2, 4),
            fixed_weights=(1.0, 0.75, 0.35),
            fixed_reconstruction_coefficient=1.0,
            evidence_weights=evidence,
            evidence_current_coefficient=0.025,
            evidence_fixed_coefficient=0.05,
            auxiliary_coefficient=0.03125,
        )
        expected = (
            output.current_reconstruction
            + 0.125 * output.companion_reconstruction
            + output.fixed_reconstruction
            + 0.025 * output.evidence_current
            + 0.05 * output.evidence_fixed
            + 0.03125 * output.auxiliary
        )
        torch.testing.assert_close(output.total, expected)

    def test_current_and_fixed_terms_both_apply_at_same_budget(self) -> None:
        from reli.training.objective import recovery_objective

        output = recovery_objective(
            self.model,
            self.inputs,
            step_index=10,
            total_steps=10,
            schedule=self.schedule,
            fixed_top_ks=(2,),
            fixed_weights=(1.0,),
            fixed_reconstruction_coefficient=1.0,
            evidence_weights=torch.ones(5),
            evidence_current_coefficient=1.0,
            evidence_fixed_coefficient=1.0,
            auxiliary_coefficient=0.0,
        )
        self.assertEqual(output.current_top_k, 2)
        torch.testing.assert_close(
            output.current_reconstruction,
            output.fixed_reconstruction_by_k[2],
        )
        torch.testing.assert_close(
            output.evidence_current,
            output.evidence_fixed_by_k[2],
        )
        torch.testing.assert_close(
            output.total,
            output.current_reconstruction
            + 0.125 * output.companion_reconstruction
            + output.fixed_reconstruction_by_k[2]
            + output.evidence_current
            + output.evidence_fixed_by_k[2],
        )

    def test_egr_coefficients_require_weights(self) -> None:
        from reli.training.objective import recovery_objective

        with self.assertRaisesRegex(ValueError, "require evidence_weights"):
            recovery_objective(
                self.model,
                self.inputs,
                step_index=0,
                total_steps=1,
                schedule=self.schedule,
                fixed_top_ks=(1, 2, 4),
                fixed_weights=(1.0, 0.75, 0.35),
                fixed_reconstruction_coefficient=1.0,
                evidence_weights=None,
                evidence_current_coefficient=0.025,
                evidence_fixed_coefficient=0.05,
                auxiliary_coefficient=0.03125,
            )

    def test_all_budgets_use_one_encode_call(self) -> None:
        from reli.training.objective import recovery_objective

        calls = 0
        original = self.model.encode_topk

        def counted(*args, **kwargs):
            nonlocal calls
            calls += 1
            return original(*args, **kwargs)

        self.model.encode_topk = counted  # type: ignore[method-assign]
        recovery_objective(
            self.model,
            self.inputs,
            step_index=0,
            total_steps=10,
            schedule=self.schedule,
            fixed_top_ks=(1, 2, 4),
            fixed_weights=(1.0, 0.75, 0.35),
            fixed_reconstruction_coefficient=1.0,
            evidence_weights=torch.ones(5),
            evidence_current_coefficient=0.025,
            evidence_fixed_coefficient=0.05,
            auxiliary_coefficient=0.03125,
        )
        self.assertEqual(calls, 1)


if __name__ == "__main__":
    unittest.main()
