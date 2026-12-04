from __future__ import annotations

import unittest

from reli.training.schedules import BoundaryAdaptiveSchedule


class BoundaryAdaptiveScheduleTest(unittest.TestCase):
    def test_linear_current_budget_matches_authoritative_rule(self):
        schedule = BoundaryAdaptiveSchedule(
            start_top_k=32,
            end_top_k=8,
            loss_encode_top_k=32,
            anneal_fraction=0.5,
        )
        self.assertEqual(schedule.current_top_k(0, 100), 32)
        self.assertEqual(schedule.current_top_k(25, 100), 20)
        self.assertEqual(schedule.current_top_k(50, 100), 8)
        self.assertEqual(schedule.current_top_k(99, 100), 8)
        self.assertEqual(schedule.current_top_k(-5, 100), 32)

    def test_companion_is_clipped_and_continues_after_target_is_reached(self):
        schedule = BoundaryAdaptiveSchedule(
            start_top_k=64,
            end_top_k=16,
            loss_encode_top_k=128,
            anneal_fraction=0.7,
            companion_multiplier=4.0,
            companion_weight=0.125,
        )
        self.assertEqual(schedule.budgets_at_step(0, 100), (64, 128))
        current, companion = schedule.budgets_at_step(100, 100)
        self.assertEqual(current, 16)
        self.assertEqual(companion, 64)
        self.assertEqual(schedule.budgets_at_step(1000, 100), (16, 64))

    def test_companion_disappears_only_when_disabled_or_not_larger(self):
        disabled = BoundaryAdaptiveSchedule(
            start_top_k=16,
            end_top_k=8,
            loss_encode_top_k=32,
            companion_weight=0.0,
        )
        self.assertIsNone(disabled.companion_top_k(8))
        equal = BoundaryAdaptiveSchedule(
            start_top_k=16,
            end_top_k=8,
            loss_encode_top_k=16,
            companion_multiplier=1.0,
        )
        self.assertIsNone(equal.companion_top_k(8))
        self.assertIsNone(equal.companion_top_k(16))

    def test_rounding_and_validation_match_training_contract(self):
        schedule = BoundaryAdaptiveSchedule(
            start_top_k=16,
            end_top_k=8,
            loss_encode_top_k=32,
            anneal_fraction=0.7,
            companion_multiplier=2.5,
        )
        # round(max(1, 10) * 0.7) = 7 annealing steps.
        expected = [
            int(round(16 + (8 - 16) * min(step / 7.0, 1.0)))
            for step in range(9)
        ]
        self.assertEqual(
            [schedule.current_top_k(step, 10) for step in range(9)],
            expected,
        )
        self.assertEqual(schedule.companion_top_k(9), 22)

        invalid = (
            {"start_top_k": 0, "end_top_k": 0, "loss_encode_top_k": 1},
            {"start_top_k": 8, "end_top_k": 16, "loss_encode_top_k": 32},
            {"start_top_k": 64, "end_top_k": 16, "loss_encode_top_k": 32},
            {
                "start_top_k": 16,
                "end_top_k": 8,
                "loss_encode_top_k": 32,
                "anneal_fraction": 0.0,
            },
            {
                "start_top_k": 16,
                "end_top_k": 8,
                "loss_encode_top_k": 32,
                "companion_multiplier": 0.5,
            },
        )
        for kwargs in invalid:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    BoundaryAdaptiveSchedule(**kwargs)


if __name__ == "__main__":
    unittest.main()
