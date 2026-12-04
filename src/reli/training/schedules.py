"""Sparse-budget schedule for ReLI's boundary-adaptive supervision.

This module produces the current budget ``K_t`` and companion budget
``K_c(t)`` used by the reconstruction terms in Eq. (9).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class BoundaryAdaptiveSchedule:
    """Linearly anneal ``K_t`` and retain the larger companion ``K_c(t)``.

    ``loss_encode_top_k`` is the largest ranked latent prefix produced for
    training losses.  Once annealing reaches ``end_top_k``, the current budget
    remains there.  The companion remains active after that point whenever its
    clipped budget is larger and ``companion_weight`` is positive.
    """

    start_top_k: int
    end_top_k: int
    loss_encode_top_k: int
    anneal_fraction: float = 0.7
    companion_multiplier: float = 4.0
    companion_weight: float = 0.125

    def __post_init__(self) -> None:
        for field, value in (
            ("start_top_k", self.start_top_k),
            ("end_top_k", self.end_top_k),
            ("loss_encode_top_k", self.loss_encode_top_k),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{field} must be a positive integer")
        if self.end_top_k > self.start_top_k:
            raise ValueError("end_top_k must be <= start_top_k")
        if self.start_top_k > self.loss_encode_top_k:
            raise ValueError("start_top_k cannot exceed loss_encode_top_k")
        if not 0.0 < float(self.anneal_fraction) <= 1.0:
            raise ValueError("anneal_fraction must be in (0, 1]")
        if float(self.companion_multiplier) < 1.0:
            raise ValueError("companion_multiplier must be >= 1")
        if float(self.companion_weight) < 0.0:
            raise ValueError("companion_weight must be nonnegative")

    def current_top_k(self, step_index: int, total_steps: int) -> int:
        """Return ``K_t`` for a zero-based optimizer step."""

        anneal_steps = max(
            1,
            int(
                round(
                    max(1, int(total_steps))
                    * float(self.anneal_fraction)
                )
            ),
        )
        progress = min(
            max(float(step_index) / float(anneal_steps), 0.0),
            1.0,
        )
        current = int(
            round(
                self.start_top_k
                + (self.end_top_k - self.start_top_k) * progress
            )
        )
        return max(1, min(self.loss_encode_top_k, current))

    def companion_top_k(self, current_top_k: int) -> int | None:
        """Return the clipped companion budget for the current step."""

        current = int(current_top_k)
        if current <= 0 or current > self.loss_encode_top_k:
            raise ValueError(
                "current_top_k must be within the encoded latent prefix"
            )
        if self.companion_weight <= 0.0:
            return None
        companion = int(round(current * float(self.companion_multiplier)))
        companion = max(current, min(self.loss_encode_top_k, companion))
        if companion <= current:
            return None
        return companion

    def budgets_at_step(
        self,
        step_index: int,
        total_steps: int,
    ) -> tuple[int, int | None]:
        """Return the current and companion budgets for one optimizer step."""

        current = self.current_top_k(step_index, total_steps)
        return current, self.companion_top_k(current)


__all__ = ["BoundaryAdaptiveSchedule"]
