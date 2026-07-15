"""Convergence detector — the #1408/#1509 family (loss that won't go down).

A single-run smell test: over a healthy finetune the loss trends down. If the
tail-mean isn't meaningfully below the head-mean (default 5%), flag a possible
non-convergence / dead-gradient bug. Heuristic by design — a signal to look, not
a proof.
"""

from __future__ import annotations

from ..registry import detector
from ..result import Finding, RunResult, Status
from .base import Detector


@detector("convergence")
class ConvergenceDetector(Detector):
    min_steps: int = 12
    rel_drop: float = 0.05          # tail must be >=5% below head

    def inspect(self, run: RunResult) -> Finding:
        losses = [s.loss_f for s in run.steps if s.loss_f == s.loss_f]  # drop NaN
        if len(losses) < self.min_steps:
            return Finding.clear("convergence")
        k = max(3, len(losses) // 4)
        head = sum(losses[:k]) / k
        tail = sum(losses[-k:]) / k
        drop = (head - tail) / abs(head) if head else 0.0
        if drop >= self.rel_drop:
            return Finding.clear("convergence")
        return Finding("convergence", True, Status.REGRESSION,
                       detail=f"loss not converging: head≈{head:.3f} tail≈{tail:.3f} "
                              f"(drop {drop:+.1%}, want ≥{self.rel_drop:.0%})")
