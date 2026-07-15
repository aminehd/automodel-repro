"""Parity detector — the #2118/#1863 family (a run vs a baseline).

Comparative: fires when a case's final loss diverges from its ``compare_to``
baseline by more than ``rel_tol``. This is the sdpa-vs-eager / fix-vs-main /
NeMo-vs-reference check — the differential repro so many of these bugs need.
"""

from __future__ import annotations

from ..registry import detector
from ..result import Finding, RunResult, Status
from .base import ComparativeDetector


def _final_loss(run: RunResult) -> float | None:
    finite = [s.loss_f for s in run.steps if s.loss_f == s.loss_f]
    return finite[-1] if finite else None


@detector("parity")
class ParityDetector(ComparativeDetector):
    rel_tol: float = 0.10           # 10% final-loss divergence

    def compare(self, run: RunResult, baseline: RunResult) -> Finding:
        a, b = _final_loss(run), _final_loss(baseline)
        if a is None or b is None:
            return Finding("parity", True, Status.MISMATCH,
                           detail=f"missing final loss (run={a}, baseline={b})")
        rel = abs(a - b) / (abs(b) + 1e-9)
        if rel <= self.rel_tol:
            return Finding("parity", False, Status.CLEAN,
                           detail=f"final loss matches ({a:.3f} vs {b:.3f}, {rel:.1%})")
        return Finding("parity", True, Status.MISMATCH,
                       detail=f"final loss diverges: {a:.3f} vs baseline {b:.3f} "
                              f"({rel:.1%} > {self.rel_tol:.0%})")
