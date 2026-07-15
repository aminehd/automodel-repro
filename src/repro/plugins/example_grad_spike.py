"""Example plugin — copy this to add a custom check without touching the core.

A *completely new* kind of repro is one file: subclass a detector base, decorate
with ``@detector("name")``, return a Finding. Reference it from a config's
``detect = [...]`` (built-ins are always available; plugins here auto-load, or
pass ``--plugin your.module``).

This one flags a grad_norm spike above a threshold — a softer signal than a full
NaN, useful for catching instability a few steps *before* it blows up.
"""

from __future__ import annotations

from repro.detectors.base import Detector
from repro.registry import detector
from repro.result import Finding, RunResult, Status


@detector("grad_spike")
class GradSpikeDetector(Detector):
    threshold: float = 1e4

    def inspect(self, run: RunResult) -> Finding:
        for s in run.steps:
            try:
                g = float(s.grad_norm)
            except ValueError:
                continue
            if g > self.threshold:
                return Finding("grad_spike", True, Status.REGRESSION, at_step=s.i,
                               detail=f"grad_norm {g:.1f} > {self.threshold:.0f} at step {s.i}")
        return Finding.clear("grad_spike")
