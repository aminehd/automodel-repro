"""Detector interfaces.

Two shapes, because reproductions come in two shapes:

* :class:`Detector` inspects **one** run — NaN, crash, OOM, non-convergence.
* :class:`ComparativeDetector` inspects a run **against a baseline** run — parity,
  regression (e.g. sdpa vs eager, fix-branch vs main, NeMo vs a reference).

Subclass one, decorate with ``@detector("name")``, return a :class:`Finding`.
The engine wires everything by name; detectors never import each other.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from ..result import Finding, RunResult


class Detector(ABC):
    """Judges a single run."""

    name: str = "base"
    comparative: bool = False

    @abstractmethod
    def inspect(self, run: RunResult) -> Finding:
        raise NotImplementedError


class ComparativeDetector(Detector):
    """Judges a run against a baseline. ``inspect`` alone is a no-op clear; the
    engine calls :meth:`compare` when a ``compare_to`` baseline exists."""

    comparative = True

    def inspect(self, run: RunResult) -> Finding:  # pragma: no cover - needs baseline
        return Finding.clear(self.name)

    @abstractmethod
    def compare(self, run: RunResult, baseline: RunResult) -> Finding:
        raise NotImplementedError
