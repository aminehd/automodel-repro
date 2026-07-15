"""Runner interface: get a spec to execute, return raw output + return code.

A runner does exactly one thing — make the recipe run somewhere and capture its
combined stdout+stderr and rc. All judgement lives in detectors, so every target
is scored identically. Subclass + ``@runner("name")`` to add a backend (slurm,
k8s, a second cloud, ...).
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from ..spec import ImageEnv, Spec, Target


class Runner(ABC):
    name: str = "base"

    @abstractmethod
    def launch(self, spec: Spec, target: Target, image: ImageEnv) -> tuple[str, int]:
        """Return (combined_output, return_code)."""
        raise NotImplementedError
