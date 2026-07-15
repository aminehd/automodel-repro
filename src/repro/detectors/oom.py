"""OOM detector — the #1176/#1853/#1093 family.

A CUDA out-of-memory is technically a crash, but worth calling out on its own so
a memory bug reads as ``oom`` not a generic ``crash``. Runs before ``crash`` in
the default order so it wins when both would fire.
"""

from __future__ import annotations

import re

from ..registry import detector
from ..result import Finding, RunResult, Status
from .base import Detector

_OOM = re.compile(
    r"CUDA out of memory|OutOfMemoryError|torch\.cuda\.OutOfMemoryError|"
    r"CUBLAS_STATUS_ALLOC_FAILED|NCCL.*out of memory", re.I)


@detector("oom")
class OomDetector(Detector):
    def inspect(self, run: RunResult) -> Finding:
        m = _OOM.search(run.out)
        if not m:
            return Finding.clear("oom")
        line = next((l.strip() for l in run.out.splitlines() if _OOM.search(l)), m.group(0))
        return Finding("oom", True, Status.OOM,
                       detail=f"out-of-memory after {run.n_steps} steps: {line[:200]}")
