"""NaN detector — the #2208/#1883/#2207 family.

Scans the *parsed* step fields (never a naive ``"nan" in output`` — a warning or
tokenizer string trips that). Fires on the first non-finite loss or grad_norm.
"""

from __future__ import annotations

import math

from ..registry import detector
from ..result import Finding, RunResult, Status
from .base import Detector


def _nonfinite(tok: str) -> bool:
    t = tok.strip().lower()
    if t in ("nan", "inf", "-inf", "+inf"):
        return True
    try:
        return not math.isfinite(float(t))
    except ValueError:
        return False


@detector("nan")
class NanDetector(Detector):
    def inspect(self, run: RunResult) -> Finding:
        for s in run.steps:
            if _nonfinite(s.loss) or _nonfinite(s.grad_norm):
                return Finding("nan", True, Status.NAN, at_step=s.i,
                               detail=f"non-finite at step {s.i}: "
                                      f"loss={s.loss} grad_norm={s.grad_norm}")
        return Finding.clear("nan")
