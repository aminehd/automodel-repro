"""Crash detector — the #2243/#2681/#1687 family (non-zero exit / traceback).

Reports the child's real traceback tail, skipping torchrun's elastic wrapper and
progress-bar noise.
"""

from __future__ import annotations

from ..registry import detector
from ..result import Finding, RunResult, Status
from .base import Detector

_TB = "Traceback (most recent call last)"


def traceback_tail(out: str, n: int = 40) -> str:
    lines = [l for l in out.splitlines() if l.strip() and "it/s]" not in l]
    idx = max((i for i, l in enumerate(lines) if _TB in l), default=None)
    return "\n".join(lines[idx:idx + n] if idx is not None else lines[-n:])


@detector("crash")
class CrashDetector(Detector):
    def inspect(self, run: RunResult) -> Finding:
        if run.rc == 0:
            return Finding.clear("crash")
        where = "at startup" if run.n_steps == 0 else f"after {run.n_steps} steps"
        return Finding("crash", True, Status.CRASH,
                       detail=f"exit {run.rc} {where}\n{traceback_tail(run.out)}")
