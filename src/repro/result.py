"""Typed outputs: a raw run, a detector's finding, and the aggregate report."""

from __future__ import annotations

import enum
import re
from dataclasses import dataclass, field

_STEP = re.compile(r"step\s+(\d+)\b.*?loss\s+([^\s|]+).*?grad_norm\s+([^\s|]+)", re.I)


class Status(str, enum.Enum):
    """Outcome vocabulary — one per detector family, plus meta states."""

    CLEAN = "clean"
    NAN = "nan"
    CRASH = "crash"
    OOM = "oom"
    REGRESSION = "regression"
    MISMATCH = "mismatch"
    ERROR = "error"          # the harness/detector itself failed


@dataclass
class Step:
    i: int
    loss: str
    grad_norm: str

    @property
    def loss_f(self) -> float:
        try:
            return float(self.loss)
        except ValueError:
            return float("nan")


@dataclass
class RunResult:
    """What a runner hands back. Parsing of step lines is done once, here, so
    every detector reads the same structured view."""

    case: str
    out: str
    rc: int
    steps: list[Step] = field(default_factory=list)

    @classmethod
    def from_output(cls, case: str, out: str, rc: int) -> "RunResult":
        steps = [Step(int(m.group(1)), m.group(2), m.group(3))
                 for m in _STEP.finditer(out)]
        return cls(case=case, out=out, rc=rc, steps=steps)

    @property
    def n_steps(self) -> int:
        return len(self.steps)


@dataclass
class Finding:
    """A detector's verdict on a run (or pair of runs)."""

    detector: str
    fired: bool                       # did the detector's condition trigger?
    status: Status
    detail: str = ""
    at_step: int | None = None

    @classmethod
    def clear(cls, detector: str) -> "Finding":
        return cls(detector, False, Status.CLEAN)


@dataclass
class CaseReport:
    case: str
    expect: str
    findings: list[Finding]

    @property
    def outcome(self) -> Status:
        hit = next((f for f in self.findings if f.fired), None)
        return hit.status if hit else Status.CLEAN

    @property
    def matched(self) -> bool:
        """Did the observed outcome match the case's stated expectation?"""
        return self.outcome.value == self.expect

    @property
    def evidence(self) -> str:
        hit = next((f for f in self.findings if f.fired), None)
        return hit.detail if hit else f"{self.findings and self.findings[0]!r}"


@dataclass
class Report:
    cases: list[CaseReport] = field(default_factory=list)

    @property
    def surprises(self) -> list[CaseReport]:
        return [c for c in self.cases if not c.matched]
