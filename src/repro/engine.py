"""Orchestrate a suite: launch each case, run its detectors, build the report.

Runs are cached by case name within a suite so a ``compare_to`` baseline is
launched once and reused by comparative detectors.
"""

from __future__ import annotations

from .registry import get_detector, get_runner
from .result import CaseReport, Finding, Report, RunResult, Status
from .spec import Case, Suite

_ICON = {Status.CLEAN: "✓", Status.NAN: "✗ nan", Status.CRASH: "✗ crash",
         Status.OOM: "✗ oom", Status.REGRESSION: "✗ regr", Status.MISMATCH: "✗ mismatch",
         Status.ERROR: "‼ error"}


class Engine:
    def __init__(self, suite: Suite):
        self.suite = suite
        self._runs: dict[str, RunResult] = {}

    def _run(self, case: Case) -> RunResult:
        if case.name in self._runs:
            return self._runs[case.name]
        runner = get_runner(case.target.kind.value)
        out, rc = runner.launch(case.spec, case.target, self.suite.image)
        run = RunResult.from_output(case.name, out, rc)
        self._runs[case.name] = run
        return run

    def _judge(self, case: Case, run: RunResult) -> list[Finding]:
        findings: list[Finding] = []
        for dname in case.detect:
            det = get_detector(dname)
            try:
                if getattr(det, "comparative", False):
                    if not case.compare_to:
                        continue
                    base_case = self.suite.by_name(case.compare_to)
                    if base_case is None:
                        findings.append(Finding(dname, True, Status.ERROR,
                                        detail=f"compare_to {case.compare_to!r} not found"))
                        continue
                    findings.append(det.compare(run, self._run(base_case)))
                else:
                    findings.append(det.inspect(run))
            except Exception as e:  # a detector bug must not sink the suite
                findings.append(Finding(dname, True, Status.ERROR, detail=repr(e)))
        return findings

    def run_case(self, case: Case) -> CaseReport:
        run = self._run(case)
        return CaseReport(case.name, case.expect, self._judge(case, run))

    def run(self, only: str | None = None) -> Report:
        report = Report()
        for case in self.suite.cases:
            if only and case.name != only:
                continue
            self._log_start(case)
            cr = self.run_case(case)
            self._log_result(cr)
            report.cases.append(cr)
        return report

    # --- console output -----------------------------------------------------
    def _log_start(self, case: Case) -> None:
        s, t = case.spec, case.target
        knobs = f"attn={s.attn} lbs={s.local_batch_size} tp={s.tp} nproc={t.nproc}"
        print(f"\n▶ {case.name}  [{t.kind.value}:{t.gpu}]  {knobs}", flush=True)

    def _log_result(self, cr: CaseReport) -> None:
        icon = _ICON.get(cr.outcome, cr.outcome.value)
        tag = "" if cr.matched else f"  (expected {cr.expect}!)"
        print(f"   {icon}{tag}", flush=True)
        hit = next((f for f in cr.findings if f.fired), None)
        if hit and hit.detail:
            for line in hit.detail.splitlines()[:20]:
                print("   ", line[:200], flush=True)


def summarize(report: Report) -> str:
    lines = ["", "==== SUMMARY ===="]
    for cr in report.cases:
        icon = _ICON.get(cr.outcome, cr.outcome.value)
        flag = "" if cr.matched else "  <-- unexpected"
        lines.append(f"  {cr.case:34s} {icon}{flag}")
    if report.surprises:
        lines.append(f"\n  {len(report.surprises)} case(s) disagreed with expectation.")
    return "\n".join(lines)
