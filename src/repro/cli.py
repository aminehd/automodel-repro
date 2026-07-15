"""automodel-repro CLI.

    repro run   configs/gemma4_sdpa_nan.toml            # run every case
    repro run   configs/gemma4_sdpa_nan.toml --only gemma4_2b_sdpa_dp2
    repro run   configs/gemma4_sdpa_nan.toml --target local
    repro list  configs/gemma4_sdpa_nan.toml            # show the matrix
    repro detectors                                     # what's registered
    repro runners

Thin by design: parse args, load the TOML, hand off to the Engine. Detectors and
runners self-register via decorators; ``--plugin mod`` pulls in extra ones.
"""

from __future__ import annotations

import argparse
import dataclasses

from . import loader, registry
from .engine import Engine, summarize
from .spec import TargetKind


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="repro",
                                description="Config-driven reproduction of upstream training bugs.")
    p.add_argument("--plugin", action="append", default=[], metavar="MODULE",
                   help="extra module to import for custom detectors/runners")
    sub = p.add_subparsers(dest="cmd", required=True)

    rp = sub.add_parser("run", help="run the cases in a config")
    rp.add_argument("config")
    rp.add_argument("--only", help="run just this case")
    rp.add_argument("--target", help="override target for all cases (local|modal)")

    lp = sub.add_parser("list", help="print the case matrix without running")
    lp.add_argument("config")

    sub.add_parser("detectors", help="list registered detectors")
    sub.add_parser("runners", help="list registered runners")

    args = p.parse_args(argv)
    registry.load_builtins()
    registry.load_plugins(args.plugin)

    if args.cmd == "detectors":
        print("\n".join(registry.detector_names())); return
    if args.cmd == "runners":
        print("\n".join(registry.runner_names())); return

    suite = loader.load(args.config)

    if args.cmd == "list":
        for c in suite.cases:
            print(f"  {c.name:34s} {c.target.kind.value}:{c.target.gpu:12s} "
                  f"attn={c.spec.attn} lbs={c.spec.local_batch_size} "
                  f"tp={c.spec.tp} nproc={c.target.nproc} "
                  f"detect={','.join(c.detect)} expect={c.expect}")
        return

    if args.target:
        kind = TargetKind(args.target)
        suite.cases = [dataclasses.replace(c, target=dataclasses.replace(c.target, kind=kind))
                       for c in suite.cases]

    report = Engine(suite).run(only=args.only)
    print(summarize(report))


if __name__ == "__main__":
    main()
