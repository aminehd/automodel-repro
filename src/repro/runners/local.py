"""Local runner: launch against a checkout on this box.

Resolves the repo in order: ``$REPRO_REPOS/<repo>``, ``./external/<repo>`` (the
umbrella layout), ``./<repo>``. Good for single-GPU cases; multi-GPU/large ones
want the modal runner.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from ..command import build
from ..registry import runner
from ..spec import ImageEnv, Spec, Target
from .base import Runner


def _resolve(repo: str) -> Path | None:
    roots = []
    if os.environ.get("REPRO_REPOS"):
        roots.append(Path(os.environ["REPRO_REPOS"]))
    roots += [Path.cwd() / "external", Path.cwd()]
    for root in roots:
        p = root / repo
        if (p / ".git").exists() or p.is_dir():
            return p
    return None


@runner("local")
class LocalRunner(Runner):
    def launch(self, spec: Spec, target: Target, image: ImageEnv) -> tuple[str, int]:
        repo = _resolve(spec.repo)
        if repo is None:
            return (f"[local] repo {spec.repo!r} not found "
                    f"(set REPRO_REPOS or clone into ./external/{spec.repo})", 1)
        env = {**os.environ,
               "TOKENIZERS_PARALLELISM": "false",
               "PYTORCH_ALLOC_CONF": "expandable_segments:True"}
        p = subprocess.run(build(spec, target), cwd=repo,
                           capture_output=True, text=True, env=env)
        return p.stdout + "\n" + p.stderr, p.returncode
