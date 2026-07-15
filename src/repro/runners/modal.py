"""Modal runner: submit a spec to a Modal GPU (any type/count).

Modal fixes the GPU in the ``@function`` decorator at import, so we pass it plus
the built command and image spec as env vars and shell ``modal run`` on the
generic app. We capture that stdout and hand it to the detectors unchanged.
"""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
from pathlib import Path

from ..command import build
from ..registry import runner
from ..spec import ImageEnv, Spec, Target
from .base import Runner

_APP = Path(__file__).with_name("_modal_app.py")


@runner("modal")
class ModalRunner(Runner):
    def launch(self, spec: Spec, target: Target, image: ImageEnv) -> tuple[str, int]:
        env = {
            **os.environ,
            "REPRO_GPU": target.gpu,
            "REPRO_IMAGE": json.dumps(dataclasses.asdict(image)),
            "REPRO_CASE": json.dumps({"name": spec.config,
                                      "cmd": build(spec, target)}),
        }
        p = subprocess.run(["modal", "run", str(_APP)],
                           capture_output=True, text=True, env=env)
        out = p.stdout + "\n" + p.stderr
        rc = p.returncode
        for line in out.splitlines():
            if line.startswith("REPRO_RESULT_RC:"):
                rc = int(line.split(":", 1)[1] or rc)
        return out, rc
