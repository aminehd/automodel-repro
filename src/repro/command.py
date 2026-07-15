"""Turn a :class:`Spec` + :class:`Target` into a launch argv.

Single process → ``python`` (clean child traceback); multi → ``torchrun``.
Only knobs that are set are emitted, so a config stays as terse as the bug needs.
"""

from __future__ import annotations

from .spec import Spec, Target


def build(spec: Spec, target: Target) -> list[str]:
    dp = spec.dp(target)
    argv = [
        spec.recipe,
        "-c", spec.config,
        f"--step_scheduler.max_steps={spec.steps}",
        f"--distributed.tp_size={spec.tp}",
        "--checkpoint.enabled=false",
        "--step_scheduler.val_every_steps=100000",
    ]
    if spec.local_batch_size is not None:
        argv += [f"--step_scheduler.local_batch_size={spec.local_batch_size}",
                 f"--step_scheduler.global_batch_size={spec.local_batch_size * dp}"]
    if spec.attn is not None:
        argv.append(f"--model.attn_implementation={spec.attn}")
    if spec.model is not None:
        argv.append(f"--model.pretrained_model_name_or_path={spec.model}")
    for key, val in spec.overrides.items():
        if isinstance(val, bool):
            val = str(val).lower()
        argv.append(f"--{key}={val}")

    if target.nproc == 1:
        return ["python", *argv]
    return ["torchrun", f"--nproc-per-node={target.nproc}", *argv]
