"""Typed description of *what to run* and *where*.

A reproduction is data first, code second. These frozen dataclasses are the whole
vocabulary: a :class:`Case` binds a :class:`Spec` (which recipe + knobs) to a
:class:`Target` (which machine) plus the detectors that judge it. A :class:`Suite`
is a config file's worth of cases sharing defaults.

Nothing here knows how to launch or inspect anything — that lives in ``runners``
and ``detectors``, resolved by name through the registry. Adding a knob is adding
a field here; adding a new *kind* of check is dropping a detector plugin.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field, replace
from typing import Any


class TargetKind(str, enum.Enum):
    LOCAL = "local"
    MODAL = "modal"


@dataclass(frozen=True)
class Target:
    """Where a spec runs. ``nproc`` GPUs; ``dp = nproc // tp`` is derived by Spec."""

    kind: TargetKind = TargetKind.MODAL
    gpu: str = "A100-80GB"          # modal gpu spec, e.g. "A100-80GB:4", "H100"
    nproc: int = 1                  # processes / local ranks

    @staticmethod
    def coerce(value: Any) -> "Target":
        if isinstance(value, Target):
            return value
        if isinstance(value, str):
            return Target(kind=TargetKind(value))
        return Target(**{**value, "kind": TargetKind(value.get("kind", "modal"))})


@dataclass(frozen=True)
class Spec:
    """One recipe launch. ``overrides`` are dotted recipe keys passed verbatim,
    so the framework never has to know every recipe flag — the config does."""

    config: str                                   # recipe yaml path inside the repo
    repo: str = "Automodel"
    recipe: str = "nemo_automodel/recipes/vlm/finetune.py"
    steps: int = 60
    # first-class knobs (the ones repros toggle constantly)
    attn: str | None = None                       # attn_implementation
    model: str | None = None
    local_batch_size: int | None = None
    tp: int = 1                                   # tensor-parallel size
    overrides: dict[str, Any] = field(default_factory=dict)

    def dp(self, target: "Target") -> int:
        return max(1, target.nproc // max(1, self.tp))


@dataclass(frozen=True)
class Case:
    """A named run + what we expect + which detectors judge it.

    ``expect`` is the hypothesis (a detector name that *should* fire, or ``clean``).
    ``compare_to`` names another case whose run is fed to comparative detectors
    (parity/regression)."""

    name: str
    spec: Spec
    target: Target = field(default_factory=Target)
    detect: tuple[str, ...] = ("nan", "crash", "oom")
    expect: str = "clean"
    compare_to: str | None = None

    def with_target(self, **kw: Any) -> "Case":
        return replace(self, target=replace(self.target, **kw))


@dataclass(frozen=True)
class ImageEnv:
    """How the modal runner builds its container (per suite)."""

    repo_url: str = "https://github.com/NVIDIA-NeMo/Automodel.git"
    ref: str | None = None
    python: str = "3.12"
    torch: str = "torch==2.10.0"
    pip: tuple[str, ...] = (
        "torchvision==0.25.0", "datasets", "pillow", "accelerate",
        "safetensors", "sentencepiece", "omegaconf", "qwen-vl-utils",
    )
    secret: str | None = "huggingface"
    hf_volume: str | None = "hf-cache"
    timeout_min: int = 60


@dataclass
class Suite:
    cases: list[Case]
    image: ImageEnv
    source: str = "<memory>"

    def by_name(self, name: str) -> Case | None:
        return next((c for c in self.cases if c.name == name), None)
