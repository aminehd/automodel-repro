"""Load a TOML config into a typed :class:`Suite`.

``[defaults]`` is merged into every ``[[case]]``; keys are routed to the Spec,
the Target, or the Case by name. One file = one issue's repro matrix.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib

from .spec import Case, ImageEnv, Spec, Suite, Target

_SPEC_KEYS = {"config", "repo", "recipe", "steps", "attn", "model",
              "local_batch_size", "tp", "overrides"}
_TARGET_KEYS = {"target", "gpu", "nproc"}
_CASE_KEYS = {"name", "detect", "expect", "compare_to"}


def _target(merged: dict[str, Any]) -> Target:
    kw: dict[str, Any] = {}
    if "target" in merged:
        kw["kind"] = merged["target"]
    if "gpu" in merged:
        kw["gpu"] = merged["gpu"]
    if "nproc" in merged:
        kw["nproc"] = merged["nproc"]
    return Target.coerce(kw or "modal")


def _case(merged: dict[str, Any]) -> Case:
    spec = Spec(**{k: v for k, v in merged.items() if k in _SPEC_KEYS})
    detect = merged.get("detect", ("nan", "crash", "oom"))
    return Case(
        name=merged["name"],
        spec=spec,
        target=_target(merged),
        detect=tuple(detect),
        expect=merged.get("expect", "clean"),
        compare_to=merged.get("compare_to"),
    )


def loads(text: str, source: str = "<memory>") -> Suite:
    data = tomllib.loads(text)
    defaults = data.get("defaults", {})
    unknown = (set(defaults) | {k for c in data.get("case", []) for k in c}) - (
        _SPEC_KEYS | _TARGET_KEYS | _CASE_KEYS)
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    cases = [_case({**defaults, **entry}) for entry in data.get("case", [])]
    image = ImageEnv(**data.get("image", {}))
    return Suite(cases=cases, image=image, source=source)


def load(path: str | Path) -> Suite:
    p = Path(path)
    return loads(p.read_text(), source=str(p))
