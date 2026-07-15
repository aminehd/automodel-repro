"""Decorator-based plugin registry for runners and detectors.

Register with a decorator, resolve by the name a config asks for:

    @detector("nan")
    class NanDetector(Detector): ...

    get_detector("nan")            # -> NanDetector instance

New capability = a new decorated class, in-tree under ``detectors``/``runners`` or
dropped into ``plugins`` (or any module named in a config's ``plugins = [...]``).
No registry edits, no if/else ladders.
"""

from __future__ import annotations

import importlib
import pkgutil
from typing import Callable, TypeVar

_RUNNERS: dict[str, type] = {}
_DETECTORS: dict[str, type] = {}

T = TypeVar("T")


def runner(name: str) -> Callable[[type[T]], type[T]]:
    def deco(cls: type[T]) -> type[T]:
        cls.name = name          # type: ignore[attr-defined]
        _RUNNERS[name] = cls
        return cls
    return deco


def detector(name: str) -> Callable[[type[T]], type[T]]:
    def deco(cls: type[T]) -> type[T]:
        cls.name = name          # type: ignore[attr-defined]
        _DETECTORS[name] = cls
        return cls
    return deco


def get_runner(name: str):
    if name not in _RUNNERS:
        raise KeyError(f"unknown runner {name!r}; registered: {runner_names()}")
    return _RUNNERS[name]()


def get_detector(name: str):
    if name not in _DETECTORS:
        raise KeyError(f"unknown detector {name!r}; registered: {detector_names()}")
    return _DETECTORS[name]()


def runner_names() -> list[str]:
    return sorted(_RUNNERS)


def detector_names() -> list[str]:
    return sorted(_DETECTORS)


def load_builtins() -> None:
    """Import in-tree runner/detector packages so their decorators fire."""
    from . import detectors, runners  # noqa: F401
    for pkg in (detectors, runners):
        for mod in pkgutil.iter_modules(pkg.__path__):
            if mod.name.startswith("_") or mod.name == "base":
                continue          # helpers (e.g. _modal_app) aren't registrable
            importlib.import_module(f"{pkg.__name__}.{mod.name}")


def load_plugins(modules: list[str] | None = None) -> None:
    """Import ``repro.plugins.*`` and any extra modules named in a config."""
    from . import plugins
    for mod in pkgutil.iter_modules(plugins.__path__):
        importlib.import_module(f"{plugins.__name__}.{mod.name}")
    for name in modules or []:
        importlib.import_module(name)
