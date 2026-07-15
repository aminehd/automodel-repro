"""automodel-repro — config-driven reproduction of upstream training bugs."""

from . import loader, registry  # noqa: F401
from .engine import Engine, summarize  # noqa: F401
from .spec import Case, Spec, Suite, Target  # noqa: F401

__version__ = "0.1.0"
