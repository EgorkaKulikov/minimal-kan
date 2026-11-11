"""Task types.  A task turns a config into cells and runs one (cell, seed) job.

``regression`` is implemented; ``forecasting``, ``ode``, ``timing`` and ``continual`` are
interfaces to be filled when the corresponding experiments move (phase 3).
"""
from __future__ import annotations

from .base import Cell, Task, get_task  # noqa: F401
from . import regression, stubs  # noqa: F401  (register the task types)

__all__ = ["Cell", "Task", "get_task"]
