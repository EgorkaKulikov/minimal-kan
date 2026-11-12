"""Task types.  A task turns a config into cells and runs one (cell, seed) job.

Generic task types of the core: ``regression`` and ``lsq-sweep``.  The other task types (``forecasting``,
``ode``, ``timing``, ``continual``, ...) are registered by the suites (``minimal_kan_bench.suites``).
"""
from __future__ import annotations

from .base import Cell, Task, get_task  # noqa: F401
from . import lsq_sweep, regression  # noqa: F401  (register the task types)

__all__ = ["Cell", "Task", "get_task"]
