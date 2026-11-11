"""Task types that are interfaces only until their experiments move (phase 3)."""
from __future__ import annotations

from typing import Any, Dict

from ..registry import REGISTRY, register
from .base import Cell, Task


def _stub(name: str, doc: str):
    if REGISTRY.has("task", name):      # implemented by a suite (minimal_kan_bench.suites)
        return REGISTRY.get("task", name)

    class _Stub(Task):
        __doc__ = doc

        def run_cell(self, cell: Cell, seed: int) -> Dict[str, Any]:
            raise NotImplementedError(f"task {name!r} is an interface only; it is implemented when "
                                      "its experiments move to the bench (phase 3)")
    _Stub.name = name
    _Stub.__name__ = f"{name.capitalize()}Task"
    register("task", name, doc=doc + " [interface only]")(_Stub)
    return _Stub


ForecastingTask = _stub("forecasting", "Time-series forecasting (TSLib datasets, rolling windows)")
OdeTask = _stub("ode", "ODE / layer solve with minimal-spline collocation")
TimingTask = _stub("timing", "Wall time per step / time to accuracy (machine-dependent metrics)")
ContinualTask = _stub("continual", "Continual learning: sequential tasks, forgetting (BWT)")
