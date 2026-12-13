"""Task interface."""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Tuple

from ..config import ConfigError, ExperimentConfig, MethodSpec

__all__ = ["Cell", "Task", "get_task"]


@dataclass(frozen=True)
class Cell:
    """One cell of the design: a method (by config label) on a target, plus extra factors."""
    method: str
    target: str
    factors: Tuple[Tuple[str, Any], ...] = field(default_factory=tuple)

    @property
    def key(self) -> str:
        extra = ",".join(f"{k}={v}" for k, v in self.factors)
        return f"{self.method}|{self.target}" + (f"|{extra}" if extra else "")

    def to_dict(self) -> Dict[str, Any]:
        return {"method": self.method, "target": self.target, **dict(self.factors)}


class Task:
    """Base class: ``cells()`` enumerates the design, ``run_cell(cell, seed)`` runs one job.

    Subclasses are registered as tasks: ``@register("task", "<name>")``.  ``run_cell`` must be a
    pure function of (config, cell, seed) and return a JSON-serialisable dict with a
    ``metrics`` mapping; the runner adds the bookkeeping fields.

    *Sequential* tasks (a job is a sweep over ordered steps, e.g. a parameter grid with a stop rule)
    return the step list from ``steps(cell)`` and implement ``run_step(cell, seed, step)`` and
    ``stop(cell, seed, history)``; the runner then writes one record per step (field ``step``), resumes
    a sweep at its next step and stops it when ``stop`` holds.  Every step is a pure function of
    (config, cell, seed, step) and its resolved prerequisite, if any.
    """
    name = "base"
    machine_dependent = False  # Include the measurement environment in live execution identity.
    allows_parallel = True    # Allow separate workers to execute jobs concurrently.
    needs_budget = True       # the config must have 'budget' (tasks that train by gradient steps)
    resample_ignore: Tuple[str, ...] = ()   # extra keys (regex) not compared by ``mkbench resample``

    def __init__(self, config: ExperimentConfig) -> None:
        self.config = config

    def method_spec(self, key: Optional[str] = None, **params: Any) -> MethodSpec:
        """The config method with label ``key`` (or, without a key, the first whose params contain
        ``params``); ConfigError naming 'methods' if there is none (instead of a bare StopIteration)."""
        for m in self.config.methods:
            if (key is None or m.key == key) and all(m.params.get(k) == v for k, v in params.items()):
                return m
        want = ", ".join([f"label {key!r}"] * (key is not None) + [f"{k}={v!r}" for k, v in params.items()])
        raise ConfigError(f"methods: task {self.config.task!r} needs a method with {want}; "
                          f"config has {[m.key for m in self.config.methods]}")

    def factors(self) -> List[Tuple[str, List[Any]]]:
        """Extra design factors beyond method x target (e.g. grid size); default none."""
        return []

    def cells(self) -> List[Cell]:
        fac = self.factors()
        names = [k for k, _ in fac]
        out: List[Cell] = []
        for m in self.config.methods:
            for t in self.config.targets:
                for combo in itertools.product(*[v for _, v in fac]) if fac else [()]:
                    out.append(Cell(m.key, t, tuple(zip(names, combo))))
        return out

    def jobs(self) -> Iterator[Tuple[Cell, int]]:
        for c in self.cells():
            for s in self.config.seeds.init:
                yield c, s

    def archived_resample_jobs(self) -> Iterator[Tuple[Cell, int]]:
        """Reproducible archived jobs excluded from the live run queue."""
        return iter(())

    def comparable_resample(self, stored: dict, fresh: dict) -> dict:
        """Adapt a fresh result to its archived comparison schema, if needed."""
        return fresh

    def run_cell(self, cell: Cell, seed: int) -> Dict[str, Any]:
        raise NotImplementedError

    # -- sequential tasks -----------------------------------------------------------------------
    def steps(self, cell: Cell) -> Optional[List[Any]]:
        """Ordered steps of a sweep job, or None for a one-shot job (default)."""
        return None

    def run_step(self, cell: Cell, seed: int, step: Any) -> Dict[str, Any]:
        raise NotImplementedError

    def stop(self, cell: Cell, seed: int, history: List[Dict[str, Any]]) -> bool:
        """Whether a sweep stops after the computed steps ``history`` (records, in step order)."""
        return False

    def execution_blocker(self, cell: Cell) -> str | None:
        """Why this planned cell can only be read from the archive, if applicable."""
        return None

    def input_paths(self, cell: Cell) -> tuple[str, ...]:
        """Files or glob patterns read by execution, not analysis or output paths."""
        return ()

    def prerequisite(self, cell: Cell) -> tuple[str, int, int] | None:
        """Identity (cell key, seed, step) of the independent sweep this cell needs."""
        return None

    def input_value(self, cell: Cell, prerequisite: dict | None = None) -> Any:
        """Consume a resolved prerequisite record, or explicit archived input if outside the plan."""
        return None

    def run_step_with_input(self, cell: Cell, seed: int, step: Any, input_value: Any) -> Dict[str, Any]:
        """Run a step with the same input value that was used in its execution fingerprint."""
        return self.run_step(cell, seed, step)

    def stored_records(self) -> List[Dict[str, Any]]:
        """Records of earlier runs kept outside results/raw (e.g. a former format), for verification."""
        return []

    def resample_summary(self, pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]]) -> Dict[str, Any]:
        """Task-specific summary of (stored, fresh) record pairs of ``mkbench resample``."""
        return {}


def get_task(config: ExperimentConfig) -> Task:
    from ..registry import get
    return get("task", config.task)(config)
