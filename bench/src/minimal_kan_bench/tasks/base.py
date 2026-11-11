"""Task interface."""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Tuple

from ..config import ExperimentConfig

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
    """
    name = "base"

    def __init__(self, config: ExperimentConfig) -> None:
        self.config = config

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

    def run_cell(self, cell: Cell, seed: int) -> Dict[str, Any]:
        raise NotImplementedError


def get_task(config: ExperimentConfig) -> Task:
    from ..registry import get
    return get("task", config.task)(config)
