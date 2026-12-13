"""Task type ``timing``: machine-dependent measurements (wall time per epoch, time to a tolerance, build or
evaluation cost) organised as *blocks*.

A block is one kind of measurement of one experiment (E14: ``e14-m1`` time per epoch, ``e14-m2`` time and
epochs to a tolerance, ``e14-m3`` basis build time; T-ML-12c: ``t12c-plan``, ``t12c-time``).  The method name of a
config entry selects the block; every block enumerates its cells, runs one cell as one sequential step 0
and reads the stored records of the former format.  Factor ``run`` names the measurement run: a stored
run (former raw file, ``task_params.runs``) or a new one (path null).  Times are never compared by
``mkbench resample`` (``resample_ignore`` of the blocks); non-time quantities (errors, epochs, number of
coefficients) are.
"""
from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional

from ...provenance import timing_environment
from ...registry import REGISTRY, register
from ...tasks.base import Cell, Task

BLOCKS: Dict[str, "Block"] = {}


class Block:
    """One measurement block; subclasses set ``name`` and implement the three methods."""
    name = ""
    doc = ""
    resample_ignore: tuple = ()

    def cells(self, task: "TimingTask", key: str) -> List[Cell]:
        raise NotImplementedError

    def run_step(self, task: "TimingTask", cell: Cell, seed: int) -> Dict[str, Any]:
        raise NotImplementedError

    def stored(self, task: "TimingTask", key: str, run: str, raw: Any) -> List[tuple]:
        """[(cell, metrics, node)] of a stored run (``raw`` = the parsed former file)."""
        return []


def add_block(block: Block) -> Block:
    BLOCKS[block.name] = block
    register("method", block.name, doc=f"[timing] {block.doc}")(block.name)
    return block


def _replaces_stub(name: str) -> bool:
    """Importing ``tasks.base`` loads ``tasks.stubs`` first, which registers the interface stub of ``name``;
    this suite implements it, so the stub (and only the stub) is replaced."""
    if not REGISTRY.has("task", name):
        return False
    if "[interface only]" not in next(e.doc for e in REGISTRY.entries("task") if e.name == name):
        raise ValueError(f"task {name!r} is already implemented elsewhere")
    return True


@register("task", "timing", doc="Wall time per step / time to accuracy (machine-dependent metrics); "
                                "blocks of suites.timing_e", replace=_replaces_stub("timing"))
class TimingTask(Task):
    name = "timing"
    machine_dependent = True
    allows_parallel = False  # A co-running measurement changes wall-clock conditions.
    needs_budget = False

    @property
    def resample_ignore(self) -> tuple:
        out: tuple = ()
        for m in self.config.methods:
            out += BLOCKS[m.name].resample_ignore
        return out

    def p(self, key: str, default: Any = None) -> Any:
        return self.config.task_params.get(key, default)

    def runs(self) -> Dict[str, Optional[str]]:
        return dict(self.p("runs") or {"new": None})

    def path(self, rel: str) -> str:
        return rel if os.path.isabs(rel) else os.path.normpath(os.path.join(self.config.root or os.getcwd(), rel))

    def block(self, cell: Cell) -> Block:
        return BLOCKS[next(m for m in self.config.methods if m.key == cell.method).name]

    def cells(self) -> List[Cell]:
        out: List[Cell] = []
        for m in self.config.methods:
            out += BLOCKS[m.name].cells(self, m.key)
        return out

    def jobs(self):
        """Only the cells of runs without a stored file are measured by ``mkbench run`` (a stored run is
        never overwritten); ``mkbench resample`` re-runs stored cells and compares the non-time fields."""
        stored = {r for r, rel in self.runs().items() if rel}
        for c in self.cells():
            if dict(c.factors).get("run") not in stored:
                yield c, int(self.config.seeds.init[0])

    def archived_resample_jobs(self):
        stored = {r for r, rel in self.runs().items() if rel}
        for c in self.cells():
            if dict(c.factors).get("run") in stored and self.block(c).name.startswith("e14-"):
                yield c, int(self.config.seeds.init[0])

    def comparable_resample(self, stored: dict, fresh: dict) -> dict:
        method = stored["method_name"]
        if (not method.startswith("e14-") or not self.runs().get(stored["factors"]["run"])
                or fresh["status"] != "ok"):
            return fresh
        out = dict(fresh)
        out.setdefault("node", {})  # archived timing blocks store an empty node
        if method == "e14-m2":
            # The oldest archive predates the LSQ ceiling diagnostics.
            optional = ("ceiling_e0", "best_over_ceiling", "unreachable_at_n")
            out["metrics"] = {k: v for k, v in fresh["metrics"].items()
                              if k not in optional or k in stored["metrics"]}
        return out

    def input_paths(self, cell: Cell) -> tuple[str, ...]:
        if self.block(cell).name in ("t12c-plan", "t12c-time"):
            from ._t12c_blocks import plan_paths

            try:
                return plan_paths(self, dict(cell.factors)["run"])
            except KeyError:
                pass  # The worker reports the incomplete timing input configuration.
        return ()

    def steps(self, cell: Cell) -> List[int]:
        return [0]

    def run_step(self, cell: Cell, seed: int, step: Any) -> Dict[str, Any]:
        environment = timing_environment()
        t0 = time.perf_counter()
        out = self.block(cell).run_step(self, cell, seed)
        out.setdefault("timing", {})["seconds"] = time.perf_counter() - t0
        out["timing_environment"] = environment
        return out

    def stored_records(self) -> List[Dict[str, Any]]:
        import json

        from ...common.jsonl import read_records
        planned = {c.key for c in self.cells()}
        out: List[Dict[str, Any]] = []
        for run, rel in self.runs().items():
            if not rel:
                continue
            if rel.endswith(".jsonl"):                              # .jsonl: list of rows (T-ML-12c)
                if not os.path.isfile(self.path(rel)):
                    raise FileNotFoundError(self.path(rel))
                raw = read_records(self.path(rel))
            else:
                with open(self.path(rel), encoding="utf-8") as fh:
                    raw = json.load(fh)
            for m in self.config.methods:
                for cell, metrics, node in BLOCKS[m.name].stored(self, m.key, run, raw):
                    if cell.key not in planned:
                        continue
                    out.append({"experiment": self.config.name, "cell": cell.key, "factors": dict(cell.factors),
                                "seed": int(self.config.seeds.init[0]), "step": 0, "method": cell.method,
                                "method_name": m.name, "target": cell.target, "status": "ok", "node": node,
                                "metrics": metrics, "timing": {}})
        return out
