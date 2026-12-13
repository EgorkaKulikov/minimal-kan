"""The current experiment design, shared by execution and record checking."""
from __future__ import annotations

import hashlib
import json
from functools import cached_property
from typing import TYPE_CHECKING

from .config import ConfigError, ExperimentConfig

if TYPE_CHECKING:
    from .tasks.base import Cell, Task


def job_hash(cfg: ExperimentConfig, cell: Cell) -> str:
    """sha1 (12 hex digits) of the part of the config that defines the jobs of ``cell``.

    Covers the cell's method spec (name, params, label), target and factors, the task and its
    task_params, the data seeds, non-factored mini-batch seeds, budget, stop rule and metrics.
    Not covered: the init seed (part of
    the key), the experiment name, aliases, description and output directory.
    """
    d = cfg.to_dict()
    spec = next((m for m in d["methods"] if (m.get("label") or m["name"]) == cell.method), None)
    payload = {"method": spec, "target": cell.target, "factors": [list(f) for f in cell.factors],
               "task": d["task"], "task_params": d["task_params"], "data_seeds": d["seeds"]["data"],
               "budget": d["budget"], "stop": d["stop"], "metrics": d["metrics"]}
    # A singleton batch seed is not a cell factor, but it still changes the
    # mini-batch trajectory. Include the implicit (init-seed) case as None so
    # older ambiguous hashes cannot be reused when switching between the two.
    if cfg.budget and cfg.budget.batch_size and "batch_seed" not in dict(cell.factors):
        payload["batch_seeds"] = d["seeds"]["batch"]
    blob = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:12]


def resolve_records(plan, raw, *, archived=(), accept=None):
    """Filter before deduplication; a successful record takes precedence over an error."""
    from .compare import record_key

    merged = {}
    stale = 0
    for r in archived:
        key = record_key(r)
        if accept is None or accept(key, r):
            merged[key] = r
    for r in raw:
        key = record_key(r)
        recorded_hash = r.get("job_hash")
        if recorded_hash and plan.matching_cell(key[:2], recorded_hash) is None:
            stale += 1
            continue
        if accept is not None and not accept(key, r):
            continue
        if r.get("status") == "ok" or merged.get(key, {}).get("status") != "ok":
            merged[key] = r
    return merged, stale


def _incomplete(cfg: ExperimentConfig, error: Exception) -> ConfigError:
    return ConfigError(f"config: incomplete for task {cfg.task!r}: the design cannot be built "
                       f"({type(error).__name__}: {error}); check 'methods' and 'task_params'")


class ExperimentPlan:
    """One configuration's ordered jobs; materialize the design only when needed."""

    def __init__(self, cfg: ExperimentConfig) -> None:
        self.cfg = cfg
        self._hashes: dict[tuple[str, int], str] = {}

    @cached_property
    def task(self) -> Task:
        from .tasks.base import get_task

        return get_task(self.cfg)

    @cached_property
    def sequential(self) -> bool:
        task = self.task
        try:
            first = next(iter(task.cells()), None)
        except (StopIteration, KeyError) as error:
            raise _incomplete(self.cfg, error) from error
        return first is not None and task.steps(first) is not None

    @cached_property
    def jobs(self) -> tuple[tuple[Cell, int], ...]:
        task = self.task
        try:
            return tuple(task.jobs())
        except ConfigError:
            raise
        except (StopIteration, KeyError, RuntimeError) as error:
            if isinstance(error, RuntimeError) and not isinstance(error.__cause__, StopIteration):
                raise
            raise _incomplete(self.cfg, error) from error

    @cached_property
    def _cells(self) -> dict[tuple[str, int], Cell]:
        return {(cell.key, seed): cell for cell, seed in self.jobs}

    @cached_property
    def _archived_resample_cells(self) -> dict[tuple[str, int], Cell]:
        return {(cell.key, seed): cell for cell, seed in self.task.archived_resample_jobs()}

    def matching_cell(self, key: tuple[str, int], record_hash: str | None = None, *,
                      resample: bool = False) -> Cell | None:
        """Return a planned cell, allowing the reproducible archive only for resampling."""
        cell = self._cells.get(key)
        if cell is None and resample:
            cell = self._archived_resample_cells.get(key)
        if cell is not None and record_hash:
            if key not in self._hashes:
                self._hashes[key] = job_hash(self.cfg, cell)
            if record_hash != self._hashes[key]:
                return None
        return cell
