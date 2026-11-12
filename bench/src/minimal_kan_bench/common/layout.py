"""Config-driven cell layouts of suites whose design is a fixed list of combinations (AR-1, AR-2).

Some tasks (``ode``, ``shape-recovery``, ...) enumerate their cells from the stored protocol (``task_params.part``
and the design tables of the suite), not from the product methods x targets.  ``select_cells`` keeps the
protocol cells whose method and target are listed in ``config.methods`` / ``config.targets`` -- so the config
declares what runs and trimming it trims the jobs -- and refuses a config that names a method or target with no
cell in the protocol (it would otherwise be silently ignored).

``config_seeds`` reads a seed list from the config (``seeds.init`` or ``seeds.data``) with a clear error if it
is missing; suites use it instead of seed constants in code.
"""
from __future__ import annotations

from typing import Iterable, List, Sequence

from ..config import ConfigError, ExperimentConfig

__all__ = ["select_cells", "config_seeds"]


def select_cells(config: ExperimentConfig, cells: Iterable, what: str = "") -> List:
    """Cells of the protocol restricted to the methods (config label) and targets declared in ``config``."""
    cells = list(cells)
    methods = [m.key for m in config.methods]
    targets = list(config.targets)
    out = [c for c in cells if c.method in set(methods) and c.target in set(targets)]
    have_m, have_t = {c.method for c in cells}, {c.target for c in cells}
    bad_m = [m for m in methods if m not in have_m]
    bad_t = [t for t in targets if t not in have_t]
    if bad_m or bad_t:
        where = f"{config.name}{' (' + what + ')' if what else ''}"
        raise ConfigError(
            f"{where}: config.yaml lists items that the task layout does not run -- methods {bad_m}, targets "
            f"{bad_t}; the layout runs methods {sorted(have_m)} and targets {sorted(have_t)}")
    return out


def config_seeds(config: ExperimentConfig, kind: str = "init") -> Sequence[int]:
    seeds = list(getattr(config.seeds, kind, None) or [])
    if not seeds:
        raise ConfigError(f"{config.name}: seeds.{kind} must list at least one seed")
    return [int(s) for s in seeds]


def filter_seeds(config: ExperimentConfig, jobs: Iterable, deterministic: Sequence[int] = (0,)) -> List:
    """Jobs (cell, seed) of a stored protocol restricted to the seeds of ``config.seeds.init`` (AR-2).

    Protocols whose seed sets differ between parts (e.g. seeds 1-10 for the main runs, 1-3 for a doubling
    part) keep their per-part structure in code; the config decides which seeds run: a job whose seed is not
    in ``seeds.init`` is dropped.  Jobs with a ``deterministic`` seed (0 = one-shot job, no init seed) always
    run.  A seed listed in the config that no job of the protocol uses is a ConfigError (it would otherwise
    be silently ignored)."""
    jobs = list(jobs)
    want = [int(s) for s in config_seeds(config, "init")]
    have = {int(s) for _, s in jobs}
    extra = [s for s in want if s not in have and s not in deterministic]
    if extra:
        raise ConfigError(f"{config.name}: seeds.init lists seeds {extra} that the stored protocol does not run "
                          f"(protocol seeds: {sorted(have - set(deterministic))})")
    keep = set(want) | set(deterministic)
    return [(c, s) for c, s in jobs if int(s) in keep]
