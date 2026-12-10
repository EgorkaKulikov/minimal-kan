"""AR-1 / AR-2: config.yaml declares what runs.

AR-1: for the layout tasks (ode, shape-recovery) the methods / targets of config.yaml equal those of the cells
actually built, and a config naming an item with no cell in the stored design is a ConfigError.
AR-2: the init seeds of config.yaml decide which jobs run -- trimming them trims the jobs.
"""
import copy
from collections import Counter
from pathlib import Path

import pytest
import yaml

from minimal_kan_bench.config import ConfigError, load_config
from minimal_kan_bench.tasks.base import get_task

ROOT = Path(__file__).resolve().parents[2]
LAYOUT = ("ode-closed-form", "ode-boundary-layer", "shape-form-recovery")
SEEDED = {  # experiment -> number of jobs of the stored protocol (published composition)
    "continual-drift": 4337, "edge-training-stability": 261, "ep-et-transfer": 772,
    "forecasting-calendar-edges": 580, "input-derivatives": 1962, "rbf-width-and-damped-harmonic": 121,
    "trained-edge-structure": 371, "trained-edge-structure-rest": 105,
}


def _raw(name):
    return yaml.safe_load((ROOT / "experiments" / name / "config.yaml").read_text(encoding="utf-8"))


def _task(obj, name):
    cfg = load_config(copy.deepcopy(obj))
    cfg.root = str(ROOT / "experiments" / name)
    return get_task(cfg)


@pytest.mark.parametrize("name", LAYOUT)
def test_config_lists_exactly_the_cells_that_run(name):
    cfg = load_config(ROOT / "experiments" / name)
    cells = get_task(cfg).cells()
    assert {c.method for c in cells} == {m.key for m in cfg.methods}
    assert {c.target for c in cells} == set(cfg.targets)


@pytest.mark.parametrize("name", LAYOUT)
def test_unknown_config_item_is_an_error(name):
    obj = _raw(name)
    obj["targets"] = list(obj["targets"]) + ["es1:f1" if name != "ode-boundary-layer" else "es3:a"]
    with pytest.raises(ConfigError, match="does not run"):
        _task(obj, name).cells()


def test_trimming_targets_trims_the_cells():
    obj = _raw("ode-closed-form")
    full = len(_task(obj, "ode-closed-form").cells())
    obj["targets"] = ["es3:b"]
    cells = _task(obj, "ode-closed-form").cells()
    assert 0 < len(cells) < full and {c.target for c in cells} == {"es3:b"}


@pytest.mark.parametrize("name", sorted(SEEDED))
def test_init_seeds_from_config_drive_the_jobs(name):
    obj = _raw(name)
    jobs = list(_task(obj, name).jobs())
    assert len(jobs) == SEEDED[name]
    first = min(int(s) for _, s in jobs if int(s) != 0)
    obj["seeds"]["init"] = [first]
    trimmed = list(_task(obj, name).jobs())
    assert 0 < len(trimmed) < len(jobs)
    assert {int(s) for _, s in trimmed} <= {0, first}


def test_shape_recovery_data_seeds_from_config():
    obj = _raw("shape-form-recovery")
    n = Counter(c.method for c, _ in _task(obj, "shape-form-recovery").jobs())
    obj["seeds"]["data"] = [1, 2]
    m = Counter(c.method for c, _ in _task(obj, "shape-form-recovery").jobs())
    assert m["shape:recover"] * 5 == n["shape:recover"] * 2
    assert m["shape:regimes"] == n["shape:regimes"]


def test_seed_not_in_protocol_is_an_error():
    obj = _raw("edge-training-stability")
    obj["seeds"]["init"] = [1, 99]
    with pytest.raises(ConfigError, match="99"):
        list(_task(obj, "edge-training-stability").jobs())
