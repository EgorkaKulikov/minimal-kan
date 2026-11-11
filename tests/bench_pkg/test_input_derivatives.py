"""Migration of T-ML-6 to the bench (experiments/input-derivatives, suite synthetic_tml, protocol tml6).

* the config is valid, carries the alias and stops on TRAINING data (the code of the published run);
* the job plan of the task ``synthetic-jobs`` equals the stored jobs (1680 + 280 training jobs + part S + LSQ);
* ``mkbench analyse`` on the stored raw rows reproduces the stored analysis JSON exactly and the tables
  ``tab_tml6_H6b.tex`` / ``tab_tml6_H6c.tex`` byte for byte after the one-line ``% GENERATED`` header;
  the supp summary table equals the former ``raw/supp-summary.md`` row by row;
* a small resample (cheap Chebyshev / cubic-B jobs) reproduces the stored rows within rel 1e-6;
* the derivative paths of the library (KANLayer.derivative, dbasis_dshape) agree with autograd / mpmath.
"""
import json
import os
import warnings

import pytest
import torch

from minimal_kan_bench import load_config
from minimal_kan_bench.cli import main as mkbench
from minimal_kan_bench.compare import DEFAULT_IGNORE, compare_json, compare_records
from minimal_kan_bench.tasks.base import get_task

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EXP = os.path.join(ROOT, "experiments", "input-derivatives")
OLD = os.path.join(ROOT, "experiments", "paper-ml", "T-ML-6")
RAW = os.path.join(OLD, "raw", "full.jsonl")
CHEAP = ("full:f_EP|cheb|10|3", "full:runge|cubicB|5|4")

pytestmark = pytest.mark.skipif(not os.path.isfile(RAW), reason="stored T-ML-6 raw rows not present")


@pytest.fixture(scope="module")
def task():
    return get_task(load_config(EXP))


def test_config_valid_alias_and_train_stop():
    cfg = load_config(EXP)
    assert cfg.name == "input-derivatives" and "T-ML-6" in cfg.aliases
    assert cfg.task == "synthetic-jobs" and cfg.task_params["protocol"] == "tml6"
    assert cfg.stop.metric == "train" and not cfg.stop.legacy_stop_on_test
    assert not cfg.task_params.get("legacy_stop_on_test")


def test_plan_equals_stored_jobs(task):
    stored = task.stored_records()
    assert len(stored) == len(task.cells()) == 1962
    by = {task.cell_of(n).key: n for n in task.nodes()}
    assert all(by[r["cell"]]["job"] == r["node"]["job"] for r in stored)


def test_mkbench_analyse_reproduces_published(tmp_path):
    from minimal_kan_bench import cli
    res = json.loads(json.dumps(cli._analyse_to(EXP, str(tmp_path)), default=float))
    assert res["kind"] == "tml6"
    stored = json.load(open(os.path.join(OLD, "raw", "analysis.json")))
    assert compare_json(stored, res["analysis"], rtol=0.0) == []
    for t in ("tab_tml6_H6b.tex", "tab_tml6_H6c.tex"):
        new = open(tmp_path / "tables" / t).read().split("\n", 1)
        old = open(os.path.join(OLD, "tables", t)).read().split("\n", 1)
        assert new[0].startswith("% GENERATED") and new[1] == old[1]
    rows = [ln for ln in open(tmp_path / "tables" / "supp-summary.md").read().splitlines() if ln.startswith("| ")]
    kept = [ln for ln in open(os.path.join(OLD, "raw", "supp-summary.md")).read().splitlines()
            if ln.startswith("| ")]
    assert rows == kept and len(rows) == 54
    assert mkbench(["verify", EXP]) == 0


def test_resample_cheap_jobs(task):
    warnings.simplefilter("ignore")
    stored = {r["cell"]: r for r in task.stored_records()}
    fresh = []
    for c in task.cells():
        if c.key.split("job=", 1)[1] in CHEAP:
            out = task.run_step(c, stored[c.key]["seed"], 0)
            rec = dict(stored[c.key])
            rec.update(node=out["node"], metrics=out["metrics"])
            fresh.append(rec)
    assert len(fresh) == len(CHEAP)
    rep = compare_records(list(stored.values()), fresh, rtol=1e-6, fields=("node", "metrics"),
                          ignore=DEFAULT_IGNORE + tuple(task.resample_ignore))
    assert rep["compared"] == len(CHEAP) and rep["diffs"] == [], rep["diffs"][:5]


def test_derivative_paths():
    """KANLayer.derivative (explicit basis derivative) = autograd of the edge; dbasis_dshape = mpmath reference."""
    from minimal_kan_bench.suites.synthetic_tml import model_for, tml6
    m = model_for("ET", [1, 1], 10)
    m.reset_parameters(torch.Generator().manual_seed(1))
    t = torch.linspace(-0.99, 0.99, 101, dtype=torch.float64)
    tt = t.clone().requires_grad_(True)
    (g,) = torch.autograd.grad(m.layers[0].edge_functions(tt)[:, 0, 0].sum(), tt)
    assert torch.allclose(tml6.edge_deriv(m, "ET", t), g, rtol=0, atol=1e-12)
    from minimal_kan.fit import dbasis_dshape
    B = tml6._basis("EP", 5, {"l1": -3.0, "l2": -1.0}, trainable=True)
    x = float(tml6._points(5)[37])
    D = dbasis_dshape(B, torch.tensor([x], dtype=torch.float64), "l1", 1)[0]
    k, w = tml6.mp_ref_ds("EP", {"l1": -3.0, "l2": -1.0}, "l1", 5, x, 1)
    ref = torch.zeros(7, dtype=torch.float64)
    ref[k:k + 3] = torch.tensor(w, dtype=torch.float64)
    assert float((D - ref).abs().max()) <= 1e-10 * float(ref.abs().max())
