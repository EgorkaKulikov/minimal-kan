"""Migration of T-ML-8 to the bench (experiments/ep-et-transfer, suite synthetic_tml).

* the config is valid, carries the alias and the explicit legacy stop on test data;
* the job plan of the task ``synthetic-jobs`` equals the stored jobs (770 training jobs + 2 LSQ parts);
* ``mkbench analyse`` on the stored raw rows reproduces the stored analysis JSON exactly and the published
  table ``tab_tml8.tex`` byte for byte after the one-line ``% GENERATED`` header;
* a small resample (three cheap jobs) reproduces the stored rows within rel 1e-6.
"""
import json
import os
import warnings

import pytest

from minimal_kan_bench import load_config
from minimal_kan_bench.cli import main as mkbench
from minimal_kan_bench.compare import DEFAULT_IGNORE, compare_json, compare_records
from minimal_kan_bench.tasks.base import get_task

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EXP = os.path.join(ROOT, "experiments", "ep-et-transfer")
OLD = os.path.join(ROOT, "experiments", "paper-ml", "T-ML-8")
RAW = os.path.join(OLD, "raw", "full.jsonl")
CHEAP = ("full:K3|f_EP|cheb|20|3|None|EP", "controls:K2|f_EP|cheb|20|5|0.02|EP",
         "controls:CTRL|mixed|cheb|20|3|None|ET")

pytestmark = pytest.mark.skipif(not os.path.isfile(RAW), reason="stored T-ML-8 raw rows not present")


@pytest.fixture(scope="module")
def task():
    return get_task(load_config(EXP))


def test_config_valid_alias_and_legacy_stop():
    cfg = load_config(EXP)
    assert cfg.name == "ep-et-transfer" and "T-ML-8" in cfg.aliases
    assert cfg.task == "synthetic-jobs" and cfg.task_params["protocol"] == "tml8"
    assert cfg.stop.metric == "test" and cfg.stop.legacy_stop_on_test
    assert cfg.task_params["legacy_stop_on_test"] is True


def test_plan_equals_stored_jobs(task):
    stored = task.stored_records()
    assert len(stored) == len(task.cells()) == 772
    by = {task.cell_of(n).key: n for n in task.nodes()}
    assert all(by[r["cell"]]["job"] == r["node"]["job"] for r in stored)


def test_mkbench_analyse_reproduces_published(tmp_path):
    from minimal_kan_bench import cli
    res = json.loads(json.dumps(cli._analyse_to(EXP, str(tmp_path)), default=float))
    assert res["kind"] == "tml8"
    stored = json.load(open(os.path.join(OLD, "raw", "analysis.json")))
    assert compare_json(stored, res["analysis"], rtol=0.0) == []
    new = open(tmp_path / "tables" / "tab_tml8.tex").read().split("\n", 1)
    kept = open(os.path.join(EXP, "results", "tables", "tab_tml8.tex")).read().split("\n", 1)
    assert new[0].startswith("% GENERATED") and new[1] == kept[1]
    assert mkbench(["verify", EXP]) == 0


def test_resample_three_cheap_jobs(task):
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


def test_lsq_controls_and_wide_ep_candidate():
    """LSQ on Chebyshev / cubic-B layers and the RQ2 grid corner EP (p, q) = (4, 8) (numeric Wronskian range
    below 1e-12, refused by the library check, built by the former core) work as in the published run."""
    warnings.simplefilter("ignore")
    from minimal_kan_bench.suites import synthetic_tml as S
    full_lsq = json.load(open(os.path.join(OLD, "raw", "full-lsq.json")))["lsq"]["K3"]["EP"]
    for v in ("cheb", "B"):
        new = S.tml8_lsq_err(S.target("f_EP"), v, 10)
        assert abs(new - full_lsq[v]["10"]) <= 1e-6 * full_lsq[v]["10"]
    assert sum(p.numel() for p in S.model_for("EP", [1, 1], 20, {"p": 4.0, "q": 8.0}).parameters()) == 22
