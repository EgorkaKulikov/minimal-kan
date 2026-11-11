"""Migration of T-ML-3-rest to the bench (experiments/trained-edge-structure-rest, suite synthetic_tml, protocol tml3,
analysis kind tml3-admission-rest).

* the config is valid, carries the alias and has no test-data stop;
* the job plan contains every stored job with the stored job dict (21 E_floor rows + 84 L2 jobs);
* ``mkbench analyse`` on the stored rows reproduces the former ``raw/admission-rest.json`` exactly (0 of 3 admitted);
* a small resample (E_floor rows) reproduces the stored rows (rule 3a below 1e-12).
"""
import json
import os
import warnings

import pytest

from minimal_kan_bench import load_config
from minimal_kan_bench.compare import DEFAULT_IGNORE, compare_records
from minimal_kan_bench.tasks.base import get_task

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EXP = os.path.join(ROOT, "experiments", "trained-edge-structure-rest")
OLD = os.path.join(ROOT, "experiments", "paper-ml", "T-ML-3-rest")
RAW = os.path.join(OLD, "raw", "p6-pilot-L2-scaled.jsonl")
CHEAP = ("floor:floor|sep2d_harm|H", "floor:floor|comp2d_exp|cubicB", "floor:floor|sep2d_exp|ET")

pytestmark = pytest.mark.skipif(not os.path.isfile(RAW), reason="stored T-ML-3-rest raw rows not present")


@pytest.fixture(scope="module")
def task():
    return get_task(load_config(EXP))


def test_config_valid_alias_and_no_test_stop():
    cfg = load_config(EXP)
    assert cfg.name == "trained-edge-structure-rest" and "T-ML-3-rest" in cfg.aliases
    assert cfg.task == "synthetic-jobs" and cfg.task_params["protocol"] == "tml3"
    assert cfg.stop.metric == "train" and not cfg.stop.legacy_stop_on_test


def test_plan_contains_stored_jobs(task):
    stored = task.stored_records()
    assert len(stored) == 105 and len(task.cells()) == 105
    by = {task.cell_of(n).key: n for n in task.nodes()}
    assert all(by[r["cell"]]["job"] == r["node"]["job"] for r in stored)


def test_mkbench_analyse_reproduces_published(tmp_path):
    from minimal_kan_bench import cli
    res = json.loads(json.dumps(cli._analyse_to(EXP, str(tmp_path)), default=float))
    assert res["kind"] == "tml3-admission-rest"
    stored = json.load(open(os.path.join(OLD, "raw", "admission-rest.json")))
    assert json.dumps(stored) == json.dumps(res["admission"])
    assert not any(t["admitted"] for t in res["admission"]["targets"].values())
    assert (tmp_path / "tables" / "admission.md").is_file()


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
    rep = compare_records(list(stored.values()), fresh, rtol=1e-6, atol=1e-12, fields=("node", "metrics"),
                          ignore=DEFAULT_IGNORE + tuple(task.resample_ignore))
    assert rep["compared"] == len(CHEAP) and rep["diffs"] == [], rep["diffs"][:5]
