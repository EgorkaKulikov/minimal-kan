"""Migration of T-ML-3 to the bench (experiments/trained-edge-structure, suite synthetic_tml, protocol tml3).

* the config is valid, carries the alias and has no test-data stop;
* the job plan of the task ``synthetic-jobs`` contains every stored job with the stored job dict (293 records);
* ``mkbench analyse`` on the stored rows reproduces the former ``raw/ladder-analysis.json`` exactly;
* a small resample (E_floor rows, one r3-pilot Chebyshev job) reproduces the stored rows (rule 3a below 1e-12);
* the initial point of the r6 network (pi_init, clip share, rms_init, s_phi, sigma_phi) equals the stored one.
"""
import json
import os
import warnings

import pytest

from minimal_kan_bench import load_config
from minimal_kan_bench.compare import DEFAULT_IGNORE, compare_records
from minimal_kan_bench.tasks.base import get_task

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EXP = os.path.join(ROOT, "experiments", "trained-edge-structure")
OLD = os.path.join(ROOT, "experiments", "paper-ml", "T-ML-3")
RAW = os.path.join(OLD, "raw", "p6-pilot-L2-scaled.jsonl")
CHEAP = ("floor:floor|sep2d_et|ET", "floor:floor|comp2d_harm|cubicB", "r3-pilot:sep2d_harm3|2-2-1|cheb|1")

pytestmark = pytest.mark.skipif(not os.path.isfile(RAW), reason="stored T-ML-3 raw rows not present")


@pytest.fixture(scope="module")
def task():
    return get_task(load_config(EXP))


def test_config_valid_alias_and_no_test_stop():
    cfg = load_config(EXP)
    assert cfg.name == "trained-edge-structure" and "T-ML-3" in cfg.aliases
    assert cfg.task == "synthetic-jobs" and cfg.task_params["protocol"] == "tml3"
    assert cfg.stop.metric == "train" and not cfg.stop.legacy_stop_on_test


def test_plan_contains_stored_jobs(task):
    stored = task.stored_records()
    assert len(stored) == 293 and len(task.cells()) == 371
    by = {task.cell_of(n).key: n for n in task.nodes()}
    assert all(by[r["cell"]]["job"] == r["node"]["job"] for r in stored)


def test_mkbench_analyse_reproduces_published(tmp_path):
    from minimal_kan_bench import cli
    res = json.loads(json.dumps(cli._analyse_to(EXP, str(tmp_path)), default=float))
    assert res["kind"] == "tml3-ladder"
    stored = json.load(open(os.path.join(OLD, "raw", "ladder-analysis.json")))
    assert json.dumps(stored) == json.dumps(res["analysis"])
    assert all(not t["admitted"] for s in res["analysis"].values() for t in s.values())
    assert (tmp_path / "tables" / "ladder.md").is_file()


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


def test_initial_point_equals_stored():
    from minimal_kan_bench.suites.synthetic_tml import data_tuple, target, tml3 as P
    rows = [json.loads(ln) for ln in open(os.path.join(OLD, "raw", "p6-pilot-L1-scaled.jsonl")) if ln.strip()]
    for r in rows[::7]:
        j, res = r["job"], r["result"]
        own, fam, s = P.TARGETS[j["target"]]
        m = P.TwoLayerKAN(j["variant"], j["w"], shape=s if j["variant"] == fam else None)
        m.init_random(j["seed"], mode=j["args"]["init"])
        pi0 = P.pi_of(m, own)
        assert pi0["n_significant"] == res["n_significant_init"]
        assert pi0["pi"] == res["pi_init"] or (pi0["pi"] != pi0["pi"] and res["pi_init"] != res["pi_init"])
        assert P.clip_share(m, data_tuple(target(j["target"]))[0]) == res["clip_train_init"]
        for k, v in (("rms_init", P.init_rms(m)), ("s_phi", P.basis_size(j["variant"])),
                     ("sigma_phi", P.first_layer_sigma(j["variant"]))):
            assert abs(v - res[k]) <= 1e-14 * abs(res[k]), (k, v, res[k])
