"""Migration of E5b to the bench (experiments/identity-cost-depth, suite approx_e, task identity-depth).

* the config is valid and resolves by its alias; the plan equals the stored cells;
* ``mkbench analyse`` on the stored cells reproduces the former E5b-depth.json exactly, the printed numbers of
  E5b-identity.txt / E5b-depth.txt, and the published table-E5b-identity.tex byte for byte (after the
  ``% GENERATED`` line);
* the identity cost of the new path agrees with the former code (rel 1e-6 above 1e-12), and a quick resample of
  cheap cells (identity, one depth cell at L = 1) agrees with the stored values.
"""
import json
import os
import shutil

import pytest

from minimal_kan_bench import load_config
from minimal_kan_bench.cli import main as mkbench
from minimal_kan_bench.compare import compare_json
from minimal_kan_bench.tasks.base import get_task

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EXP = os.path.join(ROOT, "experiments", "identity-cost-depth")
OLD = os.path.join(ROOT, "experiments", "paper-ml", "E5b")
RAW = os.path.join(OLD, "raw", "E5b-depth.json")
TABLE = os.path.join(ROOT, "experiments", "paper-ml", "E5", "tables", "table-E5b-identity.tex")

pytestmark = pytest.mark.skipif(not os.path.isfile(RAW), reason="stored E5b cells not present")


def test_config_valid_and_alias():
    cfg = load_config(EXP)
    assert cfg.name == "identity-cost-depth" and "E5b" in cfg.aliases
    assert cfg.task == "identity-depth" and cfg.budget.steps == 1200
    task = get_task(cfg)
    assert len(task.cells()) == 10 * 6 + 3 * 2 * 3 * 4
    keys = {(r["cell"], r["seed"]) for r in task.stored_records()}
    assert keys == {(c.key, s) for c, s in task.jobs()}


def test_analyse_reproduces_stored(tmp_path):
    out = tmp_path / "exp"
    shutil.copytree(EXP, out, ignore=shutil.ignore_patterns("analysis.json", "tables"))
    cfgp = out / "config.yaml"
    cfgp.write_text(cfgp.read_text().replace("../paper-ml/E5b/raw/E5b-depth.json", RAW))
    assert mkbench(["analyse", str(out)]) == 0
    res = json.load(open(out / "results" / "analysis.json"))
    stored = json.load(open(RAW))
    assert list(res["depth"]) == list(stored)
    assert compare_json(stored, res["depth"], rtol=0.0) == []
    new = (out / "results" / "tables" / "table-E5b-identity.tex").read_text().split("\n", 1)[1]
    assert new == open(TABLE).read()
    ident, txt = res["identity"], open(os.path.join(OLD, "raw", "E5b-identity.txt")).read()
    for g, x in ident["order_h"]["T"].items():
        assert f"gamma={g:<5}  порядок = {x:.3f}" in txt
    for n, x in ident["exponent_gamma"].items():
        assert f"n={n:<4}  показатель по gamma = {x:.3f}" in txt
    c = ident["C"]
    assert f"C: min={c['min']:.4f}  max={c['max']:.4f}  среднее={c['mean']:.4f}  разброс={c['spread_pct']:.1f}%" in txt
    trends = {"decreasing": "убывает", "increasing": "растёт", "const": "≈const"}
    dtxt = open(os.path.join(OLD, "raw", "E5b-depth.txt")).read()
    for k, per in res["gain"].items():
        t, mode = k.split("|")
        for lab, g in per.items():
            assert trends[g["trend"]] in [ln.split()[-1] for ln in dtxt.splitlines()
                                          if ln.startswith(t) and lab in ln
                                          and (("w^b=0" in ln) == (mode == "nobase")) and "тренд" not in ln]


def _fresh(cell, seed=0):
    from minimal_kan_bench.runner import run_sweep
    cfg = load_config(EXP)
    return run_sweep(cfg.to_dict(), cfg.root, cell, seed, [], only_steps=[0])[0]


def test_quick_resample_matches():
    cfg = load_config(EXP)
    task = get_task(cfg)
    stored = {r["cell"]: r for r in task.stored_records()}
    cells = {c.key: c for c in task.cells()}
    picks = ["T(g=2)|e:identity|part=identity,n=160", "H(k=4.5)|e:identity|part=identity,n=5",
             "T(g=12)|e:identity|part=identity,n=10", "B|e:identity|part=identity,n=20",
             "B|e:sep2d_harm|part=depth,n=10,mode=nobase,L=1"]
    for key in picks:
        r = _fresh(cells[key])
        assert r["status"] == "ok", r.get("error")
        m = "eps_rel" if "identity" in key else "rmse_test"
        a, b = stored[key]["metrics"][m], r["metrics"][m]
        if a < 1e-12:
            assert b < 1e-12, (key, a, b)
        else:
            assert abs(a - b) <= (1e-6 if m == "eps_rel" else 1e-5) * abs(a), (key, a, b)
