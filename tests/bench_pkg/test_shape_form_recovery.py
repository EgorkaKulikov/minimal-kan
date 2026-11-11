"""Migration of ES2 + ES4 + A-37 xcheck (experiments/kan2) to experiments/shape-form-recovery (suite shape_e).

* test_config: config valid, aliases, the plan equals the stored design (1260 ES2 runs, 9 ES4 configs, 73 xcheck lines);
* test_analysis_reproduces_stored: criterion 1 -- analyse on the stored raw reproduces analysis.json (rtol 1e-12:
  medians / percentiles are recomputed) and the stored texts ES24-*-A22.txt byte for byte, xcheck-vika.txt
  without the timing suffix;
* test_quick_resample_matches: cheap recompute (<= 60 s) of a few cells, marked reference_platform.
"""
import json
import os
import re
import shutil
import warnings

from minimal_kan_bench import load_config
from minimal_kan_bench.cli import main as mkbench
from minimal_kan_bench.compare import compare_json, compare_records
from minimal_kan_bench.migration import classify_diffs, compare_tables
from minimal_kan_bench.tasks.base import get_task

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EXP = os.path.join(ROOT, "experiments", "shape-form-recovery")
RAW = os.path.join(ROOT, "experiments", "kan2", "raw")
TEXTS = ["ES24-summary-A22.txt", "ES24-boundary-A22.txt", "ES24-extra-A22.txt"]
QUICK = ["shape:recover|es2:TE:3.0|n=4,K=50,sigma=0.01", "shape:recover|es2:TE:20.0|n=8,K=50,sigma=0.0",
         "shape:regimes|es4:f1|eps=0.01,grid=uniform", "shape:xcheck|xcheck:B|n=8,sch=q2,norm=unit,lr=10.0"]


def _task():
    return get_task(load_config(EXP))


def test_config():
    cfg = load_config(EXP)
    assert {"ES2", "ES4"} <= set(cfg.aliases) and cfg.task == "shape-recovery"
    task = _task()
    planned = {c.key for c in task.cells()}
    stored = task.stored_records()
    assert {r["cell"] for r in stored} == planned
    assert sum(r["method"] == "shape:recover" for r in stored) == 1260
    assert sum(r["method"] == "shape:regimes" for r in stored) == 9
    assert sum(r["method"] == "shape:xcheck" for r in stored) == 73
    assert len(list(task.jobs())) == len(stored)


def test_analysis_reproduces_stored(tmp_path):
    out = tmp_path / "exp"
    shutil.copytree(EXP, out, ignore=shutil.ignore_patterns("results"))
    cp = out / "config.yaml"
    cp.write_text(cp.read_text().replace("../kan2/raw/", RAW + "/"))
    assert mkbench(["analyse", str(out)]) == 0
    res = json.load(open(out / "results" / "analysis.json"))
    stored = json.load(open(os.path.join(EXP, "results", "analysis.json")))
    assert compare_json(stored, res, rtol=1e-12) == []
    tab = out / "results" / "tables"
    assert compare_tables(str(tab), RAW, TEXTS) == []
    old = [re.sub(r" t=[0-9.]+s$", "", ln) for ln in open(os.path.join(RAW, "xcheck-vika.txt")).read().splitlines()]
    assert (tab / "xcheck-vika.txt").read_text().splitlines() == old
    assert res["ES2"]["H-ES2_s2b"] == "REF" and res["ES2"]["H-ES2_dir"] == "REF"
    assert res["ES4"]["H-ES4"] == {"i": True, "ii": False, "iii": False, "iv": False}


def test_quick_resample_matches():
    warnings.simplefilter("ignore")
    task = _task()
    stored = task.stored_records()
    cells = {c.key: c for c in task.cells()}
    pick = [r for r in stored if r["cell"] in QUICK and r["seed"] in (0, 1)]
    assert len(pick) == len(QUICK)
    fresh = [dict(r, **{k: v for k, v in task.run_step(cells[r["cell"]], r["seed"], 0).items()
                        if k in ("node", "metrics")}) for r in pick]
    rep = compare_records(stored, fresh, rtol=1e-6, atol=1e-12, fields=("node", "metrics"), ignore=(r"^t_sec$",))
    assert rep["compared"] == len(QUICK) and classify_diffs(rep)["ok"], rep["diffs"][:3]
