"""Tests of the migrated experiment ``experiments/kan2-step-time`` (aliases EC2t, EX2t; timing parts of the former
kan2 experiments EC2 and EX2).

* ``test_config``: the config is valid, the aliases resolve, the six stored runs are read in place (5 x EC2t,
  1 x EX2-t; 45 + 11 variant records) and every stored record belongs to the plan;
* ``test_analysis_reproduces_stored``: criterion 1 -- ``mkbench analyse`` on the stored runs reproduces the stored
  analysis.json (medians / quantiles / ratios recomputed from the stored repeats -> rtol 1e-12) and, byte for
  byte, the time columns of the former ``raw/EC2-summary.txt`` (every variant line ends with the same
  ``t_tol | Adam ms /B | LBFGS eval ms /B`` text; the H-EC2a block verbatim) and of ``raw/EX-summary.txt`` (the
  pairwise-tau line verbatim, the t_tol outcome of each of the 12 cells, the column counts); H-EC2a REFUTED;
* timing is machine-dependent: there is no resample (the blocks refuse to re-measure).
"""
import json
import os
import shutil

import pytest
import yaml

from minimal_kan_bench import load_config
from minimal_kan_bench.cli import main as mkbench
from minimal_kan_bench.compare import compare_json
from minimal_kan_bench.tasks.base import get_task

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EXP = os.path.join(ROOT, "experiments", "kan2-step-time")
OLD = os.path.join(ROOT, "experiments", "kan2", "raw")
RTOL_ANALYSIS = 1e-12


def _task():
    return get_task(load_config(EXP))


def test_config():
    cfg = load_config(EXP)
    assert {"EC2t", "EX2t"} <= set(cfg.aliases)
    task = _task()
    planned = {c.key for c in task.cells()}
    stored = task.stored_records()
    assert {r["cell"] for r in stored} == planned
    assert sum(r["method_name"] == "ec2t-step" for r in stored) == 45
    assert sum(r["method_name"] == "ex2t-step" for r in stored) == 11
    with pytest.raises(NotImplementedError):
        task.run_step(task.cells()[0], 1, 0)


def _analyse(tmp_path):
    out = tmp_path / "exp"
    shutil.copytree(EXP, out, ignore=shutil.ignore_patterns("results"))
    cfg = yaml.safe_load(open(out / "config.yaml", encoding="utf-8"))
    cfg["task_params"]["runs"] = {k: os.path.normpath(os.path.join(EXP, v))
                                  for k, v in cfg["task_params"]["runs"].items()}
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    assert mkbench(["analyse", str(out)]) == 0
    return out


def test_analysis_reproduces_stored(tmp_path):
    out = _analyse(tmp_path)
    res = json.load(open(out / "results" / "analysis.json"))
    stored = json.load(open(os.path.join(EXP, "results", "analysis.json")))
    assert compare_json(stored, res, rtol=RTOL_ANALYSIS, atol=1e-14) == []
    assert res["EC2t"]["H-EC2a"]["verdict"] == "REFUTED"
    assert res["EX2t"]["t_tol_counts"] == {"LOSS": 9, "PARITY": 3}
    # EC2-summary.txt: time columns of every variant line and the H-EC2a block, byte for byte
    former = open(os.path.join(OLD, "EC2-summary.txt"), encoding="utf-8").read()
    new = (out / "results" / "tables" / "EC2t-columns.txt").read_text(encoding="utf-8")
    fl, cfg, n = former.splitlines(), None, 0
    rows = {}
    for ln in fl:
        if ln.startswith("== ") and "tau=" in ln:
            cfg = ln.split()[1]
        elif cfg and " | " in ln and not ln.startswith("var "):
            rows[(cfg, ln.split()[0])] = ln
        elif ln.startswith("(* = control"):
            cfg = None
    cfg = None
    for ln in new.splitlines():
        if ln.startswith("== ") and "H-EC2a" not in ln:
            cfg = ln.split()[1]
        elif cfg and " | " in ln and not ln.startswith("var "):
            name, rest = ln.split(" ", 1)
            assert rows[(cfg, name)].endswith(" " + rest), (cfg, name)
            n += 1
    assert n == len(rows) == 45
    blk = new[new.index("== H-EC2a"):]
    assert blk in former
    assert "timing parts 5 (plan 5)" in former
    # EX-summary.txt: the t_tol column of EX2
    exs = open(os.path.join(OLD, "EX-summary.txt"), encoding="utf-8").read()
    ex = json.load(open(out / "results" / "analysis.json"))["EX2t"]
    assert ex["line_tau"] + "\n" in exs
    assert "| %s |" % ex["t_tol_counts"] in exs
    cells = [ln for ln in exs.splitlines() if ln.startswith("  spec=")]
    assert len(cells) == len(ex["t_tol_cells"]) == 12
    for c in ex["t_tol_cells"]:
        ln = next(x for x in cells if x.startswith("  spec=%s X=%s " % (c["spec"], c["X"])))
        assert " t_tol=%s " % c["t_tol"] in ln
