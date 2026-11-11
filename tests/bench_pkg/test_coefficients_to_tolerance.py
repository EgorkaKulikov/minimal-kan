"""Migration of EC1 (experiments/kan2) to experiments/coefficients-to-tolerance (suite kan2_compare_e/ec1).

* test_config: config valid, alias EC1, the plan equals the stored design (90 pairs in the former order);
* test_analysis_reproduces_stored: criterion 1 -- analyse on the stored raw reproduces EC1-summary.txt byte for
  byte and analysis.json (rtol 1e-12: N_tol, rates and the forecast are recomputed from the records), the
  per-pair summaries equal the stored ones, H-EC1 REFUTED by the same two cells;
* test_quick_resample_matches: recompute of the pairs behind the fragile H-EC1 cell (ET:0.5,3 spec+0.05 vs B,
  E@1e-4, dense n included) and one theta-hat search pair; marked reference_platform.
"""
import json
import os
import shutil
import warnings

from minimal_kan_bench import load_config
from minimal_kan_bench.cli import main as mkbench
from minimal_kan_bench.compare import compare_json, compare_records
from minimal_kan_bench.migration import classify_diffs, compare_tables
from minimal_kan_bench.tasks.base import get_task

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EXP = os.path.join(ROOT, "experiments", "coefficients-to-tolerance")
RAW = os.path.join(ROOT, "experiments", "kan2", "raw")
QUICK = ["ec1:spec+0.05|ec1:ET:0.5,3", "ec1:B|ec1:ET:0.5,3", "ec1:spec_hat|ec1:TE:20"]
REFUTING = [["ET:0.5,3", "spec+0.05", "B", "E@0.0001"], ["EP:2,7", "spec_hat_n", "B", "E@0.0001"]]


def _task():
    return get_task(load_config(EXP))


def test_config():
    cfg = load_config(EXP)
    assert cfg.aliases == ["EC1"] and cfg.task == "kan2-ec1"
    task = _task()
    stored = task.stored_records()
    assert [r["cell"] for r in stored] == [c.key for c in task.cells()]
    assert len(stored) == 90 and len(list(task.jobs())) == 90


def test_analysis_reproduces_stored(tmp_path):
    from minimal_kan_bench.suites.kan2_compare_e.ec1 import _cell as G
    from minimal_kan_bench.suites.kan2_compare_e.ec1 import _pair as PR
    out = tmp_path / "exp"
    shutil.copytree(EXP, out, ignore=shutil.ignore_patterns("results"))
    cp = out / "config.yaml"
    cp.write_text(cp.read_text().replace("../kan2/raw/", RAW + "/"))
    assert mkbench(["analyse", str(out)]) == 0
    res = json.load(open(out / "results" / "analysis.json"))
    stored = json.load(open(os.path.join(EXP, "results", "analysis.json")))
    assert compare_json(stored, res, rtol=1e-12) == []
    assert compare_tables(str(out / "results" / "tables"), RAW, ["EC1-summary.txt"]) == []
    assert res["H-EC1"]["verdict"] == "REFUTED" and res["H-EC1"]["refuting_cells"] == REFUTING
    assert res["fragile_cell"]["dense"] == [23, 45] and res["fragile_cell"]["outcome"] == "A-4"
    d = json.load(open(os.path.join(RAW, "EC1-all.json")))
    for p in d["pairs"]:
        s = json.loads(json.dumps(PR.summarize(p["records"], G.KIND[p["par"]], G.target(p["target"])), default=float))
        assert compare_json(p["summary"], s, rtol=1e-12) == [], (p["target"], p["par"])


def test_quick_resample_matches():
    warnings.simplefilter("ignore")
    task = _task()
    stored = task.stored_records()
    cells = {c.key: c for c in task.cells()}
    pick = [r for r in stored if r["cell"] in QUICK]
    assert len(pick) == len(QUICK)
    fresh = [dict(r, **{k: v for k, v in task.run_step(cells[r["cell"]], 0, 0).items() if k in ("node", "metrics")})
             for r in pick]
    fresh = json.loads(json.dumps(fresh, default=float))
    rep = compare_records(stored, fresh, rtol=1e-6, atol=1e-12, fields=("node", "metrics"),
                          ignore=(r"^t$", r"^former_run$"))
    assert rep["compared"] == len(QUICK) and classify_diffs(rep)["ok"], rep["diffs"][:3]
    fr = next(r for r in fresh if r["cell"] == QUICK[0])["metrics"]["dense_n"]
    assert fr["22:None"]["E"] > 1e-4 >= fr["23:None"]["E"]          # the fragile threshold crossing
