"""Runner (resume, determinism, workers), analysis, tables and the mkbench CLI."""
import json
import os

import yaml

from minimal_kan_bench import load_config
from minimal_kan_bench.analysis import analyse_records
from minimal_kan_bench.cli import main
from minimal_kan_bench.compare import compare_json, compare_records
from minimal_kan_bench.runner import read_records, run

CFG = {"name": "tiny", "aliases": ["TINY-1"], "task": "regression",
       "task_params": {"n_train": 60, "n_test": 80, "n_val": 30},
       "methods": [{"name": "minimal-kan", "label": "T", "params": {"family": "T", "n": 4}},
                   {"name": "minimal-kan", "label": "B", "params": {"family": "B", "n": 4}},
                   {"name": "mlp", "params": {"hidden": [6]}}],
       "targets": ["f_T", "runge"], "seeds": {"data": 5, "init": [1, 2]},
       "budget": {"steps": 30, "check_every": 10}, "stop": {"metric": "val", "tol": 1e-12},
       "metrics": ["rmse_test", "rmse_train", "n_params"]}


def _exp(tmp_path, cfg=CFG, analysis={"metric": "rmse_test", "ours": "T"}):
    d = tmp_path / "experiments" / "tiny"
    d.mkdir(parents=True)
    (d / "config.yaml").write_text(yaml.safe_dump(cfg))
    (d / "analysis.yaml").write_text(yaml.safe_dump(analysis))
    return d


def _quiet(_):
    pass


def test_run_resume_and_determinism(tmp_path):
    d = _exp(tmp_path)
    cfg = load_config(d)
    s1 = run(cfg, limit=5, provenance=False, log=_quiet)
    assert s1["jobs"] == 5 and s1["errors"] == 0
    s2 = run(cfg, provenance=False, log=_quiet)
    assert s2["skipped_done"] == 5 and s2["jobs"] == 7
    recs = read_records(cfg.raw_path)
    assert len(recs) == 12 and len({(r["cell"], r["seed"]) for r in recs}) == 12
    assert run(cfg, provenance=False, log=_quiet)["jobs"] == 0
    r0 = recs[0]
    assert {"experiment", "cell", "seed", "method", "method_name", "target", "metrics", "timing",
            "versions", "status"} <= set(r0)
    other = str(tmp_path / "again.jsonl")
    run(cfg, workers=2, resume=False, out_path=other, provenance=False, log=_quiet)
    rep = compare_records(recs, read_records(other), rtol=0.0)
    assert rep["ok"] and rep["compared"] == 12 and rep["max_rel"] == 0.0


def test_errors_are_recorded_and_retried(tmp_path):
    bad = dict(CFG, task_params=dict(CFG["task_params"], widths=[2, 1]))
    cfg = load_config(_exp(tmp_path, bad))
    s = run(cfg, limit=2, provenance=False, log=_quiet)
    assert s["errors"] == 2
    recs = read_records(cfg.raw_path)
    assert all(r["status"] == "error" and "widths" in r["error"] for r in recs)
    assert run(cfg, limit=2, provenance=False, log=_quiet)["jobs"] == 2


def test_analysis_and_compare():
    recs = [{"status": "ok", "method": m, "target": t, "factors": {}, "metrics": {"e": v}}
            for (m, t, v) in [("T", "a", 1.0), ("T", "b", 2.0), ("B", "a", 2.0), ("B", "b", 4.0)]]
    res = analyse_records(recs, {"metric": "e", "ours": "T"})
    c = res["comparisons"]["B"]
    assert c["ratios"] == [2.0, 2.0] and c["verdict"] == "difference not established"
    assert compare_json(res, json.loads(json.dumps(res))) == []
    res2 = json.loads(json.dumps(res))
    res2["comparisons"]["B"]["ratios"][0] = 2.0 * (1 + 1e-5)
    res2["comparisons"]["B"]["verdict"] = "win"
    kinds = {d["kind"] for d in compare_json(res, res2, rtol=1e-6)}
    assert kinds == {"number", "value"}


def test_cli_list_run_analyse_verify_resample(tmp_path, capsys):
    root = str(tmp_path / "experiments")
    _exp(tmp_path)
    assert main(["--root", root, "list"]) == 0
    assert "tiny" in capsys.readouterr().out
    assert main(["--root", root, "run", "TINY-1"]) == 0
    assert main(["--root", root, "analyse", "tiny"]) == 0
    res_dir = tmp_path / "experiments" / "tiny" / "results"
    assert (res_dir / "analysis.json").is_file() and (res_dir / "tables" / "comparisons.tex").is_file()
    assert any(f.startswith("PROVENANCE-") for f in os.listdir(res_dir / "raw"))
    assert main(["--root", root, "verify", "tiny"]) == 0
    assert main(["--root", root, "resample", "tiny", "--cells", "2", "--seeds", "1"]) == 0
    assert "max rel diff 0" in capsys.readouterr().out
    a = json.loads((res_dir / "analysis.json").read_text())
    a["comparisons"]["B"]["verdict"] = "changed"
    (res_dir / "analysis.json").write_text(json.dumps(a))
    assert main(["--root", root, "verify", "tiny"]) == 1


def test_cli_config_error_exit_code(tmp_path, capsys):
    root = str(tmp_path / "experiments")
    _exp(tmp_path, dict(CFG, stop={"metric": "test", "tol": 1e-12}))
    assert main(["--root", root, "run", str(tmp_path / "experiments" / "tiny" / "config.yaml")]) == 2
    assert "TEST" in capsys.readouterr().err
