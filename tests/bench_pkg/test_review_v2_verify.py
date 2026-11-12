"""Review v2 fixes of ``mkbench verify``: timing results compared (BG-04), --all with an empty / missing
root or a broken config fails (PK-2, PK-3, BG-10)."""
import json
import os
import shutil

from minimal_kan_bench.cli import main as mkbench
from minimal_kan_bench.compare import TIMING_KEYS, VERIFY_IGNORE, compare_json

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EXPERIMENTS = os.path.join(ROOT, "experiments")


def _copy(tmp_path, name):
    root = tmp_path / "experiments"
    shutil.copytree(os.path.join(EXPERIMENTS, name), root / name)
    for d in os.listdir(EXPERIMENTS):       # shared raw files of other owners: ../<owner>/results/raw
        if d != name and os.path.isdir(os.path.join(EXPERIMENTS, d)):
            (root / d).symlink_to(os.path.join(EXPERIMENTS, d), target_is_directory=True)
    return root


def _scale_seconds(x, f):
    if isinstance(x, dict):
        return {k: (_scale_seconds(v, f) if k != "seconds" or not isinstance(v, (int, float))
                    else v * f) for k, v in x.items()}
    if isinstance(x, list):
        return [_scale_seconds(v, f) for v in x]
    return x


def test_compare_json_timing_ratio():
    a = {"seconds": 1.0, "timing": {"wall_s": 2.0}, "provenance": {"commit": "x"}, "v": 1.0}
    b = {"seconds": 2.5, "timing": {"wall_s": 2.0}, "provenance": {"commit": "y"}, "v": 1.0}
    assert compare_json(a, b, ignore=VERIFY_IGNORE, timing=TIMING_KEYS, timing_ratio=3.0) == []
    b["seconds"] = 10.0
    d = compare_json(a, b, ignore=VERIFY_IGNORE, timing=TIMING_KEYS, timing_ratio=3.0)
    assert [x["kind"] for x in d] == ["timing"] and d[0]["path"] == "seconds"


def test_verify_catches_timing_times_ten(tmp_path, capsys):
    root = _copy(tmp_path, "training-time")
    p = root / "training-time" / "results" / "analysis.json"
    p.write_text(json.dumps(_scale_seconds(json.loads(p.read_text()), 10.0), indent=1))
    args = ["--root", str(root), "verify", "--all", "--exclude",
            *[d for d in os.listdir(root) if d != "training-time"]]
    assert mkbench(args) == 1
    assert "0/1 identical" in capsys.readouterr().out
    assert mkbench(args + ["--no-check-timing"]) == 0


def test_verify_all_missing_or_empty_root_fails(tmp_path):
    assert mkbench(["--root", str(tmp_path / "nonexistent"), "verify", "--all"]) == 2
    (tmp_path / "empty").mkdir()
    assert mkbench(["--root", str(tmp_path / "empty"), "verify", "--all"]) == 2


def test_verify_all_reports_a_broken_config(tmp_path, capsys):
    root = _copy(tmp_path, "lsq-accuracy-ceiling")
    (root / "lsq-accuracy-ceiling" / "config.yaml").write_text("name: [broken")
    others = [d for d in os.listdir(root) if d != "lsq-accuracy-ceiling"]
    assert mkbench(["--root", str(root), "verify", "--all", "--exclude", *others]) == 1
    out = capsys.readouterr().out
    assert "ERROR lsq-accuracy-ceiling:" in out and "0/1 identical" in out
