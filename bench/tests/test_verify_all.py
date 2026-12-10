"""``mkbench verify --all``: re-analysis of every experiment on its stored raw (the CI check of the experiment base)."""
import json
import os
import shutil

from minimal_kan_bench.cli import main as mkbench

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EXPERIMENTS = os.path.join(ROOT, "experiments")
SMALL = ("lsq-accuracy-ceiling", "ode-closed-form", "basis-stability")


def _copy(tmp_path, names):
    """Copy of the named experiments (config, specs, stored results) under tmp_path/experiments."""
    root = tmp_path / "experiments"
    for n in names:
        shutil.copytree(os.path.join(EXPERIMENTS, n), root / n)
    # owners of shared raw files are reached as ../<owner>/results/raw: link the other experiments
    for d in os.listdir(EXPERIMENTS):
        if d not in names and os.path.isdir(os.path.join(EXPERIMENTS, d)):
            (root / d).symlink_to(os.path.join(EXPERIMENTS, d), target_is_directory=True)
    return root


def test_all_on_small_experiments(tmp_path, capsys):
    root = _copy(tmp_path, SMALL)
    others = [d for d in os.listdir(root) if d not in SMALL]
    assert mkbench(["--root", str(root), "verify", "--all", "--exclude", *others]) == 0
    out = capsys.readouterr().out
    assert f"{len(SMALL)}/{len(SMALL)} identical" in out


def test_all_detects_a_changed_number(tmp_path, capsys):
    root = _copy(tmp_path, SMALL)
    p = root / "lsq-accuracy-ceiling" / "results" / "analysis.json"
    d = json.loads(p.read_text())

    def bump(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if isinstance(v, float) and v != 0:
                    x[k] = v * (1 + 1e-9)
                    return True
                if bump(v):
                    return True
        if isinstance(x, list):
            return any(bump(v) for v in x)
        return False

    assert bump(d)
    p.write_text(json.dumps(d, indent=1))
    others = [x for x in os.listdir(root) if x not in SMALL]
    assert mkbench(["--root", str(root), "verify", "--all", "--exclude", *others]) == 1
    out = capsys.readouterr().out
    assert "lsq-accuracy-ceiling" in out and "differs" in out and f"{len(SMALL) - 1}/{len(SMALL)} identical" in out


def test_sample_is_reproducible(tmp_path, capsys):
    root = _copy(tmp_path, SMALL)
    others = [d for d in os.listdir(root) if d not in SMALL]
    args = ["--root", str(root), "verify", "--all", "--sample", "2", "--seed", "3", "--exclude", *others]
    assert mkbench(args) == 0
    first = [line for line in capsys.readouterr().out.splitlines() if line.endswith("identical")]
    assert mkbench(args) == 0
    assert [line for line in capsys.readouterr().out.splitlines() if line.endswith("identical")] == first
    assert len(first) == 2
