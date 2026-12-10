"""Smoke tests of the user-facing scripts: README examples and reproducibility tools.

Each script is run as a subprocess with the current interpreter and must exit with code 0.
Nothing is written into the repository: tools that write files get a temporary directory.
"""
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _run(args, timeout=600):
    proc = subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True,
                          timeout=timeout)
    assert proc.returncode == 0, (f"{' '.join(args)} exited with {proc.returncode}\n"
                                  f"stdout:\n{proc.stdout[-2000:]}\nstderr:\n{proc.stderr[-2000:]}")
    return proc


@pytest.mark.parametrize("script", ["examples/quickstart.py", "examples/shishkin_nodal_kan.py"])
def test_readme_example_runs(script):
    _run([script])


def test_mkbench_verify_one_experiment():
    # mkbench verify replaces the former tools/reproduce_paper.py
    _run(["-m", "minimal_kan_bench.cli", "verify", "experiments/lsq-accuracy-ceiling"])


def test_write_provenance_into_tmp(tmp_path):
    _run(["tools/write_provenance.py", "--run-dir", str(tmp_path), "--repo", ROOT,
          "--cmd", "pytest smoke"])
    written = sorted(p.name for p in tmp_path.iterdir())
    assert any(n.startswith("PROVENANCE") for n in written), written


def test_repro_stamp_json_into_tmp(tmp_path):
    # repro_stamp records the git state and exits with code 2 outside a git checkout (by design)
    if subprocess.run(["git", "rev-parse", "--git-dir"], cwd=ROOT, capture_output=True).returncode != 0:
        pytest.skip("not a git checkout")
    out = tmp_path / "stamp.json"
    _run(["tools/repro_stamp.py", "--repo", ROOT, "--json", "--quiet", "--out", str(out)])
    stamp = json.loads(out.read_text(encoding="utf-8"))
    assert isinstance(stamp, dict) and stamp
