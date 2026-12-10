"""PK-1: analysis data paths do not depend on where the package is installed."""
import ast
from pathlib import Path

import minimal_kan_bench
from minimal_kan_bench.common.paths import resolve_repo_path
from minimal_kan_bench.suites.timing_e import _kan2t_analysis as KT

ROOT = Path(__file__).resolve().parents[2]
SUITES = Path(minimal_kan_bench.__file__).resolve().parent / "suites"
REL = "experiments/edge-training-stability/results/raw/EC2-*_*.json"


def test_resolve_from_experiment_dir_outside_repo(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MKBENCH_REPO", raising=False)
    spec = {"_exp_dir": str(ROOT / "experiments" / "kan2-step-time")}
    assert resolve_repo_path(REL, spec) == str(ROOT / REL)
    assert KT._files(REL, spec)


def test_resolve_from_env_outside_repo(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MKBENCH_REPO", str(ROOT))
    assert resolve_repo_path(REL, {}) == str(ROOT / REL)


def test_resolve_from_cwd_inside_repo(monkeypatch):
    monkeypatch.chdir(ROOT / "experiments")
    monkeypatch.delenv("MKBENCH_REPO", raising=False)
    assert Path(resolve_repo_path(REL, {})).parent.is_dir()


def test_absolute_path_unchanged():
    assert resolve_repo_path("/x/y.json", {"_exp_dir": "/a/b"}) == "/x/y.json"


def test_no_suite_derives_repo_from_package_location():
    bad = []
    for f in SUITES.rglob("*.py"):
        src = f.read_text(encoding="utf-8")
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute) \
                    and node.value.attr == "parents":
                bad.append(f"{f.relative_to(SUITES)}:{node.lineno}")
            if isinstance(node, ast.Attribute) and node.attr == "pardir":
                bad.append(f"{f.relative_to(SUITES)}:{node.lineno}")
    assert not bad, f"repository root from __file__ in suites: {bad}"


def test_ec2_timing_glob_matching_nothing_is_an_error(tmp_path):
    import pytest
    from minimal_kan_bench.suites.kan2_compare_e import analysis as A
    with pytest.raises(FileNotFoundError, match="timing_raw"):
        A.timing({"timing_raw": str(tmp_path / "EC2t-*.json")})


def test_analyse_dir_passes_experiment_dir(tmp_path, monkeypatch):
    """analysis.analyse_dir gives suites spec["_exp_dir"]: data paths resolve outside the repository cwd."""
    from minimal_kan_bench import analysis as AN
    seen = {}
    real = KT._files

    def spy(pat, spec):
        seen["exp_dir"] = spec.get("_exp_dir")
        return real(pat, spec)

    monkeypatch.setattr(KT, "_files", spy)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MKBENCH_REPO", raising=False)
    monkeypatch.setattr("minimal_kan_bench.provenance.repo_root", lambda *a, **k: None)
    res = AN.analyse_dir(str(ROOT / "experiments" / "kan2-step-time"))
    assert res["experiment"] == "kan2-step-time"
    assert seen["exp_dir"] == str(ROOT / "experiments" / "kan2-step-time")
