"""Contracts for the library distribution and the checkout-only experiment runner."""
import ast
import importlib.metadata
import re
import sys
import tomllib
from pathlib import Path

import minimal_kan
import minimal_kan_bench
from minimal_kan_bench import provenance

ROOT = Path(__file__).resolve().parents[1]
# import name -> distribution name, where they differ
DIST = {"yaml": "PyYAML", "sklearn": "scikit-learn", "efficient_kan": "efficient-kan", "kan": "pykan"}


def _metadata():
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def _names(deps):
    return {re.split(r"[<>=!~ \[;@]", d, maxsplit=1)[0].strip().lower() for d in deps}


def _checkout_baselines():
    requirement = (ROOT / "requirements-efficient-kan.txt").read_text(encoding="utf-8").strip()
    assert re.fullmatch(
        r"efficient-kan @ git\+https://github\.com/Blealtan/efficient-kan\.git@[0-9a-f]{40}",
        requirement,
    ), requirement
    lock = (ROOT / "requirements-paper.lock.txt").read_text(encoding="utf-8")
    assert requirement in lock.splitlines(), "Use the same efficient-kan revision as the paper"
    return _names([requirement])


def _top_level_imports(src_dir):
    out = set()
    for p in (ROOT / src_dir).rglob("*.py"):
        for n in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            if isinstance(n, ast.Import):
                out |= {a.name.split(".")[0] for a in n.names}
            elif isinstance(n, ast.ImportFrom) and not n.level and n.module:
                out.add(n.module.split(".")[0])
    return {m for m in out if m not in sys.stdlib_module_names and m != "__future__"}


def test_library_dependencies_match_imports():
    lib = _metadata()["project"]
    declared = _names(lib["dependencies"])
    optional = _names(lib["optional-dependencies"]["baselines"])  # external rivals: imported lazily
    optional |= _checkout_baselines()
    used = {DIST.get(m, m).lower() for m in _top_level_imports("src")} - {"minimal_kan"}
    assert used - optional <= declared, (used - optional) - declared
    assert not declared & {"pyyaml", "scipy", "matplotlib", "pykan", "efficient-kan"}


def test_bench_dependencies_match_imports():
    lib = _metadata()["project"]
    extras = lib["optional-dependencies"]
    bench = _names(extras["bench"])
    baselines = _names(extras["baselines"])
    declared = _names(lib["dependencies"]) | bench | baselines | _checkout_baselines()
    used = {DIST.get(m, m).lower() for m in _top_level_imports("bench/src")} - {"minimal_kan", "minimal_kan_bench"}
    assert used <= declared, used - declared
    assert {"pyyaml", "scipy", "matplotlib"} <= bench
    assert "pykan" in baselines
    assert all("efficient-kan" not in _names(deps) for deps in extras.values())
    assert not bench & {"pykan", "efficient-kan"}


def test_spdx_licence_and_files():
    p = _metadata()["project"]
    assert p["license"] == "MIT"
    assert "LICENSE" in p["license-files"]
    for f in p["license-files"]:
        assert (ROOT / f).is_file(), f
    assert p.get("classifiers") and p.get("urls")


def test_bench_version_single_source(monkeypatch, tmp_path):
    installed_version = importlib.metadata.version

    def without_bench_distribution(name):
        assert name != "minimal-kan-bench", "Checkout provenance must not query bench package metadata"
        return installed_version(name)

    monkeypatch.setattr(importlib.metadata, "version", without_bench_distribution)
    expected = _metadata()["project"]["version"]
    assert minimal_kan_bench.__version__ == minimal_kan.__version__ == expected
    assert provenance.collect(start=str(tmp_path))["bench_versions"]["minimal-kan-bench"] == expected


def test_library_is_the_only_distribution():
    meta = _metadata()
    assert meta["project"]["name"] == "minimal-kan"
    assert "mkbench" not in meta["project"].get("scripts", {})
    assert meta["tool"]["setuptools"]["packages"]["find"]["where"] == ["src"]
    for path in ("bench/pyproject.toml", "bench/LICENSE"):
        assert not (ROOT / path).exists(), path


def test_library_sdist_excludes_repository_content():
    manifest = (ROOT / "MANIFEST.in").read_text(encoding="utf-8").splitlines()
    for d in ("tests", "bench", "experiments", "tools"):
        assert f"prune {d}" in manifest, d
