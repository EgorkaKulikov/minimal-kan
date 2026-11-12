"""Packaging metadata agrees with the code (run in CI; review v2 PK-4, PK-5, PK-6, PK-8, PK-12, PK-13).

* every third-party top-level module imported by ``src/`` (resp. ``bench/src/``) is declared in the
  dependencies of that distribution (or comes with the library for the bench); scipy is not a library
  dependency because src/ does not import it;
* the bench requires a bounded library version; both distributions use an SPDX licence with a licence file;
* the bench version comes from the package metadata, as in the library.
"""
import ast
import re
import sys
import tomllib
from pathlib import Path

import minimal_kan
import minimal_kan_bench

ROOT = Path(__file__).resolve().parents[1]
# import name -> distribution name, where they differ
DIST = {"yaml": "PyYAML", "sklearn": "scikit-learn", "efficient_kan": "efficient-kan", "kan": "pykan"}


def _project(path):
    return tomllib.loads((ROOT / path).read_text(encoding="utf-8"))["project"]


def _names(deps):
    return {re.split(r"[<>=!~ \[;@]", d, maxsplit=1)[0].strip().lower() for d in deps}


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
    lib = _project("pyproject.toml")
    declared = _names(lib["dependencies"])
    optional = _names(lib["optional-dependencies"]["bench"])     # external rivals: imported lazily
    used = {DIST.get(m, m).lower() for m in _top_level_imports("src")} - {"minimal_kan"}
    assert used - optional <= declared, (used - optional) - declared
    assert "scipy" not in declared            # src/ imports no scipy


def test_bench_dependencies_match_imports():
    lib, bench = _project("pyproject.toml"), _project("bench/pyproject.toml")
    declared = _names(bench["dependencies"]) | _names(lib["dependencies"])
    optional = _names(lib["optional-dependencies"]["bench"])     # external rivals: imported lazily
    used = {DIST.get(m, m).lower() for m in _top_level_imports("bench/src")} - {"minimal_kan", "minimal_kan_bench"}
    assert used - optional <= declared, (used - optional) - declared
    assert {"scipy", "matplotlib"} <= _names(bench["dependencies"])
    assert any(re.fullmatch(r"minimal-kan\s*>=\s*2\.0\s*,\s*<\s*3", d) for d in bench["dependencies"])


def test_spdx_licence_and_files():
    for path in ("pyproject.toml", "bench/pyproject.toml"):
        p = _project(path)
        assert p["license"] == "MIT", path
        for f in p["license-files"]:
            assert (ROOT / Path(path).parent / f).is_file(), (path, f)
        assert p.get("classifiers") and p.get("urls"), path


def test_bench_version_single_source():
    assert minimal_kan_bench.__version__ == minimal_kan.__version__ == _project("bench/pyproject.toml")["version"]
    assert "__version__ = \"" not in (ROOT / "bench/src/minimal_kan_bench/__init__.py").read_text().split(
        "except PackageNotFoundError")[0]


def test_library_sdist_excludes_repository_content():
    manifest = (ROOT / "MANIFEST.in").read_text(encoding="utf-8").split()
    for d in ("tests", "bench", "experiments", "tools"):
        assert d in manifest[manifest.index("prune") + 1:] or f"prune {d}" in " ".join(manifest), d
