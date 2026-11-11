"""Guard: a suite imports minimal_kan, the bench core and minimal_kan_bench.common -- never another suite.

Code shared by two suites lives in ``minimal_kan_bench.common`` (see ``minimal_kan_bench.suites``).
"""
import ast
import pathlib

import minimal_kan_bench

PKG = pathlib.Path(minimal_kan_bench.__file__).resolve().parent
SUITES = PKG / "suites"
COMMON = PKG / "common"


def _imported(path: pathlib.Path, package: list):
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom):
            if node.level:
                base = package[:len(package) - node.level + 1]
                yield base + (node.module.split(".") if node.module else [])
            elif node.module:
                yield node.module.split(".")
        elif isinstance(node, ast.Import):
            for a in node.names:
                yield a.name.split(".")


def _package(path: pathlib.Path) -> list:
    return ["minimal_kan_bench"] + list(path.relative_to(PKG).parts[:-1])


def test_suites_do_not_import_each_other():
    bad = []
    for p in sorted(SUITES.rglob("*.py")):
        own = p.relative_to(SUITES).parts[0]
        for m in _imported(p, _package(p)):
            if m[:2] == ["minimal_kan_bench", "suites"] and len(m) > 2 and m[2] != own:
                bad.append(f"{p.relative_to(PKG)} -> {'.'.join(m)}")
    assert bad == []


def test_common_does_not_import_suites():
    bad = [f"{p.relative_to(PKG)} -> {'.'.join(m)}"
           for p in sorted(COMMON.rglob("*.py")) for m in _imported(p, _package(p))
           if m[:2] == ["minimal_kan_bench", "suites"]]
    assert bad == []


def test_guard_detects_cross_suite_import(tmp_path):
    p = SUITES / "ode_e" / "_probe_guard.py"   # virtual path: only its package is used
    src = tmp_path / "m.py"
    src.write_text("from ..pde_e import _x\nfrom ...common import ode\n")
    got = ['.'.join(m) for m in _imported(src, _package(p))]
    assert got == ["minimal_kan_bench.suites.pde_e", "minimal_kan_bench.common"]
