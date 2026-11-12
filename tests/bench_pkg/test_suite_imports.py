"""Guard: a suite imports minimal_kan, the bench core and minimal_kan_bench.common -- never another suite.

Code shared by two suites lives in ``minimal_kan_bench.common`` (see ``minimal_kan_bench.suites``).
"""
import ast
import pathlib

import pytest

import minimal_kan_bench

PKG = pathlib.Path(minimal_kan_bench.__file__).resolve().parent
SUITES = PKG / "suites"
COMMON = PKG / "common"


def _imported(path: pathlib.Path, package: list):
    """Dotted names (as lists) imported by ``path``: ``import a.b``, ``from a import b`` (both ``a`` and
    ``a.b``: the name may be a submodule), relative forms resolved against ``package``, and
    ``importlib.import_module("a.b")`` / ``__import__("a.b")`` with a constant string argument."""
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom):
            if node.level:
                base = package[:len(package) - node.level + 1] + (node.module.split(".") if node.module else [])
            elif node.module:
                base = node.module.split(".")
            else:
                continue
            yield base
            for a in node.names:
                if a.name != "*":
                    yield base + [a.name]
        elif isinstance(node, ast.Import):
            for a in node.names:
                yield a.name.split(".")
        elif isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant) \
                and isinstance(node.args[0].value, str):
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)
            if name in ("import_module", "__import__"):
                yield node.args[0].value.split(".")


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
    assert got == ["minimal_kan_bench.suites.pde_e", "minimal_kan_bench.suites.pde_e._x",
                   "minimal_kan_bench.common", "minimal_kan_bench.common.ode"]


def _cross(src_text, tmp_path, own="ode_e"):
    src = tmp_path / "m.py"
    src.write_text(src_text)
    return [".".join(m) for m in _imported(src, _package(SUITES / own / "_probe_guard.py"))
            if m[:2] == ["minimal_kan_bench", "suites"] and len(m) > 2 and m[2] != own]


@pytest.mark.parametrize("text", [
    "from minimal_kan_bench.suites import pde_e\n",
    "from .. import pde_e\n",
    "import importlib\nm = importlib.import_module('minimal_kan_bench.suites.pde_e')\n",
    "from importlib import import_module\nm = import_module('minimal_kan_bench.suites.pde_e.analysis')\n",
    "from minimal_kan_bench.suites.pde_e import analysis\n",
    "import minimal_kan_bench.suites.pde_e\n",
])
def test_guard_detects_every_import_form(text, tmp_path):
    assert _cross(text, tmp_path), text


def test_guard_allows_own_suite_and_common(tmp_path):
    text = ("from . import _core\nfrom .. import ode_e\nfrom ...common import ode\n"
            "import importlib\nimportlib.import_module('minimal_kan_bench.common.ode')\n")
    assert _cross(text, tmp_path) == []
