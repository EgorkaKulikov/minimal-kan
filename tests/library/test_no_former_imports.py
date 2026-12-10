"""Guard: the library and bench-package tests do not import the former code.

The former modules (minimal_kan.core, minimal_kan.kan2, minimal_kan.bench / grant_bench, the frozen
mk_legacy copies, experiments/paper-ml/common, the former experiment scripts) are removed in phase 5;
the parity tests compare with golden fixtures instead (tests/library/data/golden/README.md).
tests/library/legacy and tests/library/legacy_wrappers test the former wrappers themselves and go with them.
"""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIBRARY_TESTS = ROOT / "tests" / "library"
SCOPES = [LIBRARY_TESTS, ROOT / "bench" / "tests"]
EXCLUDE = {LIBRARY_TESTS / name for name in ("legacy", "legacy_wrappers", "data")}
# the guard tests themselves list the former names as patterns (and self-test them)
GUARDS = {Path(__file__).name, "test_no_former_paths.py"}
FORMER = ("minimal_kan.core", "minimal_kan.kan2", "minimal_kan.bench", "mk_legacy", "gk_harness",
          "gk_targets", "common_e347", "common_e56", "run_e16_structure")
FORMER_PATHS = ("paper-ml/common", "\"paper-ml\", \"common\"", "experiments/kan2/scripts", "grant_bench")


def _files():
    for scope in SCOPES:
        for p in scope.rglob("*.py"):
            if not any(ex in p.parents for ex in EXCLUDE) and p.name not in GUARDS:
                yield p


def _former_imports(tree):
    for node in ast.walk(tree):
        names = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            names = [node.module] + ([f"{node.module}.{a.name}" for a in node.names])
        for n in names:
            if any(n == f or n.startswith(f + ".") for f in FORMER):
                yield n, node.lineno


def test_no_former_imports():
    bad = []
    for p in _files():
        for n, line in _former_imports(ast.parse(p.read_text(), str(p))):
            bad.append(f"{p.relative_to(ROOT)}:{line} imports {n}")
    assert not bad, "\n".join(bad)


def test_no_former_paths_in_code():
    """String paths into the former code (sys.path / load by path), docstrings and comments excluded."""
    bad = []
    for p in _files():
        tree = ast.parse(p.read_text(), str(p))
        docs = {id(n.body[0].value) for n in ast.walk(tree)
                if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and n.body
                and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docs:
                if any(f.replace('"', "") in node.value for f in ("paper-ml/common", "experiments/kan2/scripts")):
                    bad.append(f"{p.relative_to(ROOT)}:{node.lineno} {node.value!r}")
            if isinstance(node, ast.Call) and len(node.args) >= 3 and all(isinstance(a, ast.Constant)
                                                                          for a in node.args[-3:]):
                parts = [a.value for a in node.args[-3:]]
                if parts[1:] == ["paper-ml", "common"] or parts[:2] == ["paper-ml", "common"]:
                    bad.append(f"{p.relative_to(ROOT)}:{node.lineno} path {parts}")
    assert not bad, "\n".join(bad)


def test_guard_detects_a_former_import():
    src = "from minimal_kan.core import BasisConfig\nimport mk_legacy.kan2_layers as K\n"
    assert [n for n, _ in _former_imports(ast.parse(src))][:1] == ["minimal_kan.core"]
    assert any(n.startswith("mk_legacy") for n, _ in _former_imports(ast.parse(src)))
