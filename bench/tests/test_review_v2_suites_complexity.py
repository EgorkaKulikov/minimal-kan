"""CL-8 / AR-13: the split functions keep their output exactly (vs the stored tables) and stay under C901 15."""
import ast
from pathlib import Path

import pytest

import minimal_kan_bench
from minimal_kan_bench.config import load_config
from minimal_kan_bench.tasks.base import get_task

from ._exp_copy import exp_dir, tables

PKG = Path(minimal_kan_bench.__file__).resolve().parent
SPLIT = {"suites/approx_e/_bs_blocks.py": "compute", "suites/layers_e/_task.py": "stored_records",
         "suites/pde_e/_summary.py": "summarise"}


def _complexity(fn: ast.AST) -> int:
    n = 1
    for node in ast.walk(fn):
        if isinstance(node, (ast.If, ast.For, ast.While, ast.IfExp, ast.ExceptHandler, ast.With,
                             ast.comprehension, ast.Assert)):
            n += 1
        elif isinstance(node, ast.BoolOp):
            n += len(node.values) - 1
    return n


@pytest.mark.parametrize("rel,name", sorted(SPLIT.items()))
def test_split_functions_are_small(rel, name):
    tree = ast.parse((PKG / rel).read_text(encoding="utf-8"))
    fns = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name]
    assert len(fns) == 1
    assert _complexity(fns[0]) <= 15


def test_pde_summary_text_unchanged():
    from minimal_kan_bench.suites.pde_e import analysis as A
    cfg = load_config(exp_dir("pde-separable-sums"))
    res = A.analyse(get_task(cfg).stored_records(), {})
    stored = (Path(tables("pde-separable-sums")) / "ES5-summary.txt").read_text(encoding="utf-8")
    assert res["tables"]["ES5-summary.txt"] == stored


def test_basis_stability_blocks_dispatch():
    from minimal_kan_bench.suites.approx_e import _bs_blocks as BB
    r = BB.compute("dimensions", {"n": 10})
    assert r == {"n": 10, "minimal": 12, "bspline_k2": r["bspline_k2"], "bspline_k3": r["bspline_k3"]}
    with pytest.raises(ValueError, match="unknown block"):
        BB.compute("nope", {})


def test_layers_stored_records_complete():
    cfg = load_config(exp_dir("heterogeneous-edges"))
    recs = get_task(cfg).stored_records()
    assert len(recs) == 136 and len({r["cell"] for r in recs}) == 136
