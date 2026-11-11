"""Pilot migration of T-ML-12 to the bench (experiments/param-efficiency).

* the ported lattice, targets, analysis and tables equal the former modules / stored files (former
  grant_bench lattice12 / targets12 / edges12_stable as a golden fixture, tests/bench_pkg/data/golden/tml12.*);
* edge columns on the library agree with the former core-based columns to rounding;
* ``mkbench analyse`` on the stored raw rows reproduces the published tables byte for byte (after the
  one-line ``% GENERATED`` header) and the stored analysis JSON exactly;
* a small resample (two cheap nodes) reproduces the stored rows: same chosen configuration and eps
  indicators, final RMSE within rel 1e-6.
"""
import json
import os
import warnings

import numpy as np
import pytest

from minimal_kan_bench import load_config
from minimal_kan_bench.cli import main as mkbench
from minimal_kan_bench.compare import compare_json
from minimal_kan_bench.lsq import analysis as AN
from minimal_kan_bench.lsq import edges as NE
from minimal_kan_bench.lsq import lattice as NL
from minimal_kan_bench.lsq import region as RG
from minimal_kan_bench.lsq import sweep as ML
from minimal_kan_bench.lsq import tables as TB
from minimal_kan_bench.lsq import targets as NT

from ._golden import load

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EXP = os.path.join(ROOT, "experiments", "param-efficiency")
OLD = os.path.join(ROOT, "experiments", "paper-ml", "T-ML-12")
RAW = os.path.join(OLD, "raw", "L", "full.jsonl")
TABLES = ("tml12_hb.tex", "tml12_hg.tex", "tml12_superseded.tex")

pytestmark = pytest.mark.skipif(not os.path.isfile(RAW), reason="stored T-ML-12 raw rows not present")


def _rows():
    return [json.loads(ln) for ln in open(RAW)]


def test_config_valid_and_alias():
    cfg = load_config(EXP)
    assert cfg.name == "param-efficiency" and "T-ML-12" in cfg.aliases
    assert cfg.task == "lsq-sweep" and cfg.budget is None
    assert [m.key for m in cfg.methods] == ["phi_hat", "B", "bspl3", "cheb", "fourier", "fourier_per", "rbf"]
    assert len(cfg.targets) == 24


def _js(v):
    if isinstance(v, dict):
        return {str(k): _js(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_js(x) for x in v]
    return v


def test_lattice_and_targets_equal_former_modules():
    A, V = load("tml12")
    assert _js(NL.PHI_STAGE1) == V["PHI_STAGE1"] and _js(NL.STAGE1_AXIS) == V["STAGE1_AXIS"]
    assert _js(NL.MULT) == V["MULT"] and _js(NL.DELTA2) == V["DELTA2"]
    assert list(NT.r9_names()) == V["r9_names"]
    X = np.random.default_rng(0).uniform(-1, 1, size=(500, 2))
    for n in NT.r9_names():
        tg, old = NT.get(n), V[f"target/{n}"]
        assert tg.dim == old["dim"] and tg.scale == old["scale"] and _js(tg.sig) == old["sig"]
        assert np.array_equal(tg(X[:, :tg.dim]), A.np(f"target/{n}/value"))
        a = NT.sample(n, 50, 1001)
        assert np.array_equal(a[0], A.np(f"target/{n}/sample_x")) and np.array_equal(a[1], A.np(f"target/{n}/sample_y"))


@pytest.mark.parametrize("kind, shape", [
    ("ms", {"family": "B"}), ("ms", {"family": "T", "gamma": 4.5}), ("ms", {"family": "H", "p": 3.0}),
    ("ms", {"family": "EP", "l1": -1.0, "l2": -3.0}), ("ms", {"family": "ET", "mu": 0.5, "gamma": 1.0}),
    ("bspl", {"k": 3}), ("cheb", {}), ("fourier", {"period": 2.1}), ("rbf", {"width_ratio": 0.75})])
def test_edge_columns_agree_with_former(kind, shape):
    warnings.simplefilter("ignore")
    A, _ = load("tml12")
    t = np.linspace(-1.0, 1.0, 1001)
    for K in (8, 33, 130):
        K = NE.feasible_K(kind, K)
        a = A.np(f"edge/{kind}/{json.dumps(shape, sort_keys=True)}/{K}")      # former columns, every 7th point
        b = NE.features(NE.spec(kind, K, a=-1.1, b=1.1, **shape), t)[::7]
        assert a.shape == b.shape and np.max(np.abs(a - b)) <= 1e-12


def test_analysis_reproduces_stored_json():
    stored = json.load(open(os.path.join(OLD, "raw", "L", "full-analysis.json")))
    # the analysis recomputes condition numbers from the stored cells: equal to the last bit only on the same BLAS
    assert compare_json(stored, AN.analyse(_rows()), rtol=1e-12) == []


def test_mkbench_analyse_reproduces_published_tables(tmp_path, monkeypatch):
    from minimal_kan_bench import cli
    res = cli._analyse_to(EXP, str(tmp_path))
    assert res["kind"] == "lsq-sweep" and res["n_nodes"] == 1870
    for name in TABLES:
        new = open(tmp_path / "tables" / name).read().split("\n", 1)
        old = open(os.path.join(OLD, "tables", name)).read().split("\n", 1)
        assert new[0] == TB.HEADER.rstrip("\n") and new[1] == old[1], name
    assert mkbench(["verify", EXP]) == 0


@pytest.mark.parametrize("target, method, P", [("c_hk_mid", "B", 48), ("g_low", "cheb", 24)])
def test_resample_two_nodes(target, method, P):
    warnings.simplefilter("ignore")
    old = next(r for r in _rows() if (r["target"], r["method"], r["P_budget"]) == (target, method, P))
    sel = ML.select(method, target, P)
    fin = ML.final(target, P, sel, extra=RG.extra_for(NT.get(target)))
    assert sel["chosen_desc"] == old["chosen"] and sel["K"] == old["K"] and sel["K_eff"] == old["K_eff"]
    for a, b in zip(old["final"], fin):
        assert a["status"] == b["status"] == "ok"
        assert abs(a["rmse"] - b["rmse"]) <= 1e-6 * max(a["rmse"], b["rmse"])
        assert (a["rmse"] <= 1e-5) == (b["rmse"] <= 1e-5) and (a["rmse"] <= 1e-3) == (b["rmse"] <= 1e-3)
