"""Generator of the golden fixtures. It imports the former code (minimal_kan.core/kan2/bench, experiments/paper-ml)
and runs only at tag pre-cleanup-2026-11: ``git checkout pre-cleanup-2026-11 -- . && python make_golden.py``.
"""
"""Generator of the golden fixtures that replace the frozen former implementations (phase 5, S4).

Runs ONLY at the commit that introduced it (the former modules core, kan2, minimal_kan.bench.grant_bench,
experiments/paper-ml/common and tests/library/legacy/mk_legacy still present).  Every section mirrors the
"former" side of one parity test verbatim (same inputs, seeds, call order) and stores its outputs;
the rewritten tests compute the new side as before and compare with these values at the former
tolerances.  Usage: ``python tests/library/data/golden/make_golden.py`` from the repository root.
"""
import importlib.util
import json
import math
import os
import random
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[4]
LIB_OUT = ROOT / "tests" / "library" / "data" / "golden"
BENCH_OUT = ROOT / "tests" / "bench_pkg" / "data" / "golden"
sys.path.insert(0, str(ROOT / "tests" / "library" / "legacy"))
warnings.simplefilter("ignore")
DT = torch.float64
COMMIT = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()


class Store:
    def __init__(self, name, source):
        self.name, self.source, self.a, self.j = name, source, {}, {}

    def arr(self, k, v):
        if isinstance(v, torch.Tensor):
            v = v.detach().cpu().numpy()
        assert k not in self.a, k
        self.a[k] = np.asarray(v)

    def val(self, k, v):
        assert k not in self.j, k
        self.j[k] = v

    def save(self, out):
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / f"{self.name}.npz", **self.a)
        meta = {"generated_at_commit": COMMIT, "source": self.source, "torch": torch.__version__,
                "numpy": np.__version__, "values": self.j}
        with open(out / f"{self.name}.json", "w") as f:
            json.dump(meta, f, indent=1, sort_keys=True)
        print(f"{self.name}: {len(self.a)} arrays, {sum(v.size for v in self.a.values())} numbers, "
              f"{len(self.j)} scalar entries")


def load_file(rel, name):
    if name in sys.modules:
        return sys.modules[name]
    path = ROOT / rel
    sys.path.insert(0, str(path.parent))
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(path.parent))
    return mod


def _g(seed):
    return torch.Generator().manual_seed(seed)


# ------------------------------------------------------------------------------------------------
#  tests/library/nn/test_nn_equivalence.py  (former core layers/models and kan2 layers/models)
# ------------------------------------------------------------------------------------------------
def _xn(n_in, seed=0):
    return torch.rand(64, n_in, dtype=DT, generator=_g(seed)) * 2.4 - 1.2


def gen_nn():
    from minimal_kan import kan2
    from minimal_kan.core import BasisConfig, MinimalSplineKAN, MinimalSplineKANLayer
    from minimal_kan.core.init_schemes import InitConfig as CoreInit
    from mk_legacy import kan2_edge_spec as K2E
    from mk_legacy import kan2_layers as K2L
    S = Store("nn", "former minimal_kan.core MinimalSplineKANLayer/MinimalSplineKAN and the frozen "
                    "mk_legacy kan2_layers/kan2_edge_spec, inputs and seeds of test_nn_equivalence")
    for family, kw in [("B", {}), ("T", {"gamma": 2.0}), ("H", {"p": 1.5, "q": 1.5})]:
        for use_base in (False, True):
            for scheme in ("coef", "function"):
                old = MinimalSplineKANLayer(3, 2, BasisConfig(family, n=7, **kw), use_base=use_base,
                                            init=CoreInit(scheme=scheme, sigma=0.1))
                old.reset_parameters(_g(3))
                k = f"core_layer/{family}/{use_base}/{scheme}"
                S.arr(k + "/out", old(_xn(3)))
                S.arr(k + "/coef", old.coef)
                S.val(k + "/n_trainable", int(old.n_trainable()))
    cfgs = [BasisConfig("B", n=7), BasisConfig("T", n=7, gamma=2.0), BasisConfig("B", n=7)]
    for scheme in ("coef", "function"):
        old = MinimalSplineKANLayer(3, 2, cfgs, init=CoreInit(scheme=scheme, sigma=0.1))
        old.reset_parameters(_g(4))
        S.arr(f"core_hetero/{scheme}/out", old(_xn(3, 1)))
        S.val(f"core_hetero/{scheme}/n_trainable", int(old.n_trainable()))
    for use_base in (False, True):
        old = MinimalSplineKAN([2, 3, 1], BasisConfig("T", n=6, gamma=1.5), use_base=use_base,
                               init=CoreInit("coef", 0.1))
        old.reset_parameters(_g(7))
        k = f"core_model/{use_base}"
        S.arr(k + "/out", old(_xn(2, 2)))
        S.val(k + "/n_trainable", int(old.n_trainable()))
        S.val(k + "/n_spline_coefficients", int(old.n_spline_coefficients()))
        S.val(k + "/clip_keys", sorted(old.clip_fractions()))
    gens = {"Poly": kan2.Poly(), "Trig": kan2.Trig(2.0), "Hyp": kan2.Hyp(1.0, 2.0)}
    for gname, gen in gens.items():
        for residual in (False, True):
            for param in ("coef", "nodal"):
                old = K2L.KANLayer2(3, 2, K2E.EdgeSpec(gen, n=7, param=param), residual=residual)
                old.reset_parameters(_g(5))
                x = _xn(3, 3)
                k = f"kan2_layer/{gname}/{residual}/{param}"
                for d in (0, 1, 2):
                    S.arr(f"{k}/eval{d}", old._eval(x, d))
                S.val(k + "/n_trainable", int(old.n_trainable()))
                S.arr(k + "/coefficients", old.coefficients())
    gT, gB = kan2.Trig(1.5), kan2.Poly()
    M_old = [[K2E.EdgeSpec(gT, n=6), K2E.EdgeSpec(gB, n=5, param="nodal")],
             [K2E.EdgeSpec(gB, n=5, param="nodal"), K2E.EdgeSpec(gT, n=6)]]
    old = K2L.KANLayer2(2, 2, M_old, residual=True)
    old.reset_parameters(_g(6))
    x = _xn(2, 4)
    S.arr("kan2_matrix/out", old(x))
    old.init_from_function(torch.sin)
    S.arr("kan2_matrix/out_after_init", old(x))
    S.arr("kan2_matrix/edge_1_0_d1", old.edge_function(1, 0, torch.linspace(-1, 1, 33, dtype=DT), 1))
    old = K2L.KAN2([2, 4, 1], K2E.EdgeSpec(kan2.Trig(2.0), n=6), residual=[True, False])
    old.reset_parameters(_g(8))
    S.arr("kan2_model/out", old(_xn(2, 5)))
    S.val("kan2_model/n_trainable", int(old.n_trainable()))
    S.save(LIB_OUT)


# ------------------------------------------------------------------------------------------------
#  tests/library/baselines/test_bases_parity.py  (former competitor bases)
# ------------------------------------------------------------------------------------------------
def _tb(lo=-1.3, hi=1.3, n=97, seed=0):
    return lo + (hi - lo) * torch.rand(n, 3, generator=_g(seed), dtype=DT)


def gen_bases():
    from mk_legacy import bench_baseline_kan as OLD_BK
    from mk_legacy import core_competing_bases as OLD_CB
    from mk_legacy import gb_sparse_bspline as OLD_SB
    from mk_legacy import kan2_competitors as OLD_K2
    S = Store("baselines_bases", "frozen mk_legacy core_competing_bases/kan2_competitors/"
                                 "bench_baseline_kan/gb_sparse_bspline, inputs of test_bases_parity")
    for kind in ("fourier", "sine", "chebyshev"):
        for nb in (1, 2, 5, 8):
            for ab in ((-1.0, 1.0), (-0.5, 2.0)):
                old = OLD_CB._make_basis(kind, nb, *ab, DT)
                k = f"core_structured/{kind}/{nb}/{ab[0]}_{ab[1]}"
                S.arr(k + "/out", old(_tb()))
                S.val(k + "/n_basis", int(old.n_basis))
                S.val(k + "/clip_fraction", float(old.clip_fraction()))
    for deg in (0, 1, 4, 9):
        for d in (0, 1, 2):
            S.arr(f"kan2_cheb/{deg}/{d}", OLD_K2.ChebyshevBasis(deg, -0.5, 2.0).eval(_tb(-0.5, 2.0), d))
    for K in (1, 3, 6):
        for d in (0, 1, 2):
            old = OLD_K2.FourierBasis(K, 0.0, 3.0)
            S.arr(f"kan2_fourier/{K}/{d}", old.eval(_tb(0.0, 3.0), d))
            S.val(f"kan2_fourier/{K}/{d}/n_basis", int(old.n_basis))
    for m, width in ((2, None), (7, None), (7, 0.3)):
        for d in (0, 1, 2):
            S.arr(f"kan2_rbf/{m}/{width}/{d}", OLD_K2.GaussianRBFBasis(m, -1.0, 2.0, width).eval(_tb(-1.5, 2.5), d))
    for n in (1, 4, 11):
        for d in (0, 1, 2):
            old = OLD_K2.CubicBSplineBasis(n, 0.0, 1.0)
            S.arr(f"kan2_cubic/{n}/{d}", old.eval(_tb(-0.2, 1.2), d))
            S.val(f"kan2_cubic/{n}/{d}/n_basis", int(old.n_basis))
    for G, k in ((1, 1), (5, 3), (8, 2), (3, 4)):
        old = OLD_BK.BSplineBasis(G, k, -1.0, 2.0, DT)
        S.arr(f"bk_bspline/{G}/{k}/out", old(_tb(-1.5, 2.5)))
        S.val(f"bk_bspline/{G}/{k}/n_basis", int(old.n_basis))
        S.val(f"bk_bspline/{G}/{k}/clip_fraction", float(old.clip_fraction()))
    for k in (2, 3):
        for need_d in (True, False):
            o = OLD_SB.bspline_sparse(_tb(-1.4, 1.4), 7, k, -1.0, 1.0, need_d)
            key = f"bspline_sparse/{k}/{need_d}"
            S.arr(key + "/vals", o[0])
            S.arr(key + "/idx", o[2])
            if need_d:
                S.arr(key + "/dvals", o[1])
            S.val(key + "/d_is_none", o[1] is None)
    S.save(LIB_OUT)


# ------------------------------------------------------------------------------------------------
#  tests/library/baselines/test_layers_parity.py  (former competitor layers)
# ------------------------------------------------------------------------------------------------
def _xl(n_in, lo=-1.5, hi=1.5, n=41, seed=1):
    return lo + (hi - lo) * torch.rand(n, n_in, generator=_g(seed), dtype=DT)


def _store_layer(S, k, old, x):
    """Parameters, output, input gradient and parameter gradients of loss sum(y^2) (as _same_out_and_grad)."""
    names = [n for n, _ in old.named_parameters()]
    S.val(k + "/param_names", names)
    for n, p in old.named_parameters():
        S.arr(f"{k}/param/{n}", p)
    xo = x.clone().requires_grad_(True)
    yo = old(xo)
    S.arr(k + "/out", yo)
    yo.pow(2).sum().backward()
    S.arr(k + "/xgrad", xo.grad)
    for n, p in old.named_parameters():
        S.arr(f"{k}/grad/{n}", p.grad)


def gen_layers():
    from mk_legacy import bench_baseline_kan as OLD_BK
    from mk_legacy import core_competing_bases as OLD_CB
    from mk_legacy import gb_edges_own as OLD_EO
    from mk_legacy import gb_sparse_bspline as OLD_SB
    from mk_legacy import kan2_competitor_nets as OLD_KN
    from mk_legacy import kan2_competitors as OLD_K2
    C = load_file("experiments/paper-ml/T-ML-12c/compute12c.py", "_old_compute12c")
    S = Store("baselines_layers", "frozen mk_legacy competitor layers + experiments/paper-ml/T-ML-12c/"
                                  "compute12c.ChebVecLayer, inputs and seeds of test_layers_parity")
    for kind in ("fourier", "sine", "chebyshev"):
        for use_base in (False, True):
            old = OLD_CB.StructuredKAN([2, 3, 1], kind, 6, -1.0, 2.0, use_base=use_base)
            old.reset_parameters(_g(7))
            k = f"structured_kan/{kind}/{use_base}"
            _store_layer(S, k, old, _xl(2, -1.3, 2.3))
            S.val(k + "/n_trainable", int(old.n_trainable()))
            S.val(k + "/n_spline_coefficients", int(old.n_spline_coefficients()))
            S.val(k + "/clip_keys", sorted(old.clip_fractions()))
            S.arr(k + "/edge0", old.layer_edge_functions(0, torch.linspace(-1.0, 2.0, 9, dtype=DT)))
    old = OLD_CB.StructuredKAN([2, 2, 1], "chebyshev", 5, share_basis=False)
    old.reset_parameters(_g(3))
    _store_layer(S, "structured_unshared", old, _xl(2))
    S.val("structured_unshared/clip_keys", sorted(old.clip_fractions()))
    for use_base in (True, False):
        for G, kk in ((5, 3), (4, 2)):
            old = OLD_BK.BSplineKAN([2, 3, 1], G, kk, -1.0, 1.0, use_base=use_base)
            old.reset_parameters(_g(11))
            k = f"bspline_kan/{use_base}/{G}/{kk}"
            _store_layer(S, k, old, _xl(2))
            S.val(k + "/n_trainable", int(old.n_trainable()))
            S.val(k + "/clip_fractions", {str(a): float(b) for a, b in old.clip_fractions().items()})
            S.val(k + "/describe", old.cfg.describe())
    for n_in, ln in ((2, None), (3, None), (3, False)):
        for base in (True, False):
            torch.manual_seed(5)
            old = OLD_EO.RBFLayer(n_in, 4, 6, 0.8, (-2.0, 2.0), base, ln)
            _store_layer(S, f"rbf/{n_in}/{ln}/{base}", old, _xl(n_in, -2.5, 2.5))
    for use_tanh in (True, False):
        for deg in (1, 5):
            torch.manual_seed(9)
            old = OLD_EO.ChebLayer(3, 2, deg, 1.5, use_tanh, 0.7)
            _store_layer(S, f"cheb/{use_tanh}/{deg}", old, _xl(3, -1.2, 1.2))
    for smooth in (True, False):
        torch.manual_seed(13)
        old = OLD_EO.FourierLayer(3, 2, 4, 1.7, smooth)
        _store_layer(S, f"fourier/{smooth}", old, _xl(3))
    torch.manual_seed(17)
    old = C.ChebVecLayer(3, 1, 6)
    _store_layer(S, "cheb_vec", old, _xl(3, -0.9, 0.9))
    for kk in (2, 3):
        torch.manual_seed(19)
        old = OLD_SB.SparseBSplineLayer(3, 2, 6, kk)
        _store_layer(S, f"sparse_bspline/{kk}", old, _xl(3, -1.2, 1.2))
        with torch.no_grad():
            S.arr(f"sparse_bspline/{kk}/out_nograd", old(_xl(3)))
    cases = {"cheb": OLD_K2.ChebyshevBasis(4),
             "fourier2": [OLD_K2.FourierBasis(2, -1.0, 1.0), OLD_K2.FourierBasis(2, 0.0, 2.0)]}
    for name, basis_old in cases.items():
        old = OLD_KN.BasisKANLayer(2, 3, basis_old, init_scale=0.2, seed=4)
        for p in range(2):
            S.arr(f"basis_kan/{name}/coeffs{p}", old.coeffs[p])
        S.val(f"basis_kan/{name}/n_params", int(old.n_params()))
        x = _xl(2, -1.0, 1.0)
        for d in (0, 1, 2):
            S.arr(f"basis_kan/{name}/out{d}", old(x, d))
    S.save(LIB_OUT)


# ------------------------------------------------------------------------------------------------
#  tests/library/baselines/test_mlp_and_external.py
# ------------------------------------------------------------------------------------------------
def _xm(n_in, n=23, seed=2):
    return torch.randn(n, n_in, generator=_g(seed), dtype=DT)


def gen_mlp():
    from mk_legacy import gb_edges_own as OLD_EO
    from mk_legacy import kan2_competitor_nets as OLD_KN
    T = load_file("experiments/paper-ml/T-ML-13/t13core.py", "_old_t13core")
    S = Store("baselines_mlp", "frozen mk_legacy kan2_competitor_nets/gb_edges_own MLP + "
                               "experiments/paper-ml/T-ML-13/t13core, inputs of test_mlp_and_external")
    for act in ("tanh", "relu", "silu", "gelu"):
        for tag, Old in (("kan2", OLD_KN.MLP), ("gb", OLD_EO.MLP)):
            torch.manual_seed(21)
            old = Old([3, 8, 8, 2], act)
            k = f"mlp/{act}/{tag}"
            S.val(k + "/param_names", [n for n, _ in old.named_parameters()])
            for n, p in old.named_parameters():
                S.arr(f"{k}/param/{n}", p)
            S.arr(k + "/out", old(_xm(3)))
            S.val(k + "/n_params", sum(p.numel() for p in old.parameters()))
    torch.manual_seed(23)
    old = T.MLP(4, 2, 7, "silu")
    S.arr("t13/out", old(_xm(4)))
    S.val("t13/n_params", int(T.n_params(old)))
    S.val("t13/mlp_param_count", int(T.mlp_param_count(4, 2, 7)))
    for c in ((1, 1, 1, 5), (3, 2, 3, 17)):
        S.val(f"count/kan2/{c}", int(OLD_KN.mlp_param_count(*c)))
        S.val(f"count/gb/{c}", int(OLD_EO.mlp_param_count(*c)))
    for budget in (10, 97, 513, 4000):
        S.val(f"width_kan2/{budget}", list(OLD_KN.mlp_width_for_budget(2, 1, 2, budget)))
        S.val(f"width_t13/{budget}", int(T.mlp_width(2, 2, budget)))
    from mk_legacy import gb_edges_ext as OLD_EXT
    prev = torch.get_default_dtype()
    torch.set_default_dtype(DT)
    try:
        for base in (True, False):
            x = _xm(2).clamp(-1, 1)
            torch.manual_seed(29)
            old = OLD_EXT.EffKANNet([2, 3, 1], 5, base=base)
            S.arr(f"ext/effkan/{base}/out", old(x))
            torch.manual_seed(31)
            old = OLD_EXT.PykanNet([2, 3, 1], 5, base=base)
            S.arr(f"ext/pykan/{base}/out", old(x))
            S.val(f"ext/pykan/{base}/n_params", sum(p.numel() for p in old.parameters()))
    finally:
        torch.set_default_dtype(prev)
    S.save(LIB_OUT)


# ------------------------------------------------------------------------------------------------
#  tests/library/basis + tests/library/fit  (former core / kan2 basis, lsq, qi, shape)
# ------------------------------------------------------------------------------------------------
def gen_basis_fit():
    from minimal_kan import basis as MB
    from minimal_kan.core import BasisConfig
    from minimal_kan.core import MinimalSplineBasis as CoreBasis
    from minimal_kan.core import shape_estimation as CSE
    from minimal_kan.core.generating_local import make_generating_stable
    from minimal_kan.core.lsq_fit import lsq_fit_edge as core_lsq_fit_edge
    from minimal_kan.core.shape_derivative import dbasis_dshape as core_dbasis_dshape
    from minimal_kan.kan2 import lsq as K2L
    from minimal_kan.kan2 import qi as K2Q
    S = Store("basis_fit", "former minimal_kan.core MinimalSplineBasis / lsq_fit / shape_estimation / "
                           "shape_derivative and minimal_kan.kan2 lsq / qi, inputs of test_basis_package, "
                           "test_fit_lsq_qi, test_fit_refine_shape")
    t = torch.linspace(-1.0, 1.0, 401, dtype=DT)
    for family, kw in [("B", {}), ("T", {"gamma": 3.0}), ("T", {"gamma": 1e-3}), ("H", {"p": 2.0, "q": 2.0}),
                       ("EP", {"l1": -2.0, "l2": 1.0}), ("ET", {"mu": 0.5, "gamma": 2.5})]:
        S.arr(f"core_basis/{family}/{json.dumps(kw, sort_keys=True)}", CoreBasis(BasisConfig(family, n=8, **kw)).basis(t))

    def target(tt):
        return torch.sin(3.0 * tt) + 0.3 * torch.exp(tt)
    for fam, kw in [("B", {}), ("T", {"gamma": 1.7}), ("H", {"p": 0.8, "q": 0.8})]:
        old = core_lsq_fit_edge(BasisConfig(fam, 12, **kw), target, n_fit=801, n_eval=2001)
        S.arr(f"core_lsq/{fam}/coef", old.coef)
        S.val(f"core_lsq/{fam}", {"rmse": float(old.rmse), "linf": float(old.linf), "gate_ok": bool(old.gate_ok),
                                  "n_basis": int(old.n_basis)})
    B = MB.MinimalSplineBasis.uniform(10, 0.0, 2.0, MB.LocalTrig(1.3))
    rng = np.random.default_rng(0)
    tt = np.sort(rng.uniform(0.0, 2.0, 300))
    y = np.cos(2.0 * tt) + 0.1 * tt ** 2
    w = rng.uniform(0.5, 1.5, 300)
    c, r = K2L.fit_edge(B, tt, y, weights=w)
    S.arr("kan2_fit_edge/coef", c)
    S.val("kan2_fit_edge/rmse", float(r))
    te = np.linspace(0.0, 2.0, 51)
    for d in (0, 1, 2):
        S.arr(f"kan2_evaluate/{d}", K2L.evaluate(B, c, te, d))
    B = MB.MinimalSplineBasis.uniform(24, 0.0, 1.0, MB.Poly())
    colloc = torch.linspace(0.0, 1.0, 97, dtype=DT)
    old = K2L.solve_linear_ode(B, lambda s: (torch.ones_like(s), torch.zeros_like(s), -torch.ones_like(s)),
                               lambda s: (1.0 + math.pi ** 2) * torch.sin(math.pi * s), colloc,
                               [(0.0, 0, 0.0), (1.0, 0, 0.0)])
    S.arr("kan2_ode/coeffs", old["coeffs"])
    S.val("kan2_ode/rest", {k: (float(v) if isinstance(v, (float, np.floating)) else v)
                            for k, v in old.items() if k != "coeffs"})
    B = MB.MinimalSplineBasis.uniform(9, -1.0, 1.0, MB.LocalTrig(1.1))
    for kind in ("theta", "schoenberg", "interp", "nodes"):
        q = K2Q.make_qi(kind, B)
        S.arr(f"kan2_qi/{kind}/points", q.points())
        S.arr(f"kan2_qi/{kind}/matrix", q.matrix())
    for lo, hi, v in [(1e-2, 3.0, 0.4), (0.1, 2.0, 1.9)]:
        old = CSE.BoundedShape(v, CSE.ShapeRange(lo, hi))
        S.arr(f"bounded/{lo}_{hi}_{v}/theta", old.theta.detach())
        S.val(f"bounded/{lo}_{hi}_{v}", {"value": float(old()), "edge_proximity": float(old.edge_proximity())})
    for fam, lam_h in [("T", 0.3), ("T", 2.5), ("H", 0.05), ("H", 1.2)]:
        n, h = 10, 0.2
        lam = lam_h / h
        kw = {"gamma": lam} if fam == "T" else {"p": lam, "q": lam}
        cfg = BasisConfig(fam, n, trainable_shape=True, **kw)
        gen = CSE.make_reparam_generating(cfg)
        ob = CoreBasis(cfg, gen)
        ts = torch.linspace(-1.0, 1.0, 301, dtype=DT)
        k = f"reparam/{fam}/{lam_h}"
        S.arr(k + "/basis0", ob.basis(ts))
        S.arr(k + "/basis1", ob.basis(ts, 1))
        S.arr(k + "/grad_theta", torch.autograd.grad(ob.basis(ts).pow(2).sum(), gen.bounded.theta)[0])
    for fam, val, name in [("T", 0.5, "gamma"), ("T", 2.0, "gamma"), ("H", 0.7, "kappa"), ("H", 2.0, "kappa")]:
        for deriv in (0, 1):
            ts = torch.linspace(-0.97, 0.97, 41, dtype=DT)
            kw = {"gamma": val} if fam == "T" else {"p": val, "q": val}
            cfg = BasisConfig(fam, 10, trainable_shape=True, **kw)
            ob = CoreBasis(cfg) if fam == "T" else CoreBasis(cfg, make_generating_stable(cfg))
            S.arr(f"dshape/{fam}/{val}/{deriv}", core_dbasis_dshape(ob, ts, name, deriv))
    S.save(LIB_OUT)


# ------------------------------------------------------------------------------------------------
#  tests/bench_pkg: former stats / targets / training loops (experiments/paper-ml/common, grant_bench)
# ------------------------------------------------------------------------------------------------
def _samples():
    rng = random.Random(7)
    s = [[math.exp(rng.gauss(0, 0.6)) for _ in range(n)] for n in (0, 1, 3, 5, 6, 9, 12, 20, 40)]
    s += [[1.0, 1.0, 2.0, 0.5], [3.0] * 12, [0.5] * 6 + [2.0] * 6, [1.1, float("nan"), 0.9, 2.0]]
    return s, rng


def _js(v):
    """JSON-safe copy (tuples -> lists, nan kept as the string 'nan')."""
    if isinstance(v, dict):
        return {str(k): _js(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_js(x) for x in v]
    if isinstance(v, float) and v != v:
        return "nan"
    if isinstance(v, (np.floating, np.integer)):
        return _js(v.item())
    return v


def gen_stats_targets():
    from minimal_kan.bench.grant_bench import stats as GS
    G = load_file("experiments/paper-ml/common/gk_harness.py", "_g_gk_harness")
    GT = load_file("experiments/paper-ml/common/gk_targets.py", "_g_gk_targets")
    S = Store("stats_targets", "former experiments/paper-ml/common/gk_harness + gk_targets and "
                               "minimal_kan.bench.grant_bench.stats, samples of test_stats_targets")
    samples, rng = _samples()
    S.val("samples", _js(samples))
    for i, r in enumerate(samples):
        logs = [math.log(x) for x in r if x > 0]
        S.val(f"gk/{i}", _js({"sign_test": G.sign_test(logs), "median_ci_sign": G.median_ci_sign(r),
                               "prob_superiority": G.prob_superiority(r), "outcome": G.outcome(r)}))
        if all(math.isfinite(x) for x in r):
            S.val(f"gs/{i}", _js({"sign_test": GS.sign_test(r), "median_ci_sign": GS.median_ci_sign(r)}))
    S.val("min_wins", [G.min_wins_sign_test(n) for n in range(30)])
    holm = []
    for _ in range(50):
        p = [rng.random() * 0.1 for _ in range(rng.randint(1, 8))]
        holm.append({"p": p, "holm": _js(GS.holm(p))})
    S.val("holm", holm)
    for name in ["f_T", "f_Tdelta", "f_H", "f_EP", "f_ET", "runge", "mixed", "sep2d_harm", "comp2d_et",
                 "add2d_tet", "f_T+0.05", "f_T-0.10"]:
        b = GT.get_target(name)
        x = torch.rand(64, b.d, dtype=DT, generator=_g(1)) * 2 - 1
        S.val(f"target/{name}", {"d": int(b.d), "scale": float(b.scale), "formula": b.formula})
        S.arr(f"target/{name}/value", b(x))
        S.arr(f"target/{name}/grad", b.grad(x))
    S.save(BENCH_OUT)


TRAIN_KEYS = ("epochs_to", "epochs_to_ext", "stopped_at", "best_epoch", "rmse_test", "rmse_train",
              "rmse_test_final", "rmse_train_final", "diverged", "best_upto")


def gen_training():
    G = load_file("experiments/paper-ml/common/gk_harness.py", "_g_gk_harness")
    GT = load_file("experiments/paper-ml/common/gk_targets.py", "_g_gk_targets")
    from minimal_kan.bench.grant_bench import train as GBT
    # The parity under test is the TRAINING LOOP (former gk_harness.train_tol vs training.train on one and the
    # same model).  The model is built by the library (suites.synthetic_tml.model_for, the port of the
    # former gk_harness.build_model) so that the test can build the identical model after the former code
    # is removed; the former loop runs on it here.
    from minimal_kan_bench.suites.synthetic_tml import model_for
    S = Store("training", "former experiments/paper-ml/common/gk_harness.train_tol/make_data run on models of "
                          "minimal_kan_bench.suites.synthetic_tml.model_for, and the former "
                          "minimal_kan.bench.grant_bench.train.run_job, cases of test_training")
    for variant, target, stop_tol in [("T", "f_T", 1e-12), ("B", "runge", 1e-12), ("cheb", "f_H", None),
                                      ("H", "f_H", 0.05)]:
        data = G.make_data(GT.get_target(target), 200, 300)
        k = f"tol/{variant}/{target}/{stop_tol}"
        for i, a in enumerate(data):
            S.arr(f"{k}/data{i}", a)
        m = model_for(variant, [1, 1], 6)
        r = G.train_tol(m, data, seed=3, cap=200, extend_to=260, check_every=20, tols=(1e-2, 1e-12),
                        stop_tol=stop_tol, metric="test", slices=(60,))
        S.val(k, _js({**{kk: r[kk] for kk in TRAIN_KEYS}, "rmse_test_at_cap": r["rmse_test_at_cap"],
                      "curve": [list(c) for c in r["curve"]]}))
        for n, v in m.state_dict().items():
            S.arr(f"{k}/state/{n}", v)
        S.val(k + "/state_names", list(m.state_dict()))
    data = G.make_data(GT.get_target("f_ET"), 150, 200)
    m = model_for("ET", [1, 1], 5)
    r = G.train_tol(m, data, seed=1, cap=120, check_every=10, tols=(1e-3,), stop_tol=None, metric="train")
    S.val("train_metric", _js({kk: r[kk] for kk in ("epochs_to", "stopped_at", "best_epoch", "rmse_test",
                                                       "rmse_train")}))
    prev = torch.get_default_dtype()
    torch.set_default_dtype(DT)
    try:
        job = {"method": "mlp", "cfg": {"act": "silu", "depth": 1}, "target": "a1", "P": 40, "seed": 2,
               "epochs": [30, 60], "lr": 1e-2, "phase": "refit"}
        rec = GBT.run_job(dict(job))
        assert rec["status"] == "ok", rec
        d = GBT.make_data("a1")
        for k in ("x_all", "y_all", "x_val", "y_val", "x_te", "y_te"):
            S.arr(f"run_job/data/{k}", d[k])
        S.val("run_job/record", _js({k: rec[k] for k in rec if k not in ("wall_s", "s_per_epoch")}))
    finally:
        torch.set_default_dtype(prev)
    S.save(BENCH_OUT)


# ------------------------------------------------------------------------------------------------
#  tests/bench_pkg: T-ML-12 lattice/targets/edge columns (grant_bench) and E0/E4/E5/E16 targets (paper-ml/common)
# ------------------------------------------------------------------------------------------------
EDGE_CASES = [("ms", {"family": "B"}), ("ms", {"family": "T", "gamma": 4.5}), ("ms", {"family": "H", "p": 3.0}),
              ("ms", {"family": "EP", "l1": -1.0, "l2": -3.0}), ("ms", {"family": "ET", "mu": 0.5, "gamma": 1.0}),
              ("bspl", {"k": 3}), ("cheb", {}), ("fourier", {"period": 2.1}), ("rbf", {"width_ratio": 0.75})]


def edge_key(kind, shape, K):
    return f"{kind}/{json.dumps(shape, sort_keys=True)}/{K}"


def gen_tml12():
    from minimal_kan.bench.grant_bench import edges12_stable as OE
    from minimal_kan.bench.grant_bench import lattice12 as OL
    from minimal_kan.bench.grant_bench import targets12 as OT
    from minimal_kan_bench.lsq import edges as NE
    S = Store("tml12", "former minimal_kan.bench.grant_bench lattice12/targets12/edges12_stable, inputs of "
                       "test_param_efficiency (edge columns: every 7th point of t = linspace(-1, 1, 1001))")
    S.val("PHI_STAGE1", _js(OL.PHI_STAGE1))
    S.val("STAGE1_AXIS", _js(OL.STAGE1_AXIS))
    S.val("MULT", _js(OL.MULT))
    S.val("DELTA2", _js(OL.DELTA2))
    S.val("r9_names", list(OT.r9_names()))
    X = np.random.default_rng(0).uniform(-1, 1, size=(500, 2))
    for n in OT.r9_names():
        tg = OT.get(n)
        S.val(f"target/{n}", _js({"scale": tg.scale, "sig": tg.sig, "dim": tg.dim}))
        S.arr(f"target/{n}/value", tg(X[:, :tg.dim]))
        a = OT.sample(n, 50, 1001)
        S.arr(f"target/{n}/sample_x", a[0])
        S.arr(f"target/{n}/sample_y", a[1])
    t = np.linspace(-1.0, 1.0, 1001)
    for kind, shape in EDGE_CASES:
        for K in (8, 33, 130):
            K = NE.feasible_K(kind, K)
            S.arr("edge/" + edge_key(kind, shape, K), OE.features(OE.spec(kind, K, a=-1.1, b=1.1, **shape), t)[::7])
    S.save(BENCH_OUT)


def gen_e_targets():
    common = load_file("experiments/paper-ml/common/common.py", "_g_common")
    e347 = load_file("experiments/paper-ml/common/common_e347.py", "_g_common_e347")
    e56 = load_file("experiments/paper-ml/common/common_e56.py", "_g_common_e56")
    sys.path.insert(0, str(ROOT / "experiments" / "paper-ml" / "common"))
    try:
        e16 = load_file("experiments/paper-ml/E16/scripts/run_e16_structure.py", "_g_run_e16")
    finally:
        sys.path.pop(0)
    from minimal_kan.core.targets import get_target
    S = Store("e_targets", "former normalised targets of experiments/paper-ml/common (common.normalized/"
                           "edge_fn, common_e347.normalize_target(core.targets.get_target), common_e56.normalized) "
                           "and E16/scripts/run_e16_structure.target_of, inputs of the E0/E4/E5/E16 target tests")
    u = torch.linspace(-1.0, 1.0, 1001, dtype=DT)
    S.val("E0_names", list(common.TARGETS_1D))
    for nm in common.TARGETS_1D:
        old = common.normalized(nm)
        S.val(f"E0/{nm}/scale", float(old.scale))
        S.arr(f"E0/{nm}/edge", common.edge_fn(old)(u))
    x = torch.rand(300, 1, generator=_g(5), dtype=DT)
    for nm in ("poly1d", "harm1d", "exp1d", "mixed1d"):
        S.arr(f"E4/{nm}", e347.normalize_target(get_target(nm), 1.0)(x))
    g = _g(5)
    S.val("E5_names", list(e56.TARGETS_MD))
    for nm in e56.TARGETS_MD:
        old = e56.normalized(nm)
        xx = torch.rand(300, old.d, generator=g, dtype=DT)
        S.arr(f"E5/{nm}/x", xx)
        S.arr(f"E5/{nm}/value", old(xx))
        S.val(f"E5/{nm}", {"scale": float(old.scale), "structure": old.structure, "matched": old.matched})
    g = _g(5)
    S.val("E16_names", list(e16.TARGETS_E16))
    for nm in e16.TARGETS_E16:
        old = e16.target_of(nm)
        xx = torch.rand(300, old.d, generator=g, dtype=DT)
        S.arr(f"E16/{nm}/x", xx)
        S.arr(f"E16/{nm}/value", old(xx))
        S.val(f"E16/{nm}", {"scale": float(old.scale), "structure": old.structure, "matched": old.matched,
                            "formula": old.formula})
    S.save(BENCH_OUT)


if __name__ == "__main__":
    wanted = set(sys.argv[1:])
    for fn in (gen_nn, gen_bases, gen_layers, gen_mlp, gen_basis_fit, gen_stats_targets, gen_training,
               gen_tml12, gen_e_targets):
        if not wanted or fn.__name__ in wanted:
            fn()
