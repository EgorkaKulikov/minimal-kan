"""minimal_kan.basis: one hierarchy, mpmath reference, refinement nesting, gradients, rejections,
agreement with core and kan2."""
import math

import pytest
import torch

from minimal_kan import basis as MB
from minimal_kan.basis import reference as R
from minimal_kan.core import BasisConfig
from minimal_kan.core import MinimalSplineBasis as CoreBasis

DT = torch.float64
X = torch.linspace(-1.0, 1.0, 9, dtype=DT)
H = 0.25
KS = [k for k in range(8) for _ in (0.0, 0.3, 0.8)]
TS = [float(X[k] + s * H) for k in range(8) for s in (0.0, 0.3, 0.8)]


def _rel(fam, par, gen, deriv=0):
    W = MB.MinimalSplineBasis(X, gen).eval_on(torch.tensor(TS, dtype=DT), torch.tensor(KS), deriv)
    ref = torch.tensor(R.basis_values(fam, par, X.tolist(), KS, TS, deriv), dtype=DT)
    return float((W - ref).abs().max() / ref.abs().max())


CASES = [("B", (), MB.Poly())]
CASES += [("T", (gh / H,), MB.Trig(gh / H)) for gh in (1e-4, 1.0, 5.0)]
CASES += [("T", (gh / H,), MB.LocalTrig(gh / H)) for gh in (1e-6, 1e-2, 3.0)]
CASES += [("H", (kh / H, kh / H), MB.Hyp(kh / H, kh / H)) for kh in (1e-3, 10.0, 100.0)]
CASES += [("H", (kh / H, kh / H), MB.LocalHyp(kh / H)) for kh in (1e-6, 1.0)]
CASES += [("H", (0.5 * qh / H, qh / H), MB.Hyp(0.5 * qh / H, qh / H)) for qh in (1e-3, 5.0, 50.0)]
CASES += [("EP", (1.0, 3.0), MB.ExpPair(1.0, 3.0)), ("EP", (5.0, 40.0), MB.ExpPair(5.0, 40.0))]
CASES += [("TE", (2.0,), MB.TExp(2.0)), ("ET", (0.5, 2.5), MB.ExpTrig(0.5, 2.5))]
CASES += [("EP", (2.0, -1.0), MB.ExpRates(-2.0, 1.0)), ("ET", (0.5, 2.5), MB.DampedTrig(0.5, 2.5))]


@pytest.mark.reference
@pytest.mark.parametrize("deriv", (0, 1))
@pytest.mark.parametrize("fam,par,gen", CASES, ids=lambda c: getattr(c, "family", None) or str(c))
def test_all_families_vs_mpmath(fam, par, gen, deriv):
    assert _rel(fam, par, gen, deriv) <= 1e-12


@pytest.mark.parametrize("gen", [MB.Poly(), MB.LocalTrig(2.0), MB.Hyp(1.5, 1.5), MB.ExpPair(1.0, 2.0)],
                         ids=lambda g: g.family)
def test_refinement_nesting(gen):
    """Coarse basis lies in the span of the basis on the bisected grid (same phi): residual <= 1e-13."""
    xc = torch.linspace(-1.0, 1.0, 7, dtype=DT)
    xf = torch.linspace(-1.0, 1.0, 13, dtype=DT)
    t = torch.linspace(-1.0, 1.0, 1201, dtype=DT)
    Bc = MB.MinimalSplineBasis(xc, gen).dense(t)
    Bf = MB.MinimalSplineBasis(xf, gen).dense(t)
    C = torch.linalg.lstsq(Bf, Bc).solution
    assert float((Bf @ C - Bc).abs().max()) <= 1e-13


def test_nonnested_grid_is_not_nested():
    xc = torch.linspace(-1.0, 1.0, 7, dtype=DT)
    xf = torch.linspace(-1.0, 1.0, 12, dtype=DT)
    t = torch.linspace(-1.0, 1.0, 1201, dtype=DT)
    Bc = MB.MinimalSplineBasis(xc, MB.Poly()).dense(t)
    Bf = MB.MinimalSplineBasis(xf, MB.Poly()).dense(t)
    assert float((Bf @ torch.linalg.lstsq(Bf, Bc).solution - Bc).abs().max()) > 1e-6


@pytest.mark.parametrize("cls,gh", [(MB.Trig, 1e-2), (MB.Trig, 2.0), (MB.LocalTrig, 1e-3), (MB.LocalHyp, 1.0)])
def test_gradcheck_shape(cls, gh):
    T = torch.tensor([float(X[k] + 0.4 * H) for k in (0, 4, 7)], dtype=DT)
    K = torch.tensor([0, 4, 7])

    class _G(cls):
        def __init__(self, g):
            torch.nn.Module.__init__(self)
            setattr(self, "gamma" if cls in (MB.Trig, MB.LocalTrig) else "kappa", g)

        def is_trainable(self):
            return True

    def f(g):
        return MB.MinimalSplineBasis(X, _G(g), check=False).eval_on(T, K, 0)

    g = torch.tensor(gh / H, dtype=DT, requires_grad=True)
    eps = 1e-6 * max(1.0, g.item())
    assert torch.autograd.gradcheck(f, (g,), eps=eps, atol=1e-6, rtol=1e-4)
    assert torch.autograd.gradgradcheck(f, (g,), eps=eps, atol=1e-5, rtol=1e-3)


@pytest.mark.parametrize("gh", (2 * math.pi - 1e-3, 2 * math.pi, 4 * math.pi))
@pytest.mark.parametrize("cls", (MB.Trig, MB.LocalTrig))
def test_resonant_trig_rejected(cls, gh):
    with pytest.raises(ValueError, match=r"2\*pi"):
        MB.MinimalSplineBasis(X, cls(gh / H))


def test_sparse_format_and_clamp_warning():
    B = MB.MinimalSplineBasis(X, MB.Poly())
    t = torch.linspace(-0.9, 0.9, 50, dtype=DT)
    idx, vals = B.sparse(t)
    assert idx.shape == vals.shape == (50, 3)
    assert torch.equal(MB.to_dense(idx, vals, B.n_basis), B.dense(t))
    with pytest.warns(RuntimeWarning, match="outside"):
        B.dense(torch.linspace(-3.0, 3.0, 100, dtype=DT))
    # counters accumulate over all calls: 50 (sparse) + 50 (dense) + 100 points, 66 of the last 100 outside
    assert abs(B.clip_fraction() - 66 / 200) < 1e-12


@pytest.mark.parametrize("family,kw,gen", [
    ("B", {}, MB.Poly()), ("T", {"gamma": 3.0}, MB.LocalTrig(3.0)), ("T", {"gamma": 1e-3}, MB.LocalTrig(1e-3)),
    ("H", {"p": 2.0, "q": 2.0}, MB.LocalHyp(2.0)), ("EP", {"l1": -2.0, "l2": 1.0}, MB.ExpRates(-2.0, 1.0)),
    ("ET", {"mu": 0.5, "gamma": 2.5}, MB.DampedTrig(0.5, 2.5))])
def test_agrees_with_core(family, kw, gen):
    t = torch.linspace(-1.0, 1.0, 401, dtype=DT)
    w_core = CoreBasis(BasisConfig(family, n=8, **kw)).basis(t)
    w_new = MB.MinimalSplineBasis.uniform(8, -1.0, 1.0, gen).dense(t)
    assert float((w_core - w_new).abs().max()) <= 1e-12


def test_kan2_names_are_basis_objects():
    from minimal_kan import kan2
    from minimal_kan.kan2 import families, grids, reference_mp
    assert kan2.MinimalSplineBasis is MB.MinimalSplineBasis and kan2.Trig is MB.Trig
    assert families.Hyp is MB.Hyp and grids is MB.grid and reference_mp is R
