"""Shape-parameter sweep for kan2 bases (review 2026-11-10).

* Values and first derivatives vs reference_mp over the shape parameter:
  Trig gamma*h in [1e-6, 2*pi - 0.1]; Hyp p = q up to kappa*h = 100; Hyp p != q up to
  q*h = 50 for p/q in {0.1, 0.5, 0.9} (the old p != q kernel lost ~e^{qh}: 1e-3 at qh = 30).
* Degenerate Trig steps (gamma*h at and near 2*pi) are rejected with check=True.
* gradcheck / gradgradcheck of basis values w.r.t. the shape parameter (float64),
  including small lambda*h.
* 'nodal' layer with a trainable shape parameter: Lambda follows the shape parameter.
"""
import math

import pytest
import torch

from minimal_kan.kan2 import EdgeSpec, KANLayer2, make_qi
from minimal_kan.kan2 import reference_mp as R
from minimal_kan.kan2.basis import MinimalSplineBasis
from minimal_kan.kan2.families import Hyp
from minimal_kan.kan2.generating import Trig
from minimal_kan.kan2.grids import extend_nodes
from minimal_kan.kan2.wronskian import check_wronskian

DT = torch.float64
X = torch.linspace(-1.0, 1.0, 9, dtype=DT)       # h = 0.25, includes negative abscissae
H = 0.25
KS, TS = [], []
for _k in range(8):
    for _s in (0.0, 0.2, 0.5, 0.9):
        KS.append(_k)
        TS.append(float(X[_k] + _s * H))


def _rel_err(fam, par, gen, deriv, x=X, ks=KS, ts=TS):
    B = MinimalSplineBasis(x, gen)
    W = B.eval_on(torch.tensor(ts, dtype=DT), torch.tensor(ks), deriv)
    ref = torch.tensor(R.basis_values(fam, par, x.tolist(), ks, ts, deriv), dtype=DT)
    assert torch.isfinite(W).all()
    return float((W - ref).abs().max() / ref.abs().max())


@pytest.mark.parametrize("deriv", (0, 1))
@pytest.mark.parametrize("gh", (1e-6, 1e-4, 1e-2, 1.0, 3.0, math.pi, 5.0, 6.0,
                                2 * math.pi - 0.1))
def test_trig_sweep_vs_mpmath(gh, deriv):
    g = gh / H
    assert _rel_err("T", (g,), Trig(g), deriv) <= 1e-12


@pytest.mark.parametrize("deriv", (0, 1))
@pytest.mark.parametrize("kh", (1e-4, 1.0, 10.0, 50.0, 100.0))
def test_hyp_equal_sweep_vs_mpmath(kh, deriv):
    k = kh / H
    assert _rel_err("H", (k, k), Hyp(k, k), deriv) <= 1e-12


@pytest.mark.parametrize("deriv", (0, 1))
@pytest.mark.parametrize("ratio", (0.1, 0.5, 0.9))
@pytest.mark.parametrize("qh", (1e-3, 0.1, 1.0, 5.0, 10.0, 20.0, 30.0, 40.0, 50.0))
def test_hyp_unequal_sweep_vs_mpmath(qh, ratio, deriv):
    q = qh / H
    p = ratio * q
    assert _rel_err("H", (p, q), Hyp(p, q), deriv) <= 1e-12


def test_hyp_unequal_far_from_origin_no_overflow():
    """q*|x| up to ~2000: kernels are normalised by e^{-(p+q)|x0|}, values stay exact."""
    x = torch.linspace(0.0, 10.0, 41, dtype=DT)
    q = 50.0 / 0.25
    p = 0.5 * q
    ks = [0, 20, 39]
    ts = [float(x[k] + 0.3 * 0.25) for k in ks]
    assert _rel_err("H", (p, q), Hyp(p, q), 0, x=x, ks=ks, ts=ts) <= 1e-12


@pytest.mark.parametrize("gh", (2 * math.pi - 1e-3, 2 * math.pi, 2 * math.pi + 1e-3,
                                4 * math.pi))
def test_trig_degenerate_step_rejected(gh):
    with pytest.raises(ValueError, match="2\\*pi"):
        MinimalSplineBasis(X, Trig(gh / H))


@pytest.mark.parametrize("gh", (2 * math.pi - 1e-3, 2 * math.pi, 2 * math.pi + 1e-3))
def test_trig_degenerate_step_status_not_ok(gh):
    rep = check_wronskian(Trig(gh / H), extend_nodes(X, 2), strict=False)
    assert rep["status"] == "error" and "step_check" in rep


def test_trig_admissible_margin():
    B = MinimalSplineBasis(X, Trig((2 * math.pi - 2 * Trig.GH_MARGIN) / H))
    assert B.wronskian_report["status"] == "ok"


class _TrigFn(Trig):
    """Trig whose gamma is an external tensor (for gradcheck)."""

    def __init__(self, g):
        torch.nn.Module.__init__(self)
        self.gamma = g

    def is_trainable(self):          # rebuild the chain cache inside the graph
        return True


class _HypFn(Hyp):
    """Hyp whose p, q are external tensors (for gradcheck)."""

    def __init__(self, p, q):
        torch.nn.Module.__init__(self)
        self.p, self.q = p, q
        self.shift_invariant = bool(float(p.detach()) == float(q.detach()))

    def is_trainable(self):
        return True


T_PTS = torch.tensor([float(X[k] + s * H) for k in (0, 3, 7) for s in (0.1, 0.6)], dtype=DT)
K_PTS = torch.tensor([k for k in (0, 3, 7) for _ in (0.1, 0.6)])


def _values_of_shape(make):
    def f(*shape):
        return MinimalSplineBasis(X, make(*shape), check=False).eval_on(T_PTS, K_PTS, 0)
    return f


@pytest.mark.parametrize("gh", (1e-3, 1e-2, 1.0, 4.0))
def test_gradcheck_trig_gamma(gh):
    g = torch.tensor(gh / H, dtype=DT, requires_grad=True)
    f = _values_of_shape(_TrigFn)
    eps = 1e-6 * max(1.0, g.item())
    assert torch.autograd.gradcheck(f, (g,), eps=eps, atol=1e-6, rtol=1e-4)
    assert torch.autograd.gradgradcheck(f, (g,), eps=eps, atol=1e-5, rtol=1e-3)


@pytest.mark.parametrize("ph,qh", ((0.05, 0.1), (1.0, 2.0), (5.0, 10.0)))
def test_gradcheck_hyp_pq(ph, qh):
    p = torch.tensor(ph / H, dtype=DT, requires_grad=True)
    q = torch.tensor(qh / H, dtype=DT, requires_grad=True)
    f = _values_of_shape(_HypFn)
    assert torch.autograd.gradcheck(f, (p, q), eps=1e-6, atol=1e-6, rtol=1e-4)
    assert torch.autograd.gradgradcheck(f, (p, q), eps=1e-6, atol=1e-5, rtol=1e-3)


@pytest.mark.parametrize("kh", (1e-3, 1.0, 10.0))
def test_gradcheck_hyp_equal(kh):
    """p = q = kappa as one parameter (perturbing p alone leaves the p = q space:
    the basis changes by O(1) at p = q(1 - 1e-6), also in reference_mp)."""
    k = torch.tensor(kh / H, dtype=DT, requires_grad=True)
    f = _values_of_shape(lambda kk: _HypFn(kk, kk))
    assert torch.autograd.gradcheck(f, (k,), eps=1e-6, atol=1e-6, rtol=1e-4)
    assert torch.autograd.gradgradcheck(f, (k,), eps=1e-6, atol=1e-5, rtol=1e-3)


def test_nodal_layer_lambda_follows_trainable_shape():
    torch.manual_seed(0)
    g = Trig(2.0, trainable=True)
    layer = KANLayer2(1, 1, EdgeSpec(generating=g, n=8, param="nodal", qi_kind="theta"))
    with torch.no_grad():
        layer.params[0].copy_(torch.randn_like(layer.params[0]))
    opt = torch.optim.SGD(layer.parameters(), lr=0.5)
    x = torch.linspace(-1, 1, 64, dtype=DT).unsqueeze(-1)
    for _ in range(5):
        opt.zero_grad()
        ((layer(x) - torch.sin(3 * x)) ** 2).mean().backward()
        opt.step()
    assert abs(float(g.gamma.detach()) - 2.0) > 1e-3   # the shape parameter did move
    layer(x)
    fresh = make_qi("theta", layer.bases[0]).matrix()
    assert torch.allclose(layer._lam0, fresh, atol=1e-14, rtol=0)
