"""core.competing_bases and bench.baseline_kan (now wrappers over minimal_kan.baselines) reproduce
the frozen former code: same global-RNG draws, parameter counts, outputs, clamp statistics."""
import pytest
import torch

import _legacy  # noqa: F401  (sys.path to the frozen former implementations)
from minimal_kan.bench import baseline_kan as BK
from minimal_kan.core import competing_bases as CB
from mk_legacy import bench_baseline_kan as OLD_BK
from mk_legacy import core_competing_bases as OLD_CB

DT = torch.float64


def _pair(mo, mn, seed=11):
    torch.manual_seed(seed)
    o = mo()
    torch.manual_seed(seed)
    return o, mn()


def _x(n_in, lo=-1.3, hi=1.3):
    g = torch.Generator().manual_seed(2)
    return lo + (hi - lo) * torch.rand(31, n_in, dtype=DT, generator=g)


@pytest.mark.parametrize("cls,n", [("FourierEdgeBasis", 5), ("FourierEdgeBasis", 6),
                                   ("SineEdgeBasis", 4), ("ChebyshevEdgeBasis", 7)])
def test_core_bases(cls, n):
    o, nw = getattr(OLD_CB, cls)(n, -0.5, 2.0, DT), getattr(CB, cls)(n, -0.5, 2.0, DT)
    t = _x(3)
    assert torch.allclose(o(t), nw(t), rtol=0, atol=1e-12)
    assert o.n_basis == nw.n_basis and abs(o.clip_fraction() - nw.clip_fraction()) < 1e-15


@pytest.mark.parametrize("kind", ["fourier", "sine", "chebyshev"])
@pytest.mark.parametrize("use_base", [False, True])
def test_structured_kan(kind, use_base):
    o, n = _pair(lambda: OLD_CB.StructuredKAN([2, 3, 1], kind, 6, use_base=use_base),
                 lambda: CB.StructuredKAN([2, 3, 1], kind, 6, use_base=use_base))
    x = _x(2)
    assert o.n_trainable() == n.n_trainable()
    assert torch.allclose(o(x), n(x), rtol=0, atol=1e-12)
    assert o.clip_fractions().keys() == n.clip_fractions().keys()
    assert o.cfg.describe() == n.cfg.describe() and o.cfg.family == n.cfg.family
    g1, g2 = torch.Generator().manual_seed(4), torch.Generator().manual_seed(4)
    o.reset_parameters(g1)
    n.reset_parameters(g2)
    assert torch.allclose(o(x), n(x), rtol=0, atol=1e-12)
    t = torch.linspace(-1, 1, 9, dtype=DT)
    assert torch.allclose(o.layer_edge_functions(0, t), n.layer_edge_functions(0, t), rtol=0, atol=1e-12)
    assert isinstance(n, CB.StructuredKAN) and isinstance(n.layers[0], CB.StructuredKANLayer)


@pytest.mark.parametrize("use_base", [False, True])
@pytest.mark.parametrize("G,k", [(5, 3), (7, 2)])
def test_bspline_kan(use_base, G, k):
    o, n = _pair(lambda: OLD_BK.BSplineKAN([2, 3, 1], G, k, use_base=use_base),
                 lambda: BK.BSplineKAN([2, 3, 1], G, k, use_base=use_base))
    x = _x(2)
    assert o.n_trainable() == n.n_trainable()
    assert torch.allclose(o(x), n(x), rtol=0, atol=1e-12)
    assert o.clip_fractions() == pytest.approx(n.clip_fractions(), abs=1e-15)
    assert o.cfg.describe() == n.cfg.describe()
    o2, n2 = _pair(lambda: OLD_BK.BSplineKANLayer(2, 4, G, k, use_base=use_base),
                   lambda: BK.BSplineKANLayer(2, 4, G, k, use_base=use_base))
    assert torch.allclose(o2(x), n2(x), rtol=0, atol=1e-12)
    b_o, b_n = OLD_BK.BSplineBasis(G, k), BK.BSplineBasis(G, k)
    assert b_o.n_basis == b_n.n_basis
    assert torch.allclose(b_o(x), b_n(x), rtol=0, atol=1e-12)
