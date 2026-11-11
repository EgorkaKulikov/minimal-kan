"""bench.grant_bench.{edges_own,sparse_bspline,edges_ext} (now wrappers over minimal_kan.baselines)
reproduce the frozen former code: same draws from the global RNG, parameter count, outputs."""
import pytest
import torch

import _legacy  # noqa: F401  (sys.path to the frozen former implementations)
from minimal_kan.bench.grant_bench import edges_own as EO
from minimal_kan.bench.grant_bench import sparse_bspline as SB
from mk_legacy import gb_edges_own as OLD_EO
from mk_legacy import gb_sparse_bspline as OLD_SB

DT = torch.float64


def _pair(make_old, make_new, seed=3):
    torch.manual_seed(seed)
    old = make_old()
    torch.manual_seed(seed)
    new = make_new()
    return old, new


def _n(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


@pytest.mark.parametrize("args", [
    ("RBFLayer", (1, 2, 6), dict(width_ratio=1.0, centers=(-1.0, 1.0), base=False)),
    ("RBFLayer", (3, 2, 5), dict()),
    ("ChebLayer", (2, 3, 6), dict(a=1.0, use_tanh=True)),
    ("ChebLayer", (1, 1, 4), dict(a=2.0, use_tanh=False, init_mult=0.5)),
    ("FourierLayer", (2, 2, 3), dict(w0=1.5)),
    ("FourierLayer", (1, 3, 4), dict(smooth_init=False))], ids=lambda a: a[0] if isinstance(a, str) else "")
def test_edges_own_layers(args):
    name, pos, kw = args
    old, new = _pair(lambda: getattr(OLD_EO, name)(*pos, **kw), lambda: getattr(EO, name)(*pos, **kw))
    x = torch.rand(25, pos[0], dtype=DT) * 2.6 - 1.3
    assert _n(old) == _n(new)
    assert torch.allclose(old(x), new(x), rtol=0, atol=1e-12)
    assert torch.allclose(old.feats(x), new.feats(x), rtol=0, atol=1e-12)
    assert (old.layernorm is None) == (new.layernorm is None) if name == "RBFLayer" else True


def test_stack_and_mlp():
    old, new = _pair(lambda: OLD_EO.Stack([OLD_EO.ChebLayer(2, 4, 5), OLD_EO.ChebLayer(4, 1, 5)]),
                     lambda: EO.Stack([EO.ChebLayer(2, 4, 5), EO.ChebLayer(4, 1, 5)]))
    x = torch.rand(10, 2, dtype=DT)
    assert torch.allclose(old(x), new(x), rtol=0, atol=1e-12)
    old, new = _pair(lambda: OLD_EO.MLP([2, 6, 6, 1]), lambda: EO.MLP([2, 6, 6, 1]))
    assert torch.equal(old(x), new(x))
    assert OLD_EO.mlp_param_count(2, 1, 2, 6) == EO.mlp_param_count(2, 1, 2, 6)


def test_sparse_bspline():
    x = torch.rand(30, 2, dtype=DT) * 2.4 - 1.2
    for a, b in zip(OLD_SB.bspline_sparse(x, 6, 3), SB.bspline_sparse(x, 6, 3)):
        assert torch.equal(a, b)
    old, new = _pair(lambda: OLD_SB.SparseBSplineLayer(2, 3, 6), lambda: SB.SparseBSplineLayer(2, 3, 6))
    assert torch.equal(old.coef, new.coef)
    assert torch.allclose(old(x), new(x), rtol=0, atol=1e-12)
