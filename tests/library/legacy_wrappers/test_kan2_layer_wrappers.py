"""kan2.KANLayer2 / KAN2 (now wrappers over minimal_kan.nn) reproduce the frozen former code."""
import pytest
import torch

import _legacy  # noqa: F401  (sys.path to the frozen former implementations)
from minimal_kan import kan2
from mk_legacy import kan2_edge_spec as OLD_E
from mk_legacy import kan2_layers as OLD_L

DT = torch.float64
pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")


def _g(s):
    return torch.Generator().manual_seed(s)


@pytest.mark.parametrize("gen", [kan2.Poly(), kan2.Trig(2.0), kan2.Hyp(1.0, 2.0)],
                         ids=lambda g: g.family)
@pytest.mark.parametrize("residual", [False, True])
@pytest.mark.parametrize("param", ["coef", "nodal"])
def test_layer_wrapper_matches_former(gen, residual, param):
    old = OLD_L.KANLayer2(3, 2, OLD_E.EdgeSpec(gen, n=7, param=param), residual=residual)
    new = kan2.KANLayer2(3, 2, kan2.EdgeSpec(gen, n=7, param=param), residual=residual)
    for scale in (0.1, 1.0):
        old.reset_parameters(_g(5), scale)
        new.reset_parameters(_g(5), scale)
        x = torch.rand(40, 3, dtype=DT, generator=_g(1)) * 2.4 - 1.2
        for d in (0, 1, 2):
            assert torch.allclose(old._eval(x, d), new._eval(x, d), rtol=0, atol=1e-12)
        assert old.n_trainable() == new.n_trainable()
        if residual:
            assert torch.equal(old.w, new.w)
    old.init_from_function(torch.sin, zero_residual=False)
    new.init_from_function(torch.sin, zero_residual=False)
    t = torch.linspace(-1, 1, 33, dtype=DT)
    assert torch.allclose(old.edge_function(1, 2, t, 1), new.edge_function(1, 2, t, 1),
                          rtol=0, atol=1e-12)
    # same parameter order (random draws over named_parameters stay aligned); the residual
    # weight is registered as 'w_base' (the former name 'w' is a property): documented rename
    rename = {"w": "w_base"}
    assert [rename.get(k, k) for k, _ in old.named_parameters()] == \
        [k for k, _ in new.named_parameters()]


def test_model_wrapper_matches_former():
    gen = kan2.Trig(2.0)
    old = OLD_L.KAN2([2, 4, 1], OLD_E.EdgeSpec(gen, n=6), residual=[True, False])
    new = kan2.KAN2([2, 4, 1], kan2.EdgeSpec(gen, n=6), residual=[True, False])
    old.reset_parameters(_g(8))
    new.reset_parameters(_g(8))
    x = torch.rand(30, 2, dtype=DT, generator=_g(2)) * 2 - 1
    assert torch.allclose(old(x), new(x), rtol=0, atol=1e-12)
    assert old.n_trainable() == new.n_trainable()
