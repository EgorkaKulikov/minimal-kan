"""KANLinear adapter: efficient-kan signature, forward shape, exact refine, regularisation."""
import inspect

import pytest
import torch

from minimal_kan.core import KANLinear

EFFICIENT_KAN_PARAMS = ["in_features", "out_features", "grid_size", "spline_order", "scale_noise",
                        "scale_base", "scale_spline", "enable_standalone_scale_spline",
                        "base_activation", "grid_eps", "grid_range"]


def test_signature_matches_efficient_kan():
    names = list(inspect.signature(KANLinear.__init__).parameters)[1:12]
    assert names == EFFICIENT_KAN_PARAMS
    ek = pytest.importorskip("efficient_kan")
    ref = list(inspect.signature(ek.KANLinear.__init__).parameters)[1:]
    assert ref == EFFICIENT_KAN_PARAMS


def test_forward_shape_and_spline_order():
    m = KANLinear(3, 4, grid_size=6)
    y = m(torch.rand(17, 3, dtype=torch.float64) * 2 - 1)
    assert y.shape == (17, 4)
    with pytest.raises(ValueError, match="spline_order"):
        KANLinear(3, 4, spline_order=3)


@pytest.mark.parametrize("family,kw", [("B", {}), ("T", {"gamma": 2.0}), ("T", {"gamma": 9.0}),
                                       ("H", {"p": 1.5, "q": 1.5})])
@pytest.mark.parametrize("factor", [2, 3])
def test_refine_preserves_edge_functions(family, kw, factor):
    torch.manual_seed(0)
    m = KANLinear(3, 2, grid_size=5, family=family, **kw)
    x = torch.rand(200, 3, dtype=torch.float64) * 2 - 1
    with torch.no_grad():
        y0 = m(x)
        resid = m.refine(5 * factor)
        y1 = m(x)
    assert m.grid_size == 5 * factor
    assert m.layer.coef.shape == (2, 3, 5 * factor + 2)
    assert resid <= 1e-12
    assert float((y1 - y0).abs().max()) <= 1e-12


def test_refine_rejects_non_nested_grid():
    m = KANLinear(2, 2, grid_size=5)
    with pytest.raises(ValueError, match="not nested"):
        m.refine(7)
    with pytest.raises(ValueError, match="not nested"):
        m.refine(4)


def test_regularization_loss_is_differentiable():
    m = KANLinear(3, 2, grid_size=5)
    loss = m.regularization_loss()
    loss.backward()
    assert m.layer.coef.grad is not None and torch.isfinite(loss)
