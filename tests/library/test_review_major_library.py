"""Regressions for cache loading, chain underflow and shape fitting."""
import pytest
import torch

from minimal_kan.basis import Hyp, MinimalSplineBasis, Poly, Trig
from minimal_kan.fit import dbasis_dshape, edge_dshape, make_qi
from minimal_kan.nn import EdgeSpec, KAN, KANLayer

DT = torch.float64


@pytest.mark.parametrize("param", ["coef", "nodal"])
@pytest.mark.parametrize("shared", [False, True])
def test_partial_fixed_shape_load_rebuilds_basis_and_qi(param, shared):
    def make(gamma):
        gen = Trig(gamma)
        specs = [[EdgeSpec(gen, n=n, a=0., b=3., param=param, qi_kind="interp")]
                 for n in range(3, 5 if shared else 4)]
        layer = KANLayer(1, len(specs), specs)
        layer.reset_parameters(torch.Generator().manual_seed(12))
        return layer

    layer, expected = make(1.), make(2.)
    with torch.no_grad():
        for current, target in zip(layer.params, expected.params):
            target.copy_(current)
    t = torch.tensor([[0.25], [1.40], [2.70], [3.0]], dtype=DT)
    assert not torch.allclose(layer(t), expected(t))

    # When shared, load only the later alias: rebuilding earlier in traversal is premature.
    key = f"bases.{1 if shared else 0}.gen.gamma"
    with torch.inference_mode():
        layer.load_state_dict({key: expected.state_dict()[key]}, strict=False)
        torch.testing.assert_close(layer(t), expected(t))

    y = layer(t)
    torch.testing.assert_close(y, expected(t))
    y.sum().backward()
    assert torch.isfinite(layer.params[0].grad).all()


@pytest.mark.parametrize("param", ["coef", "nodal"])
@pytest.mark.parametrize("share_basis", [False, True])
def test_partial_layer_load_invalidates_shared_generator_caches(param, share_basis):
    def make(gamma):
        spec = EdgeSpec(Trig(gamma), n=3, a=0., b=3., param=param, qi_kind="interp")
        return KAN([1, 1, 1], spec, share_basis=share_basis)

    model, expected = make(1.), make(2.)
    other, expected_other = model.layers[1], expected.layers[1]
    with torch.no_grad():
        other.params[0].copy_(torch.tensor([[0.3, -0.1, 1.2, -0.8, 0.4]], dtype=DT))
        expected_other.params[0].copy_(other.params[0])
    t = torch.tensor([[0.25], [1.40], [2.70], [3.0]], dtype=DT)
    assert not torch.allclose(other(t), expected_other(t))
    key = "bases.0.gen.gamma"
    with torch.inference_mode():
        model.layers[0].load_state_dict({key: expected.layers[0].state_dict()[key]}, strict=False)
        torch.testing.assert_close(other(t), expected_other(t))
    other(t).sum().backward()
    assert torch.isfinite(other.params[0].grad).all()


def test_unrepresentable_hyp_chain_is_rejected():
    fixed = MinimalSplineBasis.uniform(2, 400., 402., Hyp(1., 1.))
    assert torch.isfinite(fixed.dense(torch.tensor([400.5], dtype=DT))).all()
    with pytest.raises(ValueError, match="chain denominator vanishes.*underflow"):
        MinimalSplineBasis.uniform(2, 400., 402., Hyp(1., 1., trainable=True))


@pytest.mark.parametrize("nodes", [[0., 1., 2.], [0., 0.5, 2.]])
def test_two_interval_interp_reproduces_basis(nodes):
    basis = MinimalSplineBasis(torch.tensor(nodes, dtype=DT), Poly())
    op = make_qi("interp", basis)
    assert torch.all(op.points().diff() > 0)
    torch.testing.assert_close(op.matrix() @ basis.dense(op.points()), torch.eye(4, dtype=DT))


def test_two_interval_nodal_layer_can_interpolate():
    layer = KANLayer(1, 1, EdgeSpec(Poly(), n=2, a=0., b=2., param="nodal", qi_kind="interp"))
    layer.init_from_function(torch.square)
    t = torch.tensor([[0.], [0.5], [1.], [1.5], [2.]], dtype=DT)
    torch.testing.assert_close(layer(t), t.square())


def test_shape_derivatives_under_inference_mode_match_normal_values():
    basis = MinimalSplineBasis.uniform(2, 0., 4., Trig(1., trainable=True))
    t = torch.tensor([1.], dtype=DT)
    c = torch.tensor([1., 0., 0., 0.], dtype=DT)
    expected = dbasis_dshape(basis, t, "gamma")
    assert torch.any(expected != 0)
    with torch.inference_mode():
        t, c = t.clone(), c.clone()
        torch.testing.assert_close(dbasis_dshape(basis, t, "gamma"), expected)
        torch.testing.assert_close(edge_dshape(basis, c, t, "gamma"), expected @ c)
        assert torch.is_inference_mode_enabled() and not torch.is_grad_enabled()
