"""Regression tests for checkpoint sharing, refinement, and spline differentiation."""
import math

import pytest
import torch
from torch import nn

from minimal_kan.baselines import SparseBSplineLayer
from minimal_kan.basis import Hyp, LocalTrig, MinimalSplineBasis, Poly, Trig
from minimal_kan.fit import dbasis_dshape
from minimal_kan.nn import KAN, KANLinear, EdgeSpec

DT = torch.float64


@pytest.mark.parametrize("share", [False, True])
def test_checkpoint_rejects_different_residual_sharing(share):
    def model(shared):
        base = nn.PReLU(init=0.25)
        return KAN([1, 1, 1], EdgeSpec(Poly()), base=base if shared else [base, nn.PReLU(init=0.5)])

    state = model(share).state_dict()
    matching = model(share)
    matching.load_state_dict(state, strict=True)
    state_legacy = {k: v for k, v in state.items() if k != "_residual_aliases_v1"}
    matching.load_state_dict(state_legacy, strict=True)
    mismatched = model(not share)
    before = mismatched.layers[1].base_fun.weight.detach().clone()
    with pytest.raises(RuntimeError, match="residual sharing"):
        mismatched.load_state_dict(state, strict=True)
    torch.testing.assert_close(mismatched.layers[1].base_fun.weight, before)


def test_checkpoint_checks_residual_sharing_after_retying_weights():
    def model():
        return KAN([1, 1, 1], EdgeSpec(Poly()), base=[nn.PReLU(init=0.25), nn.PReLU(init=0.5)])

    source, target = model(), model()
    target.layers[1].base_fun.weight = target.layers[0].base_fun.weight
    with pytest.raises(RuntimeError, match="residual sharing"):
        target.load_state_dict(source.state_dict(), strict=True)
    source.layers[1].base_fun.weight = source.layers[0].base_fun.weight
    target.load_state_dict(source.state_dict(), strict=True)


def test_refine_under_inference_mode_preserves_training():
    layer = KANLinear(1, 1, use_base=False).eval()
    with torch.inference_mode():
        layer.refine(10)
    assert not layer.training and not layer.layer.training
    layer.train()
    opt = torch.optim.SGD(layer.parameters(), lr=0.1)
    weights = next(layer.parameters())
    before = weights.detach().clone()
    layer(torch.zeros(1, 1, dtype=DT)).sum().backward()
    opt.step()
    assert not torch.equal(weights, before)


@pytest.mark.parametrize("name", ["p", "q"])
@pytest.mark.parametrize("mode", [torch.enable_grad, torch.no_grad, torch.inference_mode])
def test_shape_forward_ad_preserves_trainable_hyp_frame(name, mode):
    gen = Hyp(1.0, 1.0, trainable=True)
    basis = MinimalSplineBasis.uniform(2, 0.0, 2.0, gen)
    t = torch.tensor([0.5], dtype=DT)
    expected = torch.autograd.grad(basis.dense(t)[0, 0], getattr(gen, name))[0]
    assert expected.abs() > 1e-2
    with mode():
        actual = dbasis_dshape(basis, t, name)[0, 0]
    torch.testing.assert_close(actual, expected)
    assert gen.p.requires_grad and gen.q.requires_grad


@pytest.mark.parametrize("family", [Trig, LocalTrig])
@pytest.mark.parametrize("nodes", [[0.0, 1.0, 3.0, 4.0], [0.0, 2.0, 2.75, 5.0]])
def test_trig_rejects_pi_phase_on_any_cell(family, nodes):
    with pytest.raises(ValueError, match="resonance at a nonzero multiple of pi"):
        MinimalSplineBasis(torch.tensor(nodes, dtype=DT), family(math.pi / 2))


def test_sparse_bsplines_backpropagate_through_input_derivative():
    layer = SparseBSplineLayer(1, 1, 1, k=2, a=0.0, b=1.0)
    with torch.no_grad():
        layer.coef.copy_(torch.tensor([[[0.0, 0.0, 1.0]]], dtype=DT))
    x = torch.tensor([[0.5]], dtype=DT, requires_grad=True)
    y = layer(x)
    slope = torch.autograd.grad(y.sum(), x, create_graph=True)[0]
    (y.square() + slope.square()).sum().backward()
    # On this single cell the first and third basis functions are (1-x)^2/2 and x^2/2.
    torch.testing.assert_close(layer.coef.grad, torch.tensor([[[-15, 6, 17]]], dtype=DT) / 32)
