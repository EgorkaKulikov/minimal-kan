"""Regression tests for zero-mass entropy and lossless ignored dtype casts."""
import math

import pytest
import torch

from minimal_kan.nn import KANLinear

DT = torch.float64


@pytest.mark.parametrize("masses", [(0., 0., 0.), (0., 1., 3.), (1., 2., 3.)])
def test_regularizer_is_finite_with_zero_edges(masses):
    model = KANLinear(3, 1, use_base=False)
    with torch.no_grad():
        for p, value in enumerate(masses):
            group, row = model.layer.edge_slot(0, p)
            model.layer.params[group][row].fill_(value)
    total = sum(masses)
    entropy = -sum(v / total * math.log(v / total) for v in masses if v > 0)
    loss = model.regularization_loss(regularize_activation=.7, regularize_entropy=1.3)
    assert loss.item() == pytest.approx(.7 * total + 1.3 * entropy, abs=1e-14)
    loss.backward()
    for p, value in enumerate(masses):
        group, row = model.layer.edge_slot(0, p)
        grad = model.layer.params[group].grad[row]
        assert torch.isfinite(grad).all()
        if value == 0:
            assert torch.count_nonzero(grad) == 0


@pytest.mark.parametrize("cast", [lambda m: m.float(), lambda m: m.half(),
                                  lambda m: m.bfloat16(), lambda m: m.to(dtype=torch.float32)])
@pytest.mark.parametrize("nested", [False, True])
def test_ignored_dtype_cast_preserves_values_buffers_and_gradients(cast, nested):
    model = KANLinear(2, 1, family="T", gamma=1.3456789012345)
    model.layer.reset_parameters(torch.Generator().manual_seed(19))
    x = torch.tensor([[.173456789, -.213456789], [.37, .81]], dtype=DT)
    y = model(x).detach().clone()
    model(x).sum().backward()
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    grads = {k: p.grad.detach().clone() for k, p in model.named_parameters()}
    parent = torch.nn.Sequential(model) if nested else model
    assert cast(parent) is parent
    for name, value in model.state_dict().items():
        assert value.dtype == state[name].dtype
        assert torch.equal(value, state[name]), name
    for name, p in model.named_parameters():
        assert torch.equal(p.grad, grads[name]), name
    assert torch.equal(model(x), y)
