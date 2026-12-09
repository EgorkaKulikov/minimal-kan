"""Exact spline refinement must leave the non-spline model state intact."""
import pytest
import torch
from torch import nn

from minimal_kan.nn import KANLinear

DT = torch.float64


@pytest.mark.parametrize("training", [False, True])
def test_refine_preserves_learned_base_activation_and_output(training):
    model = KANLinear(2, 1, base_activation=lambda: nn.PReLU(dtype=DT))
    model.train(training)
    with torch.no_grad():
        model.layer.base_fun.weight.fill_(.8)
        model.layer.w_base.copy_(torch.tensor([[.9, -.4]], dtype=DT))
    x = torch.tensor([[-.71, .2], [-.21, -.6], [.13, -.4], [.62, .3]], dtype=DT)
    y = model(x).detach()
    base_fun = model.layer.base_fun
    base_weight = model.layer.w_base
    model.refine(10)
    torch.testing.assert_close(model(x), y, atol=1e-12, rtol=1e-12)
    assert model.layer.base_fun is base_fun
    assert model.layer.w_base is base_weight
    assert model.layer.training == training
    assert model.layer.base_fun.training == training


def test_refine_preserves_eval_of_stateful_base():
    model = KANLinear(2, 1, base_activation=lambda: nn.BatchNorm1d(2, dtype=DT))
    model.eval()
    with torch.no_grad():
        model.layer.base_fun.running_mean.copy_(torch.tensor([.4, -.3], dtype=DT))
        model.layer.base_fun.running_var.copy_(torch.tensor([.7, 2.], dtype=DT))
        model.layer.w_base.fill_(.7)
    x = torch.tensor([[-.71, .2], [-.21, -.6], [.13, -.4], [.62, .3]], dtype=DT)
    y = model(x).detach()
    model.refine(10)
    assert not model.layer.training and not model.layer.base_fun.training
    torch.testing.assert_close(model(x), y, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("use_base", [False, True])
def test_refine_preserves_frozen_parameters_and_eval_mode(use_base):
    model = KANLinear(2, 1, use_base=use_base).eval().requires_grad_(False)
    assert not any(p.requires_grad for p in model.parameters())
    model.refine(10)
    assert not any(p.requires_grad for p in model.parameters())
    assert not model.layer.training
