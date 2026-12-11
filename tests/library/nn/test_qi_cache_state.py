"""Nodal evaluation and inspection must use the current generating space."""
import copy

import pytest
import torch

from minimal_kan.basis import LocalTrig
from minimal_kan.fit import make_qi
from minimal_kan.nn import EdgeSpec, KANLayer

DT = torch.float64
KINDS = ("theta", "interp", "nodes", "schoenberg")
X = torch.tensor([[-.71], [-.21], [.13], [.62]], dtype=DT)


def make(kind):
    gen = LocalTrig(1.3, trainable=True)
    layer = KANLayer(1, 1, EdgeSpec(gen, n=4, param="nodal", qi_kind=kind))
    layer.reset_parameters(torch.Generator().manual_seed(1))
    return layer, gen


def expected(layer, kind):
    basis = layer.basis_of(0, 0)
    op = make_qi(kind, basis)
    coef = op.apply(layer.nodal_values()[0, 0])
    return (basis.dense(X[:, 0]) @ coef).unsqueeze(-1), op.matrix()


@pytest.mark.parametrize("kind", KINDS)
def test_freezing_shape_after_update_refreshes_nodal_cache(kind):
    layer, gen = make(kind)
    with torch.no_grad():
        gen.gamma.fill_(2.7)
    # Freeze before the next forward, as in the final step of shape training.
    gen.requires_grad_(False)
    with torch.no_grad():
        y, lam = expected(layer, kind)
        torch.testing.assert_close(layer(X), y, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(layer.lam_matrix(0, 0), lam, atol=1e-12, rtol=1e-12)
    output = layer(X)
    torch.testing.assert_close(output, y, atol=1e-12, rtol=1e-12)
    output.sum().backward()
    assert gen.gamma.grad is None
    assert torch.isfinite(layer.params[0].grad).all()


@pytest.mark.parametrize("kind", KINDS)
def test_loading_stale_cache_with_matching_initial_shape(kind):
    source, gen = make(kind)
    with torch.no_grad():
        gen.gamma.fill_(2.7)
        source(X)  # cache built at 2.7
        gen.gamma.fill_(1.3)  # checkpoint saved before the next forward
        checkpoint = copy.deepcopy(source.state_dict())
        restored, _ = make(kind)  # its Python cache key is already 1.3
        restored.load_state_dict(checkpoint, strict=True)
        y, lam = expected(source, kind)
        torch.testing.assert_close(restored(X), y, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(restored.lam_matrix(0, 0), lam, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(restored(X), y, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("kind", KINDS)
def test_lam_inspection_after_shape_update_before_forward(kind):
    layer, gen = make(kind)
    with torch.no_grad():
        gen.gamma.fill_(2.7)
        _, lam = expected(layer, kind)
        torch.testing.assert_close(layer.lam_matrix(0, 0), lam, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("kind", KINDS)
def test_generator_frozen_at_construction_can_resume_shape_training(kind):
    gen = LocalTrig(1.3, trainable=True)
    gen.requires_grad_(False)
    layer = KANLayer(1, 1, EdgeSpec(gen, n=4, param="nodal", qi_kind=kind))
    layer.reset_parameters(torch.Generator().manual_seed(1))
    assert not layer.basis_of(0, 0).is_static
    gen.requires_grad_(True)
    with torch.no_grad():
        gen.gamma.fill_(2.7)
    fresh, fresh_gen = make(kind)
    with torch.no_grad():
        fresh_gen.gamma.copy_(gen.gamma)
    output, oracle = layer(X), fresh(X)
    torch.testing.assert_close(output, oracle, atol=1e-12, rtol=1e-12)
    grad, = torch.autograd.grad(output.square().sum(), gen.gamma)
    expected_grad, = torch.autograd.grad(oracle.square().sum(), fresh_gen.gamma)
    assert abs(float(expected_grad)) > 1e-9
    torch.testing.assert_close(grad, expected_grad, atol=1e-12, rtol=1e-12)


def test_legacy_frozen_shape_cache_is_not_loaded():
    source, _ = make("interp")
    state = copy.deepcopy(source.state_dict())
    state.pop("_topology")
    for key in ("_cl", "_cr"):
        state[f"bases.0.{key}"] = torch.full((6,), float("nan"), dtype=DT)
    restored, _ = make("interp")
    restored.load_state_dict(state)
    torch.testing.assert_close(restored(X), source(X))
