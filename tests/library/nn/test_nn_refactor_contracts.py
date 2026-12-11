"""Portable regression contracts for heterogeneous layers and composed KANs.

Use analytic functions and deliberately asymmetric edge layouts instead of
snapshots of private grouping / contraction structures or random draws.
"""
import io
import math

import pytest
import torch

from minimal_kan.basis import LocalTrig, Poly, Trig
from minimal_kan.nn import EdgeSpec, InitConfig, KAN, KANLayer

DT = torch.float64


def _close(actual, expected, atol=2e-10):
    torch.testing.assert_close(actual, expected, rtol=2e-10, atol=atol)


def _poly(t, d, a, b, c):
    return (a + b * t + c * t.square(), b + 2 * c * t, 2 * c * torch.ones_like(t))[d]


def _trig(t, d=0):
    return (0.3 + torch.sin(1.4 * t), 1.4 * torch.cos(1.4 * t),
            -1.4 ** 2 * torch.sin(1.4 * t))[d]


def _silu(t, d):
    # Independent PyTorch autograd oracle for the residual activation.
    with torch.enable_grad():
        z = t.detach().requires_grad_(True)
        out = torch.nn.functional.silu(z)
        for _ in range(d):
            out = torch.autograd.grad(out.sum(), z, create_graph=True)[0]
    return out.detach()


def _heterogeneous(base_clamp):
    gen = Poly()
    a = EdgeSpec(gen, n=4, a=-1, b=1)
    b = EdgeSpec(gen, nodes=torch.tensor([-0.6, -0.3, 0.1, 0.5], dtype=DT),
                 param="nodal", qi_kind="interp")
    c = EdgeSpec(LocalTrig(1.4), n=5, a=-1.5, b=0.8, param="nodal")
    specs = [[a, b, c], [c, a, b]]
    functions = [[lambda t, d=0: _poly(t, d, 0.2, -0.5, 0.7),
                  lambda t, d=0: _poly(t, d, -0.1, 0.6, -0.2), _trig],
                 [lambda t, d=0: -0.4 * _trig(t, d),
                  lambda t, d=0: _poly(t, d, 0.8, -0.1, 0.4),
                  lambda t, d=0: _poly(t, d, 0.3, 0.2, -0.9)]]
    layer = KANLayer(3, 2, specs, base="silu", base_clamp=base_clamp)
    layer.init_from_function(functions)
    weights = torch.tensor([[0.4, -0.2, 0.7], [-0.3, 0.8, 0.1]], dtype=DT)
    with torch.no_grad():
        layer.w_base.copy_(weights)
    return layer, specs, functions, weights


def _edge_expected(t, spec, fn, weight, d, base_clamp, outside):
    clamped = t.clamp(spec.a, spec.b)
    inside = (t >= spec.a) & (t <= spec.b)
    spline = fn(clamped, d)
    if d and outside == "zero":
        spline = spline * inside
    residual = weight * _silu(clamped if base_clamp else t, d)
    if d and base_clamp:
        residual = residual * inside
    return spline + residual


@pytest.mark.parametrize("base_clamp", [False, True])
@pytest.mark.parametrize("layout", ["vector", "batch", "strided"])
@pytest.mark.filterwarnings("ignore:.*inputs lie outside.*:RuntimeWarning")
def test_heterogeneous_layer_matches_analytic_edges(base_clamp, layout):
    layer, specs, functions, weights = _heterogeneous(base_clamp)
    x = torch.tensor([[-1.2, -0.6, 0.8], [0.17, 0.2, -0.73],
                      [1.0, 0.5, -1.7], [-0.4, 1.4, 0.3]], dtype=DT)
    if layout == "vector":
        x = x[0]
    elif layout == "strided":
        x = x.reshape(2, 2, 3).transpose(0, 1)
        assert not x.is_contiguous()
    for d in (0, 1, 2):
        for outside in ("boundary", "zero"):
            expected = torch.stack([
                sum(_edge_expected(x[..., p], specs[q][p], functions[q][p], weights[q, p],
                                   d, base_clamp, outside) for p in range(3))
                for q in range(2)], dim=-1)
            actual = layer(x) if d == 0 else layer.derivative(x, d, outside=outside)
            assert actual.shape == (*x.shape[:-1], 2)
            _close(actual, expected)
        # Public edge inspection uses the boundary-derivative convention.
        for q in range(2):
            for p in range(3):
                _close(layer.edge_function(q, p, x[..., p], d),
                       _edge_expected(x[..., p], specs[q][p], functions[q][p], weights[q, p],
                                      d, base_clamp, "boundary"))
    t = torch.tensor([-0.81, 0.16, 0.68], dtype=DT)
    expected = torch.stack([torch.stack([
        _edge_expected(t, specs[q][p], functions[q][p], weights[q, p], 0, base_clamp, "boundary")
        for p in range(3)], -1) for q in range(2)], -2)
    _close(layer.edge_functions(t), expected)


def test_heterogeneous_parameter_counts_and_padding():
    layer, specs, _, _ = _heterogeneous(True)
    # Two coefficient edges (6 each), two interp edges (5 each), two theta edges (11 each).
    assert layer.n_spline_coefficients() == 44
    assert layer.n_trainable() == 50
    coef = layer.coefficients()
    assert coef.shape == (2, 3, 7)
    for q, p in ((q, p) for q in range(2) for p in range(3)):
        n = specs[q][p].n_basis
        assert torch.count_nonzero(coef[q, p, n:]) == 0
        t = torch.linspace(specs[q][p].a, specs[q][p].b, 19, dtype=DT)
        with torch.no_grad():
            spline = layer.edge_function(q, p, t) - layer.w_base[q, p] * torch.nn.functional.silu(t)
        _close(layer.basis_of(q, p).dense(t) @ coef[q, p, :n], spline)
    with pytest.raises(ValueError, match="all edges"):
        layer.nodal_values()
    with pytest.raises(ValueError, match="not 'nodal'"):
        layer.nodal_points(0, 0)


@pytest.mark.parametrize("share", [False, True])
def test_kan_composition_counts_and_clip_reset(share):
    gen = Poly()
    spec = EdgeSpec(gen, n=4)
    model = KAN([2, 2, 1], spec, share_basis=share)
    model.layers[0].init_from_function([[lambda x: 0.2 * x, lambda x: 0.3 * x],
                                        [lambda x: -0.4 * x, lambda x: 0.1 * x]])
    model.layers[1].init_from_function([[lambda x: x.square(), lambda x: 0.7 * x]])
    x = torch.tensor([[0.2, -0.9], [0.3, 0.4], [-0.6, 0.5]], dtype=DT, requires_grad=True)
    y = (0.2 * x[:, 0] + 0.3 * x[:, 1]).square() + 0.7 * (-0.4 * x[:, 0] + 0.1 * x[:, 1])
    _close(model(x), y[:, None])
    (actual_grad,) = torch.autograd.grad(model(x).sum(), x)
    (expected_grad,) = torch.autograd.grad(y.sum(), x)
    _close(actual_grad, expected_grad)
    assert model.depth == 2
    assert model.n_spline_coefficients() == model.n_trainable() == 36
    model.reset_clip_stats()
    keys = {"shared"} if share else {"layer0", "layer1"}
    assert model.clip_fractions() == dict.fromkeys(keys, 0.0)
    with pytest.warns(RuntimeWarning, match="outside"):
        model(torch.tensor([[2.0, 0.0]], dtype=DT))
    # One clamped input out of four across both layers; the hidden outputs are inside.
    expected = {"shared": 0.25} if share else {"layer0": 0.5, "layer1": 0.0}
    assert model.clip_fractions() == expected
    model.reset_clip_stats()
    assert model.clip_fractions() == dict.fromkeys(keys, 0.0)


@pytest.mark.parametrize("scheme,layout", [("coef", "edge"), ("coef", "group"), ("function", "edge")])
def test_reset_with_local_generator_is_reproducible(scheme, layout):
    def make():
        return KAN([2, 3, 1], EdgeSpec(Poly(), n=6), base=["silu", None],
                   init=InitConfig(scheme=scheme, layout=layout, n_fit=101))
    a, b = make(), make()
    x = torch.tensor([[0.17, -0.32], [-0.5, 0.71]], dtype=DT)
    state = torch.random.get_rng_state().clone()
    for model in (a, b):
        model.reset_parameters(torch.Generator().manual_seed(23))
    assert torch.equal(torch.random.get_rng_state(), state)
    _close(a(x), b(x))
    old = a(x).detach().clone()
    a.reset_parameters(torch.Generator().manual_seed(24))
    assert not torch.allclose(a(x), old)


@pytest.mark.parametrize("share", [False, True])
@pytest.mark.parametrize("param", ["coef", "nodal"])
def test_checkpoint_roundtrip_and_resume_training(share, param):
    def make():
        gen = LocalTrig(1.7, trainable=True)
        model = KAN([2, 2, 1], EdgeSpec(gen, n=5, param=param), share_basis=share,
                    base=["silu", None])
        return model, gen, torch.optim.Adam(model.parameters(), lr=0.015)

    def step(model, gen, opt, x, target):
        opt.zero_grad()
        loss = (model(x) - target).square().mean()
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        assert gen.gamma.grad.abs() > 1e-12
        opt.step()
        return loss.detach()

    source, gen, opt = make()
    source.reset_parameters(torch.Generator().manual_seed(47))
    x = torch.tensor([[-0.7, 0.2], [0.4, -0.3], [0.6, 0.75]], dtype=DT)
    target = (0.2 * x[:, :1] - x[:, 1:].square())
    first = gen.gamma.detach().clone()
    for _ in range(3):
        step(source, gen, opt, x, target)
    assert not torch.equal(gen.gamma.detach(), first)
    # Save immediately after the update, before a new forward can rebuild a stale Lambda.
    buf = io.BytesIO()
    torch.save({"model": source.state_dict(), "optimizer": opt.state_dict()}, buf)
    buf.seek(0)
    restored, gen2, opt2 = make()
    checkpoint = torch.load(buf, weights_only=True)
    restored.load_state_dict(checkpoint["model"], strict=True)
    opt2.load_state_dict(checkpoint["optimizer"])
    assert source.n_trainable() == source.n_spline_coefficients() + 4 + 1
    with torch.no_grad():
        _close(restored(x), source(x))
    _close(step(restored, gen2, opt2, x, target), step(source, gen, opt, x, target))
    _close(gen2.gamma, gen.gamma)
    _close(restored(x), source(x))


@pytest.mark.parametrize("param", ["coef", "nodal"])
def test_sparse_layer_matches_dense_contraction_and_backward(param):
    # Arbitrary edge values (not necessarily in the generating space), with all
    # groups sharing a basis. The dense oracle uses no layer evaluation methods.
    spec = EdgeSpec(LocalTrig(1.2), n=5, param=param, qi_kind="theta")
    layer = KANLayer(3, 2, spec, base=None)
    with torch.no_grad():
        for q in range(2):
            for p in range(3):
                g, r = layer.edge_slot(q, p)
                row = layer.params[g][r]
                t = torch.arange(row.numel(), dtype=DT)
                row.copy_(torch.sin(0.7 * t + 0.3 * p) + (q + 1) * 0.17 * t)
    x = torch.tensor([[-0.91, -0.22, 0.73], [0.17, 0.62, -0.53],
                      [0.55, -0.78, 0.25]], dtype=DT, requires_grad=True)
    outputs = []
    for q in range(2):
        edges = []
        for p in range(3):
            g, r = layer.edge_slot(q, p)
            c = layer.params[g][r]
            if param == "nodal":
                c = layer.lam_matrix(q, p) @ c
            edges.append(layer.basis_of(q, p).dense(x[:, p]) @ c)
        outputs.append(sum(edges))
    expected = torch.stack(outputs, -1)
    actual = layer(x)
    _close(actual, expected)
    weight = torch.tensor([[0.1, -0.4], [0.8, 0.2], [-0.3, 0.6]], dtype=DT)
    variables = (x, *layer.parameters())
    g_actual = torch.autograd.grad((actual * weight).sum(), variables)
    g_expected = torch.autograd.grad((expected * weight).sum(), variables)
    for got, want in zip(g_actual, g_expected):
        _close(got, want)


def _three_output_layer(layout):
    specs = [EdgeSpec(Poly(), n=4), EdgeSpec(Poly(), n=4)]
    return KANLayer(1, 3, [[specs[index]] for index in layout])


@pytest.mark.parametrize("legacy", [False, True])
def test_checkpoint_validates_edge_routing_before_loading(legacy):
    source = _three_output_layer([0, 0, 1])
    target = _three_output_layer([0, 1, 0])
    x = torch.tensor([[-0.42], [0.71]], dtype=DT)
    before = target(x).detach()
    state = source.state_dict()
    if legacy:
        state.pop("_topology")
    with pytest.raises(RuntimeError, match="Checkpoint topology"):
        target.load_state_dict(state, strict=not legacy)
    torch.testing.assert_close(target(x), before)
    restored = _three_output_layer([0, 0, 1])
    restored.load_state_dict(state, strict=True)
    torch.testing.assert_close(restored(x), source(x))


@pytest.mark.parametrize("cross_layer", [False, True])
@pytest.mark.parametrize("strict", [False, True])
def test_checkpoint_checks_generator_sharing_before_loading(cross_layer, strict):
    def make(shared):
        left = LocalTrig(1.2, trainable=True)
        right = left if shared else LocalTrig(2.1, trainable=True)
        edges = [EdgeSpec(left, n=4), EdgeSpec(right, n=6)]
        return KAN([1, 1, 1], edges) if cross_layer else KANLayer(2, 1, edges)

    source = make(shared=False)
    target = make(shared=True)
    before = {k: v.clone() for k, v in target.state_dict().items()}
    state = source.state_dict()
    with pytest.raises(RuntimeError, match="Checkpoint generator sharing"):
        target.load_state_dict(state, strict=strict)
    for key, value in target.state_dict().items():
        torch.testing.assert_close(value, before[key])

    matching = make(shared=False)
    for checkpoint in (state, {k: v for k, v in state.items() if not k.endswith("_generator_aliases_v1")}):
        matching.load_state_dict(checkpoint, strict=True)
        x = torch.tensor([[0.25], [-0.4]], dtype=DT)
        if not cross_layer:
            x = torch.cat((x, 0.5 * x), dim=1)
        _close(matching(x), source(x))


def test_custom_base_is_a_whole_input_residual_not_an_edge_function():
    base = torch.nn.Linear(2, 2, bias=False, dtype=DT)
    model = KAN([2, 1], EdgeSpec(Poly()), base=base, base_clamp=False)
    layer = model.layers[0]
    x = torch.tensor([[0.2, 0.7], [-0.4, 0.3]], dtype=DT)
    with torch.no_grad():
        base.weight.copy_(torch.tensor([[0., 1.], [1., 0.]], dtype=DT))
        layer.w_base.copy_(torch.tensor([[1., 0.]], dtype=DT))
    t = x[:, 0]
    with pytest.raises(ValueError, match="include_base=False"):
        layer.edge_function(0, 0, t)
    with pytest.raises(ValueError, match="include_base=False"):
        layer.edge_functions(t)
    with pytest.raises(ValueError, match="include_base=False"):
        model.layer_edge_functions(0, t)
    _close(model.layer_edge_functions(0, t, include_base=False)[..., 0, 0],
           layer.edge_function(0, 0, t, include_base=False))
    splines = sum(layer.edge_function(0, p, x[:, p], include_base=False) for p in range(2))
    _close(model(x)[:, 0], splines + x[:, 1])


def test_checkpoint_distinguishes_nodal_operators_with_the_same_shapes():
    source = KANLayer(1, 1, EdgeSpec(Poly(), param="nodal", qi_kind="schoenberg"))
    target = KANLayer(1, 1, EdgeSpec(Poly(), param="nodal", qi_kind="interp"))
    state = source.state_dict()
    assert state["_lam0"].shape == target.state_dict()["_lam0"].shape
    with pytest.raises(RuntimeError, match="Checkpoint topology"):
        target.load_state_dict(state)


@pytest.mark.parametrize("checked_first", [False, True])
def test_shared_basis_honours_check_from_either_edge(checked_first):
    gen = Trig(2 * math.pi)
    unchecked = EdgeSpec(gen, n=2, check=False)
    checked = EdgeSpec(gen, n=2, check=True)
    specs = [[checked], [unchecked]] if checked_first else [[unchecked], [checked]]
    with pytest.raises(ValueError, match="Wronskian check failed"):
        KANLayer(1, 2, specs)


def test_checked_layer_validates_a_previously_unchecked_shared_basis():
    gen = Trig(2 * math.pi)
    cache = {}
    KANLayer(1, 1, EdgeSpec(gen, n=2, check=False), basis_cache=cache)
    with pytest.raises(ValueError, match="Wronskian check failed"):
        KANLayer(1, 1, EdgeSpec(gen, n=2, check=True), basis_cache=cache)


def test_validated_basis_stays_shared_with_unchecked_layer():
    gen = Poly()
    cache = {}
    unchecked = KANLayer(1, 1, EdgeSpec(gen, n=4, check=False), basis_cache=cache)
    shared = unchecked.basis_of(0, 0)
    assert shared.wronskian_report is None
    checked = KANLayer(1, 1, EdgeSpec(gen, n=4, check=True), basis_cache=cache)
    assert checked.basis_of(0, 0) is shared
    assert shared.wronskian_report["status"] == "ok"
