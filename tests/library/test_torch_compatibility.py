"""Execution contracts for the quadratic spline basis and KANLayer."""
import pytest
import torch

from minimal_kan.basis import MinimalSplineBasis, Poly, Trig
from minimal_kan.nn import EdgeSpec, KANLayer, KANLinear

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))]
DTYPES = [torch.float64, torch.float32, torch.float16, torch.bfloat16]


def inputs(device, dtype=torch.float64):
    return torch.linspace(-.91, .87, 12, device=device, dtype=dtype).reshape(2, 3, 2).requires_grad_()


def layer(param="coef"):
    return KANLayer(2, 2, EdgeSpec(Trig(1.23, trainable=True), n=6, param=param), base="silu")


def evaluate(fn, module, x):
    y = fn(x)
    grads = torch.autograd.grad(y.square().sum(), (x, *module.parameters()))
    assert all(t.isfinite().all() for t in (y, *grads))
    return y, *grads


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", ["basis", "layer"])
def test_fullgraph(device, kind):
    module = (MinimalSplineBasis.uniform(6, -1, 1, Poly()) if kind == "basis" else layer()).to(device)
    x = inputs(device)
    expected = evaluate(module, module, x)
    actual = evaluate(torch.compile(module, fullgraph=True), module, x)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("order", [0, 1, 2])
def test_vmap(device, order):
    model = layer().to(device)
    basis = model.bases[0]
    x = inputs(device)
    for module, fn in [(basis, lambda t: basis(t, order)),
                       (model, lambda t: model.derivative(t, order) if order else model(t))]:
        mapped = torch.vmap(torch.vmap(fn))
        torch.testing.assert_close(mapped(x), fn(x))
        if order == 0:
            torch.testing.assert_close(evaluate(mapped, module, x), evaluate(fn, module, x))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("param", ["coef", "nodal"])
def test_precision_and_restore(device, dtype, param):
    source = layer(param)
    x = inputs(device, dtype)
    # Compare at the exact coordinates representable by the input dtype.
    ref = x.detach().cpu().double().requires_grad_()
    model = layer(param).to(device=device, dtype=dtype)
    # Exercise the existing QI cache after moving, before loading invalidates it.
    evaluate(model, model, x)
    model.load_state_dict(source.state_dict())
    assert all(t.device == x.device for t in (*model.parameters(), *model.buffers()))
    assert all(t.dtype == torch.float64 for t in (*model.parameters(), *model.buffers())
               if t.is_floating_point())
    torch.testing.assert_close(model.coefficients().cpu(), source.coefficients())
    for order in range(3):
        torch.testing.assert_close(model.bases[0](x, order).cpu(), source.bases[0](ref, order))
        if order:
            torch.testing.assert_close(model.derivative(x, order).cpu(), source.derivative(ref, order))
    expected = evaluate(source, source, ref)
    actual = evaluate(model, model, x)
    for result, target in zip(actual, expected):
        torch.testing.assert_close(result.cpu(), target.to(result.dtype))


@pytest.mark.parametrize("device", DEVICES)
def test_autocast_training(device):
    dtype = torch.float16 if device == "cuda" else torch.bfloat16
    model = KANLinear(2, 2).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=.01)
    scaler = torch.amp.GradScaler(device, init_scale=128, enabled=device == "cuda")
    x = inputs(device, torch.float32)
    # Pass activations from a real autocast matmul through the dtype-preserving adapter.
    with torch.autocast(device, dtype=dtype):
        activations = x @ torch.eye(2, device=device)
    assert activations.dtype == dtype
    before = model.layer.coefficients().detach().clone()
    expected = model(activations)
    derivative = model.layer.derivative(activations)
    with torch.autocast(device, dtype=dtype):
        output = model(activations)
        assert output.dtype == dtype
        torch.testing.assert_close(output, expected)
        torch.testing.assert_close(model.layer.derivative(activations), derivative)
        loss = output.float().square().mean()
    scaler.scale(loss).backward()
    assert x.grad.isfinite().all()
    scaler.unscale_(optimizer)
    assert all(p.grad.isfinite().all() for p in model.parameters())
    scaler.step(optimizer)
    scaler.update()
    assert not torch.equal(before, model.layer.coefficients())
