"""Each residual edge uses the domain of its own input basis."""
import pytest
import torch

from minimal_kan.baselines import ChebyshevBasis, EdgeKANLayer

DT = torch.float64


@pytest.mark.parametrize("base", ["silu_clamped", "silu"])
@pytest.mark.parametrize("shared", [False, True])
def test_per_input_base_domains_match_independent_residual(base, shared):
    domains = [(-1., 1.), (-1., 1.) if shared else (2., 4.)]
    bases = [ChebyshevBasis(3, a, b, clamp=True) for a, b in domains]
    layer = EdgeKANLayer(2, 2, bases[0] if shared else bases, base=base)
    w = torch.tensor([[.7, -.2], [-.4, .9]], dtype=DT)
    with torch.no_grad():
        layer.coef.zero_()
        layer.w_base.copy_(w)
    x = torch.tensor([[-1.2, 3.], [.4, 5.], [.3, .7]], dtype=DT, requires_grad=True)
    def residual(z):
        if base == "silu_clamped":
            z = torch.stack([z[..., p].clamp(a, b) for p, (a, b) in enumerate(domains)], -1)
        return torch.nn.functional.silu(z)
    expected = residual(x) @ w.T
    actual = layer(x)
    torch.testing.assert_close(actual, expected)
    for got, want in zip(torch.autograd.grad(actual.sum(), (x, layer.w_base)),
                         torch.autograd.grad((residual(x) @ layer.w_base.T).sum(), (x, layer.w_base))):
        torch.testing.assert_close(got, want)
    t = torch.tensor([-1.3, .2, 2.8, 5.], dtype=DT)
    r = residual(t[:, None].expand(-1, 2))
    torch.testing.assert_close(layer.edge_functions(t), r[:, None, :] * w)
