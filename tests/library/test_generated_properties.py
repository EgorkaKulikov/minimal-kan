"""Reproducible generative tests; the seed and family identify each failing case."""
import pytest
import torch

from minimal_kan import basis as B, fit as F, nn as N

DT = torch.float64
SEEDS = (7, 31, 59, 103, 251, 997)


def close(a, b):
    torch.testing.assert_close(a, b, atol=2e-8, rtol=2e-9)


def case(family, seed):
    g = torch.Generator().manual_seed(seed)
    n = int(torch.randint(3, 10, (), generator=g))
    nodes = B.grid.random_perturbed(n, seed, mu=3, a=-.6, b=1.1)
    p, q = (.4 + torch.rand(2, generator=g, dtype=DT)).tolist()
    par, gen = {
        "B": ((), B.Poly()), "T": ((p,), B.LocalTrig(p)),
        "H": ((p, p), B.LocalHyp(p)), "EP": ((p, p+q), B.ExpPair(p, p+q)),
        "TE": ((p,), B.TExp(p)), "ET": ((p, q), B.ExpTrig(p, q)),
    }[family]
    k = torch.arange(n).repeat_interleave(3)
    t = nodes[k] + (.05 + .9*torch.rand(k.shape, generator=g, dtype=DT))*nodes.diff()[k]
    return g, B.MinimalSplineBasis(nodes, gen), par, k, t


@pytest.mark.reference
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("family", ["B", "T", "H", "EP", "TE", "ET"])
def test_generated_basis_against_definition_and_refinement(family, seed):
    g, basis, par, k, t = case(family, seed)
    coef = torch.randn(2, basis.n_basis, generator=g, dtype=DT)
    mid = (basis.x[:-1] + basis.x[1:])/2
    new = torch.cat([basis.x, mid]).sort().values
    updated, refined = F.refine(basis, coef, new, return_basis=True)
    for d in (0, 1, 2):
        idx, values = basis.sparse(t, d)
        assert torch.equal(idx, k[:, None]+torch.arange(3))
        close(values.sum(-1), torch.full_like(t, float(d == 0)))
        if d < 2:
            expected = B.reference.basis_values(family, par, basis.x.tolist(), k.tolist(), t.tolist(), d)
            close(values, torch.tensor(expected, dtype=DT))
        close(basis.dense(t, d) @ coef.T, refined.dense(t, d) @ updated.T)
    # A batch permutation must commute with evaluation, even for repeated cells.
    order = torch.randperm(t.numel(), generator=g)
    close(basis.dense(t[order]), basis.dense(t)[order])


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("param", ["coef", "nodal"])
def test_generated_heterogeneous_batch_and_gradients(seed, param):
    g = torch.Generator().manual_seed(seed)
    specs = [N.EdgeSpec(B.Poly(), n=4), N.EdgeSpec(B.LocalTrig(1.3), n=6, param=param),
             N.EdgeSpec(B.LocalHyp(.9), n=5, param=param, qi_kind="interp")]
    layer = N.KANLayer(3, 2, [specs, specs[::-1]], base="silu")
    layer.reset_parameters(g)
    x = (.9*torch.rand(2, 5, 3, generator=g, dtype=DT)-.45).transpose(0, 1).requires_grad_()
    y = layer(x)
    expected = torch.stack([sum(layer.edge_function(q, p, x[..., p]) for p in range(3))
                            for q in range(2)], -1)
    close(y, expected)
    w = torch.randn(y.shape, generator=g, dtype=DT)
    args = (x, *layer.parameters())
    for a, b in zip(torch.autograd.grad((y*w).sum(), args),
                    torch.autograd.grad((expected*w).sum(), args)):
        close(a, b)
    close(layer(x.flip(0)), y.flip(0))
