"""NU-03: Hyp(p, q, trainable=True) follows steps of p and q and differentiates in both."""
import pytest
import torch

from minimal_kan.basis import Hyp, MinimalSplineBasis

DT = torch.float64
T = torch.linspace(-0.97, 0.97, 23, dtype=DT)
W = torch.linspace(0.3, 1.7, 10, dtype=DT)


@pytest.mark.parametrize("p0,q0", [(2.0, 2.0), (1.5, 2.5)])
def test_hyp_trainable_gradcheck_p_and_q(p0, q0):
    gen = Hyp(p0, q0, trainable=True)
    B = MinimalSplineBasis.uniform(8, -1.0, 1.0, gen)

    def f(p, q):
        with torch.no_grad():
            gen.p.copy_(p)
            gen.q.copy_(q)
        return B.dense(T) @ W

    def g(p, q):          # differentiable path through the module parameters
        gen.p.data, gen.q.data = p.detach().clone(), q.detach().clone()
        out = B.dense(T) @ W
        gp, gq = torch.autograd.grad(out.sum(), (gen.p, gen.q))
        return gp, gq

    p = torch.tensor(p0, dtype=DT)
    q = torch.tensor(q0, dtype=DT)
    gp, gq = g(p, q)
    eps = 1e-6
    fd_p = float((f(p + eps, q).sum() - f(p - eps, q).sum()) / (2 * eps))
    fd_q = float((f(p, q + eps).sum() - f(p, q - eps).sum()) / (2 * eps))
    assert gq is not None
    assert abs(float(gp) - fd_p) <= 1e-6 * max(1.0, abs(fd_p))
    assert abs(float(gq) - fd_q) <= 1e-6 * max(1.0, abs(fd_q))


def test_hyp_trainable_q_step_changes_basis():
    gen = Hyp(2.0, 2.0, trainable=True)
    B = MinimalSplineBasis.uniform(8, -1.0, 1.0, gen)
    with torch.no_grad():
        v0 = B.dense(T).clone()
        gen.q.fill_(3.0)
        v1 = B.dense(T)
    ref = MinimalSplineBasis.uniform(8, -1.0, 1.0, Hyp(2.0, 3.0)).dense(T)
    assert float((v1 - v0).abs().max()) > 1e-3
    assert float((v1 - ref).abs().max()) <= 1e-12


def test_hyp_fixed_equal_rates_stays_shift_invariant():
    assert Hyp(2.0, 2.0).shift_invariant and not Hyp(1.0, 2.0).shift_invariant
