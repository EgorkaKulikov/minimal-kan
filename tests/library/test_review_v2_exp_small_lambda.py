"""NU-05: ExpRates / DampedTrig keep full accuracy at small lambda*h and are not falsely rejected."""
import pytest
import torch

from minimal_kan.basis import DampedTrig, ExpRates, MinimalSplineBasis, reference

DT = torch.float64


def _rel_err(gen, fam, par, x):
    B = MinimalSplineBasis(x, gen)
    n = x.numel() - 1
    ks = [k for k in range(n) for _ in range(3)]
    ts = [float(x[k] + s * (x[k + 1] - x[k])) for k in range(n) for s in (0.13, 0.5, 0.91)]
    ref = torch.tensor(reference.basis_values(fam, par, x.tolist(), ks, ts), dtype=DT)
    lib = B.eval_on(torch.tensor(ts, dtype=DT), torch.tensor(ks))
    return float((lib - ref).abs().max() / ref.abs().max())


@pytest.mark.reference
@pytest.mark.parametrize("lam_h", [1e-8, 1e-6, 1e-4])
def test_small_lambda_h_full_accuracy(lam_h):
    x = torch.linspace(-1.0, 1.0, 9, dtype=DT)
    lam = lam_h / 0.25
    assert _rel_err(ExpRates(-lam, -2 * lam), "EP", (lam, 2 * lam), x) <= 1e-14
    assert _rel_err(DampedTrig(lam, lam), "ET", (lam, lam), x) <= 1e-14


@pytest.mark.reference
def test_small_lambda_h_geometric_grid():
    x = torch.tensor([-1.0 + 2.0 * (1 - 0.6 ** k) / (1 - 0.6 ** 8) for k in range(9)], dtype=DT)
    lam = 1e-8 / float((x[1:] - x[:-1]).max())
    assert _rel_err(ExpRates(-lam, -2 * lam), "EP", (lam, 2 * lam), x) <= 1e-14


@pytest.mark.parametrize("gen", [ExpRates(-4.0, -8.0), DampedTrig(2.0, 1.4), DampedTrig(4.0, 1.4)])
def test_large_rate_not_falsely_rejected(gen):
    B = MinimalSplineBasis.uniform(8, -1.0, 1.0, gen)
    assert B.wronskian_report["status"] == "ok"
    t = torch.linspace(-1.0, 1.0, 101, dtype=DT)
    assert float((B.dense(t).sum(-1) - 1.0).abs().max()) <= 1e-13
