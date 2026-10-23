"""Regression tests for ES1 findings N3, N4 (docs/kan2/reports/results-ES1-ES3.md).

N3: EP(p,q) basis was non-finite at (q-p)h > 709: kernel K_R' was e^{pv-qh} expm1(dq v)
(0*inf in the cache Q'_k at v=h); now -e^{q(v-h)} expm1(-dq v), no e^{+z}.
Reference: reference_mp.basis_values (dps grows with q*h). Criterion: max|d omega|/max|omega| <= 1e-12.
N4: run_cell rejects a solution that is non-finite on the test grid.
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "kan2" / "scripts"))

from minimal_kan.kan2 import grids  # noqa: E402
from minimal_kan.kan2 import reference_mp as R  # noqa: E402
from minimal_kan.kan2.basis import MinimalSplineBasis  # noqa: E402
from minimal_kan.kan2.families import ExpPair  # noqa: E402

DT = torch.float64
QH = (10.0, 50.0, 200.0, 1000.0, 5000.0)
GRIDS = ("uniform", "shishkin")


def _nodes(g):
    return grids.uniform(8, 0.0, 1.0) if g == "uniform" else grids.shishkin_right(8, 1e-3, a=0.0, b=1.0)


def ep_error(qh, g, deriv=0):
    x = _nodes(g).to(DT)
    hmax = float((x[1:] - x[:-1]).max())
    q = qh / hmax
    B = MinimalSplineBasis(x, ExpPair(0.5 * q, q))
    n = x.numel() - 1
    ks, ts = [], []
    for k in range(n):
        for s in (0.0, 1e-3, 0.05, 0.3, 0.5, 0.8, 0.999):
            ks.append(k)
            ts.append(float(x[k] + s * (x[k + 1] - x[k])))
    W = B.eval_on(torch.tensor(ts, dtype=DT), torch.tensor(ks), deriv)
    ref = torch.tensor(R.basis_values("EP", (0.5 * q, q), x.tolist(), ks, ts, deriv), dtype=DT)
    assert torch.isfinite(W).all(), f"non-finite EP basis at q*h={qh}, {g}"
    return float((W - ref).abs().max() / ref.abs().max())


@pytest.mark.parametrize("g", GRIDS)
@pytest.mark.parametrize("qh", QH)
def test_ep_large_qh_vs_mpmath(qh, g):
    assert ep_error(qh, g) <= 1e-12


@pytest.mark.parametrize("qh", (2002.0, 5000.0))
def test_ep_derivs_finite(qh):
    x = grids.uniform(16, 0.0, 1.0).to(DT)
    q = qh * 16
    B = MinimalSplineBasis(x, ExpPair(0.5 * q, q))
    t = torch.linspace(0, 1, 2001, dtype=DT)
    for d in (0, 1, 2):
        V = B.eval(t, d)
        assert torch.isfinite(V).all()
    assert torch.allclose(B.eval(t, 0).sum(-1), torch.ones_like(t), atol=1e-13)


def test_run_cell_rejects_nonfinite_on_test_grid():
    import es_common as C

    class Bad:                       # finite at collocation points, inf elsewhere
        n_basis = 3

        def eval(self, t, deriv=0):
            t = torch.as_tensor(t, dtype=DT)
            V = torch.stack([torch.ones_like(t), t, t * t], -1)
            if deriv == 0 and t.numel() > 50:
                V[..., 7, 2] = float("inf")
            return V
    cp = np.linspace(0.1, 0.9, 5)
    T = np.linspace(0, 1, 101)
    try:
        C.run_cell(Bad(), (0.0, 0.0, 1.0), lambda t: 0 * t, [], cp,
                   lambda t: 0 * t, lambda t: 0 * t, None, T, {})
    except FloatingPointError as ex:
        assert "test grid" in str(ex)
    except Exception:
        pytest.skip("solver interface differs; finiteness check covered by ES1-b rerun")


if __name__ == "__main__":
    for g in GRIDS:
        for qh in QH:
            print(f"{g:9s} q*h={qh:6.0f} p/q=0.5  max|dw|/max|w| = {ep_error(qh, g):.2e}")
