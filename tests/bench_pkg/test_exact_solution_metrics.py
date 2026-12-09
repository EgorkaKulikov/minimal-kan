"""Analytic solutions and error metrics of ES1, ES3 and ES5."""
import math

import mpmath as mp
import numpy as np
import pytest
import torch

from minimal_kan_bench.common import ode_exact as O, pde_train as P
from minimal_kan_bench.common.pde_problems import Problem
from minimal_kan_bench.suites.pde_e import _det as D

DT = torch.float64


@pytest.mark.parametrize('eps', [.1, .01, .0001])
@pytest.mark.parametrize('fid', ['a', 'f1', 'f2'])
def test_boundary_layer_exact_value_preserves_small_values(fid, eps):
    u = O.problem('a', eps)['u'] if fid == 'a' else O.es1_exact(fid, eps)[0]
    points = np.array([0., 1e-20, 1e-12, .125, .5, .875, np.nextafter(1., 0.), 1.])
    with mp.workdps(80):
        e = mp.mpf(eps)
        z = mp.exp(-1/e)
        def exact(t):
            t = mp.mpf(float(t))
            if t == 0 or t == 1:
                return 0.
            if fid == 'a':
                return float(1 - (mp.exp(-t/e)+mp.exp(-(1-t)/e))/(1+z))
            k = int(fid == 'f2')
            a = k*e/(1+(mp.pi*e)**2)
            b = k/(mp.pi*(1+(mp.pi*e)**2))
            c2 = (2*a-1)/(1-z)
            return float(t+a*mp.cos(mp.pi*t)+b*mp.sin(mp.pi*t)-a-c2*z+c2*mp.exp(-(1-t)/e))
        expected = np.array([exact(t) for t in points])
    np.testing.assert_allclose(u(points), expected, rtol=3e-13, atol=0)


@pytest.mark.parametrize('pid', list('abcd'))
def test_es3_exact_solution_satisfies_equation_and_boundary_data(pid):
    p = O.problem(pid, .01)
    t = np.linspace(p['a'], p['b'], 101)
    c0, c1, c2 = p['co'](t)
    residual = c0*p['u'](t)+c1*p['du'](t)+c2*p['d2u'](t)-p['f'](t)
    np.testing.assert_allclose(residual, 0., atol=1e-13)
    for x, d, val in p['bc']:
        assert [p['u'], p['du'], p['d2u']][d](x) == pytest.approx(val, abs=1e-14)


@pytest.mark.parametrize('kind', ['buffer', 'parameter'])
def test_constant_pde_prediction_has_zero_input_derivatives(kind):
    class Zero(torch.nn.Module):
        def __init__(self):
            super().__init__()
            value = torch.zeros((), dtype=DT)
            if kind == 'parameter':
                self.c = torch.nn.Parameter(value)
            else:
                self.register_buffer('c', value)
        def forward(self, x):
            return self.c.expand(x.shape[0], 1)
    pb = Problem('P1', 1)
    x = torch.tensor([[.2, .1], [.8, .3], [1.7, .9]], dtype=DT)
    result = P.metrics(Zero(), pb, x, x)
    assert {k: result[k] for k in ('E', 'E_inf', 'E_dx', 'E_dy')} == dict(E=1., E_inf=1., E_dx=1., E_dy=1.)


@pytest.mark.parametrize('task,par', [('P1', 2), ('P2', 4), ('P3', .05), ('P4', 8)])
def test_pde_metrics_match_independent_exact_values_and_derivatives(task, par):
    pb = Problem(task, par)
    f = torch.tensor([[.2, .1], [.37, .3], [.8, .9]], dtype=DT)
    lo = torch.tensor([a for a, b in pb.dom], dtype=DT)
    hi = torch.tensor([b for a, b in pb.dom], dtype=DT)
    X = lo + f*(hi-lo)
    x, y = X.T
    if task == 'P1':
        e = torch.exp(-par**2*y)
        u = e*torch.sin(par*x)
        dx, dy = par*e*torch.cos(par*x), -par**2*u
    elif task == 'P2':
        w = par*math.pi
        u = torch.sin(w*x)*torch.sin(w*y)
        dx, dy = w*torch.cos(w*x)*torch.sin(w*y), w*torch.sin(w*x)*torch.cos(w*y)
    elif task == 'P3':
        e = torch.exp((x-1)/par)
        g = (e-math.exp(-1/par))/(-math.expm1(-1/par))
        u = g*torch.sin(math.pi*y)
        dx = e/(par*(-math.expm1(-1/par)))*torch.sin(math.pi*y)
        dy = math.pi*g*torch.cos(math.pi*y)
    else:
        k = math.sqrt(par/2)
        e = torch.exp(-k*x)
        angle = par*y-k*x
        u = e*torch.cos(angle)
        dx = k*e*(torch.sin(angle)-torch.cos(angle))
        dy = -par*e*torch.sin(angle)
    model = torch.nn.Linear(2, 1, dtype=DT)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[.3, -.7]], dtype=DT))
        model.bias.fill_(.1)
    pred = .3*x-.7*y+.1
    def rel(a, b):
        return float(torch.linalg.norm(a-b)/torch.linalg.norm(b))
    with torch.no_grad():
        result = P.metrics(model, pb, X, X)
    assert result['E'] == pytest.approx(rel(pred, u), rel=1e-13)
    assert result['E_inf'] == pytest.approx(float((pred-u).abs().max()/u.abs().max()), rel=1e-13)
    assert result['E_dx'] == pytest.approx(rel(torch.full_like(x, .3), dx), rel=1e-13)
    assert result['E_dy'] == pytest.approx(rel(torch.full_like(y, -.7), dy), rel=1e-13)


def test_pde_metrics_reject_wrong_sample_shape():
    class Transposed(torch.nn.Module):
        def forward(self, x):
            return x[:, 0].unsqueeze(0)
    x = torch.tensor([[.2, .1], [.8, .3], [1.7, .9]], dtype=DT)
    with pytest.raises(ValueError, match='prediction shape'):
        P.metrics(Transposed(), Problem('P1', 1), x, x)


def test_deterministic_pde_failure_is_not_recorded_as_ok(monkeypatch):
    class Invalid(torch.nn.Module):
        def forward(self, x):
            return x[:, 0]*math.nan
    pb = Problem('P1', 1)
    x = torch.tensor([[.2, .1], [.8, .3], [1.7, .9]], dtype=DT)
    monkeypatch.setattr(pb, 'train_points', lambda: x)
    monkeypatch.setattr(pb, 'test_grid', lambda: x)
    monkeypatch.setattr(D, 'Problem', lambda *args: pb)
    monkeypatch.setattr(D.M, 'interval2', lambda *args: (-2., 2.))
    monkeypatch.setitem(D.BUILDS, 'A1', ('lsq', lambda *args: Invalid()))
    result = D.run_det('P1', 1, 'A1')
    assert result['status'] == 'error'
    assert 'non-finite' in result['error']


def test_nonfinite_hidden_values_are_not_in_range():
    class Invalid(torch.nn.Module):
        def forward(self, x):
            return x*math.nan
    class Zero(torch.nn.Module):
        def forward(self, x):
            return torch.zeros_like(x[:, :1])
    net = P.M.Net(torch.nn.Sequential(Invalid(), Zero()), [1., 1.], [0., 0.])
    x = torch.tensor([[.2, .1], [.8, .3], [1.7, .9]], dtype=DT)
    with pytest.raises(FloatingPointError, match='non-finite hidden'):
        P.metrics(net, Problem('P1', 1), x, x, (-2., 2.))
