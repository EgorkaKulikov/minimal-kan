"""Chebyshev (T-system) property of V_phi = span{1, rho, sigma} on one cell (former q_cheb_cell.py).

Used by thm:Q-class(iv) and the remark after lem:Q-nodal (new-kan2 sec6-qi-theory.tex): for B, E, tE,
H (0 < |p| <= |q|) on any cell and for ET, T on cells with beta h < pi, a nonzero element of V_phi has at
most two zeros counted with multiplicity. Tests: (R) random combinations, sign changes + touchings on a
grid; (A) adversarial u = det[phi(t1), phi(t2), phi(t)] and det[phi(t0), phi'(t0), phi(t)]: the quotient by
(t-t1)(t-t2) resp. (t-t0)^2 keeps its sign <=> no third zero. Beyond the threshold (ET beta h >= 1.5 pi,
T gamma h > 2 pi, H with |p| > |q| on a cell containing the zero t* = 0.65848 of W) a third zero exists.
Stored output: data/q_cheb_cell.txt. Pure numpy, no library code.
"""
import numpy as np
import pytest

N = 2001
FAMS = ['B', 'E', 'tE', 'H', 'ET', 'T']


def fam(name, par):
    e = np.exp
    if name == 'B':
        f = lambda t: [t, t ** 2]; d = lambda t: [1 + 0 * t, 2 * t]  # noqa: E702,E731
    elif name == 'E':
        p, q = par
        f = lambda t: [e(-p * t), e(-q * t)]; d = lambda t: [-p * e(-p * t), -q * e(-q * t)]  # noqa: E702,E731
    elif name == 'tE':
        l, = par  # noqa: E741
        f = lambda t: [t, e(-l * t)]; d = lambda t: [1 + 0 * t, -l * e(-l * t)]  # noqa: E702,E731
    elif name == 'H':
        p, q = par
        f = lambda t: [np.sinh(p * t), np.cosh(q * t)]  # noqa: E731
        d = lambda t: [p * np.cosh(p * t), q * np.sinh(q * t)]  # noqa: E731
    elif name == 'ET':
        a, b = par
        c, s = np.cos, np.sin
        f = lambda t: [e(-a * t) * c(b * t), e(-a * t) * s(b * t)]  # noqa: E731
        d = lambda t: [e(-a * t) * (-a * c(b * t) - b * s(b * t)), e(-a * t) * (-a * s(b * t) + b * c(b * t))]  # noqa: E731
    else:  # 'T'
        g, = par
        f = lambda t: [np.sin(g * t), np.cos(g * t)]; d = lambda t: [g * np.cos(g * t), -g * np.sin(g * t)]  # noqa: E702,E731
    P = lambda t: np.array([np.ones_like(t)] + f(t))  # noqa: E731
    D = lambda t: np.array([np.zeros_like(t)] + d(t))  # noqa: E731
    return P, D


def col(F, x):
    return F(np.array([x]))[:, 0]


def check(rng, P, D, a, h, nc=50, nadv=50):
    t = np.linspace(a, a + h, N)
    Ph = P(t)
    C = rng.standard_normal((nc, 3)) / np.abs(Ph).max(axis=1)
    U = C @ Ph
    s = (np.diff(np.sign(U), axis=1) != 0).sum(1)
    A = np.abs(U)
    m = (A[:, 1:-1] < A[:, :-2]) & (A[:, 1:-1] < A[:, 2:]) & (A[:, 1:-1] < 1e-9 * A.max(1, keepdims=True))
    zmax = int((s + 2 * m.sum(1)).max())
    worst = np.inf
    for i in range(nadv):
        if i % 3 == 0:  # double zero at t0
            t0 = a + h * rng.random()
            c = np.cross(col(P, t0), col(D, t0))
            den = (t - t0) ** 2
            mask = np.abs(t - t0) > 1e-3 * h
        else:
            t1, t2 = np.sort(a + h * rng.random(2))
            c = np.cross(col(P, t1), col(P, t2))
            den = (t - t1) * (t - t2)
            mask = (np.abs(t - t1) > 1e-3 * h) & (np.abs(t - t2) > 1e-3 * h)
        q = (c @ Ph)[mask] / den[mask]
        r = q.min() / q.max() if q.max() > 0 else q.max() / q.min()
        worst = min(worst, r)
    return zmax, worst


def rnz(rng, lo, hi):
    return rng.choice([-1, 1]) * rng.uniform(lo, hi)


def sample(rng, name):
    a0 = rng.uniform(-2, 2)
    if name == 'B':
        return (), a0, rng.uniform(.05, 6)
    if name == 'E':
        while True:
            p, q = rnz(rng, .2, 3), rnz(rng, .2, 3)
            if abs(p - q) > .2:
                return (p, q), a0, rng.uniform(.05, 3)
    if name == 'tE':
        return (rnz(rng, .2, 3),), a0, rng.uniform(.05, 4)
    if name == 'H':  # 0 < |p| <= |q|
        p, q = sorted([rng.uniform(.2, 3), rng.uniform(.2, 3)])
        return (p * rng.choice([-1, 1]), q * rng.choice([-1, 1])), a0, rng.uniform(.05, 3)
    if name == 'ET':
        b = rnz(rng, .3, 3)
        return (rng.uniform(-1, 1), b), a0, rng.uniform(.02, .999) * np.pi / abs(b)
    g = rnz(rng, .3, 3)
    return (g,), a0, rng.uniform(.02, .999) * np.pi / abs(g)


def scan(rng, name, par, a, h, K=3000):
    P, _ = fam(name, par)
    t = np.linspace(a, a + h, N)
    Ph = P(t)
    for _ in range(K):
        t1, t2 = np.sort(a + h * rng.random(2))
        ch = np.diff(np.sign(np.cross(col(P, t1), col(P, t2)) @ Ph)) != 0
        if ch.sum() >= 3:
            return int(ch.sum())
    return 0


# stored: data/q_cheb_cell.txt (200 cells per family, rng seed 20261004)
STORED_RATIO = {'B': 9.999e-01, 'E': 3.631e-03, 'tE': 7.581e-04, 'H': 2.497e-03, 'ET': 2.115e-03, 'T': 4.312e-01}
BEYOND = [('ET', (.5, 1.), 0., 1.05, 0), ('ET', (.5, 1.), 0., 1.2, 0), ('ET', (.5, 1.), 0., 1.5, 3),
          ('ET', (.5, 1.), 0., 1.9, 3), ('ET', (2., 1.), 0., 1.2, 3), ('T', (1.,), 0., 1.5, 0),
          ('T', (1.,), 0., 1.95, 0), ('T', (1.,), 0., 2.05, 3)]


@pytest.fixture(scope='module')
def full_run():
    """Reproduces q_cheb_cell.py with the same rng stream."""
    rng = np.random.default_rng(20261004)
    cells = {}
    for name in FAMS:
        Z, Wst = 0, np.inf
        for _ in range(200):
            par, a, h = sample(rng, name)
            z, w = check(rng, *fam(name, par), a, h)
            Z, Wst = max(Z, z), min(Wst, w)
        cells[name] = (Z, Wst)
    beyond = [scan(rng, name, par, a, k * np.pi / abs(par[-1])) for name, par, a, k, _ in BEYOND]
    hcases = []
    for par, a, h in [((2., 1.), .3, .7), ((2., 1.), 1., 2.)]:
        sc = scan(rng, 'H', par, a, h)
        hcases.append((sc, check(rng, *fam('H', par), a, h)[1]))
    return cells, beyond, hcases


@pytest.mark.slow
@pytest.mark.parametrize('name', FAMS)
def test_cell_is_chebyshev(full_run, name):
    Z, W = full_run[0][name]
    assert Z == 2, Z
    assert W > 0, W
    assert abs(W - STORED_RATIO[name]) <= 2e-3 * STORED_RATIO[name], (W, STORED_RATIO[name])


@pytest.mark.slow
def test_third_zero_beyond_threshold(full_run):
    _, beyond, hcases = full_run
    assert beyond == [exp for *_, exp in BEYOND]
    # H(2,1): cell [0.3,1.0] contains t* = 0.65848 (zero of W) -> 3 sign changes, negative ratio;
    # cell [1,3] does not -> Chebyshev (stored min_ratio -6.088e+01 and 6.629e-02)
    (s1, r1), (s2, r2) = hcases
    assert s1 == 3 and abs(r1 + 60.88) < 0.05, (s1, r1)
    assert s2 == 0 and abs(r2 - 6.629e-02) < 1e-4, (s2, r2)


@pytest.mark.parametrize('name', FAMS)
def test_cell_is_chebyshev_quick(name):
    """Fast version: 15 cells per family, own seed; same claim, no comparison with stored numbers."""
    rng = np.random.default_rng(1)
    for _ in range(15):
        par, a, h = sample(rng, name)
        z, w = check(rng, *fam(name, par), a, h, nc=20, nadv=20)
        assert z <= 2 and w > 0, (name, par, a, h, z, w)
