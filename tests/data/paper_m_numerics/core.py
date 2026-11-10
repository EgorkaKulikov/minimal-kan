"""Shared kernel for the numerical section (Sec. 7) of paper M.  Library code only.

Quadratic minimal splines with a general generating function phi = (1, rho, sigma)^T on a grid
with external knots x_{-2} < x_{-1} < a = x_0 < ... < x_n = b < x_{n+1} < x_{n+2}.
Formulas consolidate the audited scripts in ../proofs/scripts (p3_check_*, p4_deriv_check,
p5_core, p6_detune_check, p8_ident_recovery, p2_classif_check, check_P1_glue_classif):
  d_j = phi_j x phi'_j,
  a_j^N = phi_{j+1} - alpha_{j+1} phi'_{j+1},  alpha_{j+1} = d_{j+2}.phi_{j+1} / d_{j+2}.phi'_{j+1},
  on (x_k, x_{k+1}):  (omega_{k-2}, omega_{k-1}, omega_k)^T = A_k^{-1} phi(t),  A_k = (a_{k-2}, a_{k-1}, a_k).
Grids are Python lists X with X[i] = x_{i-2}, i = 0..n+4 (index offset O = 2).
Scalar code is generic over a backend L: `math` (double) or `mpmath.mp` (extended precision).
Local coordinates: for shift-invariant families (roots given) the generator t -> phi(t - c) spans
the same V_phi, and omega is invariant under phi -> M phi (any invertible M, alpha unchanged), so
on interval k we may evaluate with c = x_k (exact identity; reduces the dynamic range of exp).
"""
import bisect
import cmath
import math

O = 2


def n_of(X):
    """Number of grid intervals n of [a, b] for a node list X = [x_{-2}, ..., x_{n+2}]."""
    return len(X) - 5


def xn(X, j):
    """Node x_j, j in J_{-2, n+2}."""
    return X[j + O]


def cv(L, *xs):
    """Parameters in the backend precision (double products like 0.7*0.7 must not leak into mp runs)."""
    f = getattr(L, 'mpf', None)
    r = [f(x) if f else x for x in xs]
    return r if len(r) > 1 else r[0]


# ----------------------------------------------------------------- generating functions
class Fam:
    """Generating function phi = (1, rho, sigma).

    rs(t, L) -> [rho, sigma, rho', sigma', rho'', sigma''];
    gs(t, L) -> d/ds [rho, sigma, rho', sigma'] for a shape parameter s (or None);
    roots    -> (lambda1, lambda2) if V_phi = ker D(D - l1)(D - l2) (shift-invariant class), else None;
    nu       -> 'e1': nu = (1, 0);  'mid': nu = (rho'(m), sigma'(m)) / norm, m = grid midpoint
                (rotation used by prop:deriv; the hypothesis itself is NOT checked here: for complex roots
                it holds iff gamma (x_{n+2} - x_{-2}) < pi, see run_7_3.py and README, V-1).
    """

    def __init__(self, key, label, rs, roots=None, gs=None, nu='e1', params=None):
        self.key, self.label, self.rs, self.roots = key, label, rs, roots
        self.gs, self.nu, self.params = gs, nu, dict(params or {})

    @property
    def shift_inv(self):
        return self.roots is not None


def fam_B():
    return Fam('B', r'$\mathcal B$', lambda t, L: [t, t * t, 1, 2 * t, 0, 2], roots=(0.0, 0.0))


def fam_T(g):
    """T_gamma: (1, sin gt, cos gt); shape parameter s = gamma."""
    g0 = g
    def rs(t, L):
        g = cv(L, g0)
        S, C = L.sin(g * t), L.cos(g * t)
        return [S, C, g * C, -g * S, -g * g * S, -g * g * C]

    def gs(t, L):
        g = cv(L, g0)
        S, C = L.sin(g * t), L.cos(g * t)
        return [t * C, -t * S, C - g * t * S, -S - g * t * C]
    return Fam('T', r'$\mathcal T_\gamma$', rs, roots=(1j * g, -1j * g), gs=gs, nu='mid',
               params={'gamma': g})


def fam_H(p, q, sparam='p'):
    """H_{p,q}: (1, sinh pt, cosh qt); shift-invariant iff p = q.  sparam in {'p', 'q', 'pq'}."""
    p0, q0 = p, q
    def rs(t, L):
        p, q = cv(L, p0, q0)
        sh, ch = L.sinh(p * t), L.cosh(q * t)
        return [sh, ch, p * L.cosh(p * t), q * L.sinh(q * t), p * p * sh, q * q * ch]

    def gs(t, L):
        p, q = cv(L, p0, q0)
        if sparam == 'p':
            return [t * L.cosh(p * t), 0, L.cosh(p * t) + p * t * L.sinh(p * t), 0]
        if sparam == 'q':
            return [0, t * L.sinh(q * t), 0, L.sinh(q * t) + q * t * L.cosh(q * t)]
        sh, ch = L.sinh(p * t), L.cosh(p * t)       # p = q = s
        return [t * ch, t * sh, ch + p * t * sh, sh + p * t * ch]
    key = 'Hpp' if p == q else 'Hpq'
    lab = r'$\mathcal H_{p,p}$' if p == q else r'$\mathcal H_{p,q}$'
    return Fam(key, lab, rs, roots=(p, -p) if p == q else None, gs=gs,
               params={'p': p, 'q': q, 's': sparam})


def fam_EP(l1, l2):
    """EP: (1, e^{l1 t}, e^{l2 t}), l1 != l2 real nonzero; shape parameter s = l1."""
    l10, l20 = l1, l2
    def rs(t, L):
        l1, l2 = cv(L, l10, l20)
        e1, e2 = L.exp(l1 * t), L.exp(l2 * t)
        return [e1, e2, l1 * e1, l2 * e2, l1 * l1 * e1, l2 * l2 * e2]

    def gs(t, L):
        l1 = cv(L, l10)
        e1 = L.exp(l1 * t)
        return [t * e1, 0, (1 + l1 * t) * e1, 0]
    return Fam('EP', r'$\mathcal{EP}$', rs, roots=(l1, l2), gs=gs, params={'l1': l1, 'l2': l2})


def fam_ET(mu, g, sparam='mu'):
    """ET: (1, e^{-mu t} cos gt, e^{-mu t} sin gt), roots -mu +- i g; sparam in {'mu', 'gamma'}."""
    mu0, g0 = mu, g
    def rs(t, L):
        mu, g = cv(L, mu0, g0)
        E, C, S = L.exp(-mu * t), L.cos(g * t), L.sin(g * t)
        r, s = E * C, E * S
        return [r, s, -mu * r - g * s, -mu * s + g * r,
                E * ((mu * mu - g * g) * C + 2 * mu * g * S), E * ((mu * mu - g * g) * S - 2 * mu * g * C)]

    def gs(t, L):
        mu, g = cv(L, mu0, g0)
        r, s, r1, s1 = rs(t, L)[:4]
        if sparam == 'mu':
            return [-t * r, -t * s, -r - t * r1, -s - t * s1]
        return [-t * s, t * r, mu * t * s - s - g * t * r, -mu * t * r + r - g * t * s]
    return Fam('ET', r'$\mathcal{ET}$', rs, roots=(-mu + 1j * g, -mu - 1j * g), gs=gs, nu='mid',
               params={'mu': mu, 'gamma': g, 's': sparam})


def remix(fam, R):
    """Another admissible generator of the same V_phi: (rho~, sigma~) = R (1, rho, sigma)^T, R is 2x3
    with invertible R[:, 1:].  Keeps `roots` (same space)."""
    def rs(t, L):
        r = fam.rs(t, L)
        v = [1, r[0], r[1]]
        out = [sum(R[i][m] * v[m] for m in range(3)) for i in range(2)]
        for d in (1, 2):
            out += [R[i][1] * r[2 * d] + R[i][2] * r[2 * d + 1] for i in range(2)]
        return out
    return Fam(fam.key, fam.label, rs, roots=fam.roots, nu=fam.nu, params=dict(fam.params, remix=R))


def fam_combo(p1, z1, p2, z2, key='common', label=r'$(1,f_1,f_2)$'):
    """Generator phi = (1, f1, f2), f_i = z_i^T phi_i (constants z_i[0] dropped: same span with 1).
    W(phi) = f1' f2'' - f1'' f2' = W_12.  Not shift-invariant (global frame)."""
    def rs(t, L):
        a, b = p1.rs(t, L), p2.rs(t, L)
        out = []
        for d in range(3):
            out += [z1[1] * a[2 * d] + z1[2] * a[2 * d + 1], z2[1] * b[2 * d] + z2[2] * b[2 * d + 1]]
        return out
    return Fam(key, label, rs, params={'z1': list(z1), 'z2': list(z2)})


def w_zeros(fam, lo, hi, N=4000):
    """Sign changes of W(fam) on [lo, hi] (N samples, then 60 bisection steps); list of zeros."""
    ts = [lo + (hi - lo) * i / N for i in range(N + 1)]
    w = lambda t: wronskian(fam, t, math)
    v = [w(t) for t in ts]
    out = []
    for i in range(N):
        if v[i] == 0 or v[i] * v[i + 1] < 0:
            a, b = ts[i], ts[i + 1]
            for _ in range(60):
                m = (a + b) / 2
                if w(a) * w(m) <= 0:
                    b = m
                else:
                    a = m
            out.append((a + b) / 2)
    return out


def wronskian(fam, t, L):
    """W(t) = det(phi, phi', phi'') = rho' sigma'' - rho'' sigma'."""
    r = fam.rs(t, L)
    return r[2] * r[5] - r[4] * r[3]
# ----------------------------------------------------------------- vectors and the chain
def dot(u, v):
    return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]


def cross(u, v):
    return [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]


def det3(a, b, c):
    """det of the matrix with columns a, b, c."""
    return dot(a, cross(b, c))


def solve3(cols, v):
    """Cramer solution x of (cols[0] cols[1] cols[2]) x = v."""
    D = det3(*cols)
    if D == 0:
        raise ZeroDivisionError('singular A_k')
    return [det3(*[v if m == i else cols[m] for m in range(3)]) / D for i in range(3)]


def phi_vec(fam, t, L, c=0, der=0):
    """phi^{(der)}(t - c), der in {0, 1, 2}."""
    r = fam.rs(t - c, L)
    return [1, r[0], r[1]] if der == 0 else [0, r[2 * der], r[2 * der + 1]]


def _dd_basis(l1, l2, u):
    """Well-conditioned basis of V = ker D(D-l1)(D-l2) at u = t - c (double, complex roots allowed):
    g1 = e[0, l1](u), g2 = e[0, l1, l2](u) (divided differences in lambda of e^{lambda u}), i.e.
    g1 ~ u, g2 ~ u^2/2 for small |lambda u|; returns [g1, g2, g1', g2', g1'', g2''] (complex).
    For a conjugate pair span{1, Re g1, g2} = V (g2 is real).  Series for |lambda u| <= 3 (40 terms),
    closed form with expm1 otherwise."""
    l1, l2 = complex(l1), complex(l2)
    lam = max(abs(l1), abs(l2))
    if lam * abs(u) <= 3.0:
        H = [1 + 0j]                                   # H_m = sum_i l1^i l2^(m-i)
        p1 = 1 + 0j
        for m in range(1, 42):
            p1 *= l1
            H.append(l2 * H[-1] + p1)
        g1 = g2 = d1 = d2 = 0j
        e1, s1, s2 = 0j, 0j, 0j
        term = 1 + 0j                                  # u^k / k!
        lp = 1 + 0j                                    # l1^k
        for k in range(0, 41):
            if k >= 1:
                g1 += term * lp / l1 if l1 != 0 else (term if k == 1 else 0)
                d2 += term * H[k - 1]                  # g2' = sum_{k>=1} u^k/k! H_{k-1}
            if k >= 2:
                g2 += term * H[k - 2]
            e1 += term * lp                            # g1' = e^{l1 u}
            s2 += term * H[k]                          # g2'' = sum_{k>=0} u^k/k! H_k
            term *= u / (k + 1)
            lp *= l1
        return [g1, g2, e1, d2, l1 * e1, s2]
    if abs(l2 - l1) * abs(u) < 0.25:
        raise ValueError('_dd_basis: close roots with large |lambda u| not implemented')

    def em1(z):
        x, y = z.real, z.imag
        return complex(math.expm1(x) * math.cos(y) - 2 * math.sin(y / 2) ** 2, math.exp(x) * math.sin(y))

    def g(l):
        return em1(l * u) / l if l != 0 else complex(u)
    E1, E2 = cmath.exp(l1 * u), cmath.exp(l2 * u)
    return [g(l1), (g(l2) - g(l1)) / (l2 - l1), E1, (E2 - E1) / (l2 - l1), l1 * E1,
            (l2 * E2 - l1 * E1) / (l2 - l1)]


def gen_vec(fam, t, L, c=0, der=0, loc=False):
    """Generator column at t: phi^{(der)}(t - c), or (if loc) the divided-difference basis
    (1, Re g1, g2)^{(der)}(t - c) of the same V (double only, shift-invariant families)."""
    if not loc:
        return phi_vec(fam, t, L, c, der)
    r = _dd_basis(fam.roots[0], fam.roots[1], t - c)
    return [1.0, r[0].real, r[1].real] if der == 0 else [0.0, r[2 * der].real, r[2 * der + 1].real]


def use_loc(fam, L, local):
    return bool(local and fam.shift_inv and L is math)


def frame(fam, X, k, local=True):
    """Shift c of the local frame on interval k: x_k for shift-invariant families, else 0."""
    return xn(X, k) if (local and fam.shift_inv) else 0 * xn(X, k)


def chain_k(fam, X, k, L, c=0, loc=False):
    """[a_{k-2}^N, a_{k-1}^N, a_k^N] for the generator phi(. - c) (or the local dd-basis if loc);
    uses nodes x_{k-1}..x_{k+2}."""
    P, Q, D = {}, {}, {}
    for i in range(k - 1, k + 3):
        P[i], Q[i] = gen_vec(fam, xn(X, i), L, c, 0, loc), gen_vec(fam, xn(X, i), L, c, 1, loc)
        D[i] = cross(P[i], Q[i])
    A = []
    for j in range(k - 2, k + 1):
        den = dot(D[j + 2], Q[j + 1])          # = -Delta(x_{j+1}, x_{j+2}) up to sign
        if den == 0:
            raise ZeroDivisionError('Delta = 0: chain undefined at j = %d' % j)
        al = dot(D[j + 2], P[j + 1]) / den
        A.append([P[j + 1][m] - al * Q[j + 1][m] for m in range(3)])
    return A


def chain_all(fam, X, L):
    """Global-frame chain {j: a_j^N}, j in J_{-2, n-1} (needed when z refers to the global phi)."""
    n = n_of(X)
    A = {}
    for k in range(0, n):
        a = chain_k(fam, X, k, L)
        for m, j in enumerate(range(k - 2, k + 1)):
            A.setdefault(j, a[m])
    return A


def locate(X, t):
    """Interval index k with x_k <= t < x_{k+1}, k in J_{0, n-1}; t = b belongs to k = n - 1."""
    n = n_of(X)
    inner = X[O:O + n + 1]
    if t < inner[0] or t > inner[-1]:
        raise ValueError('t outside [a, b]')
    return min(bisect.bisect_right(inner, t) - 1, n - 1)


def omega_k(fam, X, k, ts, L, der=0, local=True):
    """[(omega_{k-2}, omega_{k-1}, omega_k)^{(der)}(t) for t in ts], ts inside [x_k, x_{k+1}]."""
    c = frame(fam, X, k, local)
    lc = use_loc(fam, L, local)
    A = chain_k(fam, X, k, L, c, lc)
    return [solve3(A, gen_vec(fam, t, L, c, der, lc)) for t in ts]


def omega_j_at(fam, X, j, ts, L=math, local=True):
    """omega_j(t) for t in ts; t must lie in [x_k, x_{k+1}) with k in {j, j+1, j+2} and k in J_{0,n-1}
    (support S_j = [x_j, x_{j+3}] inside [a, b]); otherwise ValueError."""
    n = n_of(X)
    out = []
    for t in ts:
        k = next((k for k in (j, j + 1, j + 2) if xn(X, k) <= t < xn(X, k + 1)), None)
        if k is None or not 0 <= k <= n - 1:
            raise ValueError('t outside S_j or outside [a, b]')
        out.append(omega_k(fam, X, k, [t], L, 0, local)[0][j - k + 2])
    return out


def profile(fam, X, j, taus, L=math, local=True):
    """Normalized profile Omega_j(tau) = omega_j(x_j + h tau), uniform X, tau in (0, 3)."""
    h = xn(X, 1) - xn(X, 0)
    return omega_j_at(fam, X, j, [xn(X, j) + h * tau for tau in taus], L, local)


def det_chain_over_W(fam, X, j, L, local=True):
    """det(a_{j-2}^N, a_{j-1}^N, a_j^N) / W(x_j) from the DEFINITION (frame c is exact: both
    numerator and W get the factor det M of phi(. - c) = M phi)."""
    c = frame(fam, X, j, local)
    if use_loc(fam, L, local):
        u = xn(X, j) - c
        r = _dd_basis(fam.roots[0], fam.roots[1], u)
        Wl = r[2].real * r[5].real - r[4].real * r[3].real
        return det3(*chain_k(fam, X, j, L, c, True)) / Wl
    return det3(*chain_k(fam, X, j, L, c)) / wronskian(fam, xn(X, j) - c, L)


def det_formula_A3(l1, l2, h, mp, dps=40):
    """(A3): det / W(x_j) = h^3 E(0,z1)^2 E(0,z2)^2 / E(z1,z2), z_i = l_i h,
    E(a,b) = (e^a - e^b)/(a - b), E(a,a) = e^a; evaluated with expm1 (no cancellation)."""
    with mp.workdps(dps):
        h = mp.mpf(h)
        z1, z2 = mp.mpc(l1) * h, mp.mpc(l2) * h
        E0 = lambda z: mp.mpf(1) if z == 0 else mp.expm1(z) / z
        E = lambda a, b: mp.exp(a) if a == b else mp.exp(b) * mp.expm1(a - b) / (a - b)
        v = h ** 3 * E0(z1) ** 2 * E0(z2) ** 2 / E(z1, z2)
        assert abs(mp.im(v)) <= mp.mpf(10) ** (-dps // 2) * (1 + abs(v)), 'A3 not real'
        return mp.re(v)
# ----------------------------------------------------------------- prop:deriv and eq:ds-omega
def choose_nu(fam, X, L):
    """nu = (1, 0) or nu = (rho'(m), sigma'(m)) / norm, m = (x_{-2} + x_{n+2}) / 2."""
    if fam.nu == 'e1':
        return (1, 0)
    m = (xn(X, -2) + xn(X, n_of(X) + 2)) / 2
    r = fam.rs(m, L)
    s = L.sqrt(r[2] ** 2 + r[3] ** 2)
    return (r[2] / s, r[3] / s)


def deriv_recurrence(fam, X, L):
    """prop:deriv: omega_j'(t) = rho_nu'(t) [beta_j hw_j(t) - beta_{j+1} hw_{j+1}(t)],
    hw_j = linear minimal splines for (1, psi), psi = sigma_nu'/rho_nu', g = rho_nu psi - sigma_nu,
    beta_j = 1 / ((psi_{j+2} - psi_j) g[psi_j, psi_{j+1}, psi_{j+2}]), j in J_{-2, n}.
    Global frame (psi, g are not shift-covariant).  Returns (dw(j, t), info)."""
    n = n_of(X)
    n1, n2 = choose_nu(fam, X, L)

    def parts(t):
        r = fam.rs(t, L)
        rp, sp = n1 * r[2] + n2 * r[3], -n2 * r[2] + n1 * r[3]
        rn, sn = n1 * r[0] + n2 * r[1], -n2 * r[0] + n1 * r[1]
        return rp, sp / rp, rn * (sp / rp) - sn
    P, G = {}, {}
    for i in range(-2, n + 3):
        _, P[i], G[i] = parts(xn(X, i))
    dd = lambda a, b: (G[b] - G[a]) / (P[b] - P[a])
    # (psi_{j+2} - psi_j) g[psi_j, psi_{j+1}, psi_{j+2}] = g[psi_{j+1}, psi_{j+2}] - g[psi_j, psi_{j+1}]
    beta = {j: 1 / (dd(j + 1, j + 2) - dd(j, j + 1)) for j in range(-2, n + 1)}

    def hw(i, t, ps):
        if xn(X, i) <= t < xn(X, i + 1):
            return (ps - P[i]) / (P[i + 1] - P[i])
        if xn(X, i + 1) <= t < xn(X, i + 2):
            return (P[i + 2] - ps) / (P[i + 2] - P[i + 1])
        return 0 * ps

    def dw(j, t):
        rp, ps, _ = parts(t)
        return rp * (beta[j] * hw(j, t, ps) - beta[j + 1] * hw(j + 1, t, ps))
    mono = all((P[i + 1] - P[i]) * (P[-1] - P[-2]) > 0 for i in range(-2, n + 2))
    return dw, {'nu': (n1, n2), 'psi_monotone_at_knots': mono}


def ds_omega_k(fam, X, k, ts, L, der=0, local=True):
    """eq:ds-omega on interval k: d_s omega = A_k^{-1}(d_s phi^{(der)}(t) - sum_i d_s a_i^N omega_i^{(der)}(t)),
    with d_s a = b - (d_s alpha) phi'_{i+1}, b = d_s phi_{i+1} - alpha d_s phi'_{i+1},
    d_s alpha = (d_s d_{i+2}.a_i + d_{i+2}.b) / d_{i+2}.phi'_{i+1}  (as in proofs/scripts/p5_core.py)."""
    c = frame(fam, X, k, local)
    gv = lambda t, dd: (lambda e: [0, e[0], e[1]] if dd == 0 else [0, e[2], e[3]])(fam.gs(t - c, L))
    P, Q, D, dP, dQ, dD = {}, {}, {}, {}, {}, {}
    for i in range(k - 1, k + 3):
        x = xn(X, i)
        P[i], Q[i] = phi_vec(fam, x, L, c), phi_vec(fam, x, L, c, 1)
        dP[i], dQ[i] = gv(x, 0), gv(x, 1)
        D[i] = cross(P[i], Q[i])
        dD[i] = [u + v for u, v in zip(cross(dP[i], Q[i]), cross(P[i], dQ[i]))]
    A, dA = [], []
    for i in range(k - 2, k + 1):
        den = dot(D[i + 2], Q[i + 1])
        al = dot(D[i + 2], P[i + 1]) / den
        a = [P[i + 1][m] - al * Q[i + 1][m] for m in range(3)]
        b = [dP[i + 1][m] - al * dQ[i + 1][m] for m in range(3)]
        dal = (dot(dD[i + 2], a) + dot(D[i + 2], b)) / den
        A.append(a)
        dA.append([b[m] - dal * Q[i + 1][m] for m in range(3)])
    out = []
    for t in ts:
        w = solve3(A, phi_vec(fam, t, L, c, der))
        r = gv(t, der)
        for m in range(3):
            r = [r[q] - w[m] * dA[m][q] for q in range(3)]
        out.append(solve3(A, r))
    return out


# ----------------------------------------------------------------- grids and design matrices
def uniform_grid(a, b, n, theta=0):
    """x_j = a + (j + theta) h, h = (b - a)/n, j in J_{-2, n+2} (theta = 0: x_0 = a, x_n = b)."""
    h = (b - a) / n
    return [a + (j + theta) * h for j in range(-2, n + 3)]


def random_grid(a, b, n, seed, max_frac=0.3, lo=0.25, hi=1.75):
    """Nonuniform grid with external knots; steps ~ U(lo, hi), rescaled so x_0 = a, x_n = b;
    rejection until every step <= max_frac (b - a).  Deterministic in `seed`."""
    import random
    rnd = random.Random(seed)
    for _ in range(10000):
        w = [rnd.uniform(lo, hi) for _ in range(n + 4)]
        s = sum(w[2:n + 2])
        x = [0.0]
        for v in w:
            x.append(x[-1] + v)
        X = [a + (b - a) * (v - x[2]) / s for v in x]
        if max(X[i + 1] - X[i] for i in range(n + 4)) <= max_frac * (b - a):
            return X
    raise RuntimeError('random_grid: rejection failed')


def sample_points(X, per, offset=0.5):
    """[(k, t)]: `per` points per interval of [a, b], t = x_k + (i + offset) h_k / per."""
    return [(k, xn(X, k) + (xn(X, k + 1) - xn(X, k)) * (i + offset) / per)
            for k in range(n_of(X)) for i in range(per)]


def design(fam, X, pts, L=math, der=0, local=True):
    """Matrix B[i, j+2] = omega_j^{(der)}(t_i), j in J_{-2, n-1} (numpy, double)."""
    import numpy as np
    B = np.zeros((len(pts), n_of(X) + 2))
    by_k = {}
    for i, (k, t) in enumerate(pts):
        by_k.setdefault(k, []).append((i, t))
    for k, lst in by_k.items():
        vals = omega_k(fam, X, k, [t for _, t in lst], L, der, local)
        for (i, _), w in zip(lst, vals):
            B[i, k:k + 3] = [float(v) for v in w]
    return B
# ----------------------------------------------------------------- reproducibility and output
HERE = __import__('os').path.dirname(__import__('os').path.abspath(__file__))


def environment(seeds=None):
    """Machine-readable environment record (versions, arch, git SHA, seeds)."""
    import os
    import platform
    import subprocess
    import sys
    import mpmath
    import numpy
    try:
        sha = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=HERE, capture_output=True,
                             text=True, timeout=10).stdout.strip()
    except Exception:          # papers/ is gitignored: SHA identifies the repo state only
        sha = None
    try:
        import matplotlib
        mpl = matplotlib.__version__
    except ImportError:
        mpl = None
    return {'python': sys.version.split()[0], 'numpy': numpy.__version__, 'mpmath': mpmath.__version__,
            'matplotlib': mpl, 'machine': platform.machine(), 'system': platform.platform(),
            'git_sha': sha, 'git_note': 'papers/ is gitignored; SHA = repository HEAD',
            'seeds': seeds or {}, 'script_dir': os.path.relpath(HERE, os.path.join(HERE, '../../../..'))}


def to_json(x):
    """Recursively convert mpf/complex/numpy scalars to JSON-safe values (floats as repr strings
    are avoided: floats are kept; mpf with |x| outside double range -> string)."""
    import numbers
    if isinstance(x, dict):
        return {str(k): to_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_json(v) for v in x]
    if x is None or isinstance(x, (bool, str, int)):
        return x
    if isinstance(x, complex):
        return [x.real, x.imag]
    try:
        f = float(x)
        if math.isinf(f) or (f == 0 and x != 0):
            return str(x)
        return f
    except (TypeError, ValueError, OverflowError):
        return str(x)


def write_raw(name, payload):
    import json
    import os
    os.makedirs(os.path.join(HERE, 'raw'), exist_ok=True)
    p = os.path.join(HERE, 'raw', name)
    with open(p, 'w') as f:
        json.dump(to_json(payload), f, indent=1)
    return p


def read_raw(name):
    import json
    import os
    with open(os.path.join(HERE, 'raw', name)) as f:
        return json.load(f)


def sci(v, digits=1):
    """LaTeX scientific notation: 3.1e-15 -> $3.1\\cdot10^{-15}$; strings/None pass through."""
    if v is None:
        return '---'
    if isinstance(v, str):
        return v
    if v == 0:
        return '$0$'
    e = int(math.floor(math.log10(abs(v))))
    m = v / 10 ** e
    if round(abs(m), digits) >= 10:
        m, e = m / 10, e + 1
    return '$%.*f\\cdot10^{%d}$' % (digits, m, e)


FIG_WIDTH_IN = 12 / 2.54          # one PJM text column, about 12 cm


def fig_style():
    """matplotlib rcParams for PJM figures: Times-like STIX fonts, 8 pt, embedded TrueType (vector PDF)."""
    import matplotlib
    matplotlib.use('Agg')
    matplotlib.rcParams.update({'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix',
                                'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8,
                                'legend.fontsize': 7, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                                'pdf.fonttype': 42, 'axes.linewidth': 0.6, 'lines.linewidth': 0.9})


# family names in table cells -> notation of the manuscript (bold varphi with the family as superscript)
TEX_FAMILY = [(r'\mathcal{T}_{\gamma}', r'\bphi^{T_\gamma}'), (r'\mathcal T_\gamma', r'\bphi^{T_\gamma}'),
              (r'\mathcal T_3', r'\bphi^{T_3}'), (r'\mathcal T_4', r'\bphi^{T_4}'),
              (r'\mathcal H_{p,p}', r'\bphi^{\Hc_{p,p}}'), (r'\mathcal H_{p,q}', r'\bphi^{\Hc_{p,q}}'),
              (r'\mathcal H_{2,2}', r'\bphi^{\Hc_{2,2}}'), (r'\mathcal{EP}', r'\bphi^{EP}'),
              (r'\mathcal{ET}', r'\bphi^{ET}'), (r'\mathcal B', r'\bphi^{B}'),
              (r'\varphi_i', r'\bphi_i'), (r'$\varphi$', r'$\bphi$')]


def tex_family(cell):
    """Rewrite family labels of a table cell in the notation of the manuscript (numbers untouched)."""
    for a, b in TEX_FAMILY:
        cell = cell.replace(a, b)
    return cell


def write_table(name, header, rows, colspec=None, caption=None, label=None):
    """PJM-style LaTeX tabular (booktabs-free: \\hline only) written to tables/<name>."""
    import os
    os.makedirs(os.path.join(HERE, 'tables'), exist_ok=True)
    colspec = colspec or ('l' + 'c' * (len(header) - 1))
    header = [tex_family(c) for c in header]
    rows = [[tex_family(c) for c in r] for r in rows]
    out = ['% generated from raw/ by ' + name.replace('.tex', '') + '; do not edit by hand']
    if caption:
        out.append('% caption: ' + caption)
    if label:
        out.append('% label: ' + label)
    out += ['\\begin{tabular}{%s}' % colspec, '\\hline', ' & '.join(header) + ' \\\\', '\\hline']
    out += [' & '.join(r) + ' \\\\' for r in rows]
    out += ['\\hline', '\\end{tabular}', '']
    with open(os.path.join(HERE, 'tables', name), 'w') as f:
        f.write('\n'.join(out))
