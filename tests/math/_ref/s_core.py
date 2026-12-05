"""Reference (direction S): quadratic minimal splines using the global
formulas eq:aN and thm:repr (the first minimal-spline KAN paper), mpmath. No optimizations."""
import mpmath as mp


def cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])


def dot(a, b):
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]


def det3(a, b, c):
    return dot(a, cross(b, c))


class MPSpline:
    """X: knots x_{-2..n+2} (mpf); X[i] = x_{i-2}."""

    def __init__(s, phi, dphi, X):
        s.X = X; s.n = len(X)-5; s.phi = phi; s.dphi = dphi
        P = [phi(t) for t in X]; Q = [dphi(t) for t in X]; s.P, s.Q = P, Q
        s.D = [cross(P[i], Q[i]) for i in range(len(X))]
        s.A = []
        for j in range(-2, s.n):
            i1, i2 = j+3, j+4
            al = dot(s.D[i2], P[i1])/dot(s.D[i2], Q[i1])
            s.A.append(tuple(P[i1][m]-al*Q[i1][m] for m in range(3)))

    def a(s, j): return s.A[j+2]

    def d(s, j): return s.D[j+2]

    def link(s, k): return det3(s.a(k-2), s.a(k-1), s.a(k))

    def local(s, k, t, deriv=0):
        """(omega_{k-2}, omega_{k-1}, omega_k) at point t in the interval [x_k,x_{k+1}]."""
        v = s.phi(t) if deriv == 0 else s.dphi(t); d, a = s.d, s.a
        wk = dot(d(k), v)/dot(d(k), a(k))
        wk1 = dot(d(k-1), v)/dot(d(k-1), a(k-1)) - dot(d(k-1), a(k))/dot(d(k-1), a(k-1))*wk
        wk2 = dot(d(k+1), v)/dot(d(k+1), a(k-2))
        return (wk2, wk1, wk)


def mpfam(name, **p):
    P = {k: mp.mpf(v) for k, v in p.items()}; E = mp.exp
    if name == 'EP':
        a, b = P['p'], P['q']
        return (lambda t: (1, E(-a*t), E(-b*t)), lambda t: (0, -a*E(-a*t), -b*E(-b*t)))
    if name == 'TE':
        l = P['lam']
        return (lambda t: (1, t, E(-l*t)), lambda t: (0, 1, -l*E(-l*t)))
    if name == 'ET':
        a, b = P['al'], P['be']
        return (lambda t: (1, E(-a*t)*mp.cos(b*t), E(-a*t)*mp.sin(b*t)),
                lambda t: (0, E(-a*t)*(-a*mp.cos(b*t)-b*mp.sin(b*t)),
                           E(-a*t)*(-a*mp.sin(b*t)+b*mp.cos(b*t))))
    if name == 'H':
        k = P['k']
        return (lambda t: (1, mp.sinh(k*t), mp.cosh(k*t)), lambda t: (0, k*mp.cosh(k*t), k*mp.sinh(k*t)))
    if name == 'T':
        g = P['g']
        return (lambda t: (1, mp.sin(g*t), mp.cos(g*t)), lambda t: (0, g*mp.cos(g*t), -g*mp.sin(g*t)))
    if name == 'B':
        return (lambda t: (1, t, t*t), lambda t: (0, 1, 2*t))
    raise ValueError(name)


def mpnodes(x):
    """x: internal knots x_0..x_n (float) -> x_{-2..n+2} (mpf); external knots continue the first and last steps."""
    x = [mp.mpf(v) for v in x]; h0 = x[1]-x[0]; hn = x[-1]-x[-2]
    return [x[0]-2*h0, x[0]-h0]+x+[x[-1]+hn, x[-1]+2*hn]
