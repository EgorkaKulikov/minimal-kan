"""Эталонная реализация квадратичного минимально-сплайнового базиса.

Назначение: НЕЗАВИСИМАЯ от основной реализации конструкции канона,
используемая как общая база для скриптов проверки утверждений L1-L7.

Конструкция (канон, Гл.1 §1.1):
    d_j        = phi_j x phi'_j                     (D4-bis; см. D07-1)
    alpha_{j+1}= (d_{j+2}^T phi_{j+1}) / (d_{j+2}^T phi'_{j+1})
    a_j^N      = phi_{j+1} - alpha_{j+1} phi'_{j+1}
    omega_j    = формулы D4 (wj_left / wj_center / wj_right)

Всё в float64, если не указано иное. Скрипт не печатает ничего при импорте.
"""

import numpy as np


# --------------------------------------------------------------- порождающие

def gen_B():
    """phi^B = (1, t, t^2)^T."""
    f = lambda t: np.stack([np.ones_like(t), t, t ** 2], -1)
    d1 = lambda t: np.stack([np.zeros_like(t), np.ones_like(t), 2 * t], -1)
    return f, d1


def gen_T(gamma):
    """phi^T_gamma = (1, sin(gamma t), cos(gamma t))^T."""
    f = lambda t: np.stack([np.ones_like(t), np.sin(gamma * t), np.cos(gamma * t)], -1)
    d1 = lambda t: np.stack([np.zeros_like(t), gamma * np.cos(gamma * t),
                             -gamma * np.sin(gamma * t)], -1)
    return f, d1


def gen_H(p, q):
    """phi^H_{p,q} = (1, sh(p t), ch(q t))^T."""
    f = lambda t: np.stack([np.ones_like(t), np.sinh(p * t), np.cosh(q * t)], -1)
    d1 = lambda t: np.stack([np.zeros_like(t), p * np.cosh(p * t),
                             q * np.sinh(q * t)], -1)
    return f, d1


GEN = {"B": lambda: gen_B(),
       "T": lambda gamma: gen_T(gamma),
       "H": lambda p, q: gen_H(p, q)}


# ------------------------------------------------------------------- базис

class MinimalSplineBasis:
    """Квадратичный минимальный сплайн на сетке x[-2..n+2].

    grid : массив длины n+5, узлы x_{-2},...,x_{n+2} (строго возрастающие).
    Индексация базисных функций: j in J_{-2, n-1}, всего n+2 штуки.
    Внутреннее хранение: jj = j + 2 in [0, n+1].
    """

    def __init__(self, grid, phi, dphi):
        self.x = np.asarray(grid, dtype=float)
        self.n = len(self.x) - 5
        self.phi, self.dphi = phi, dphi
        self.a = self.x[2]
        self.b = self.x[2 + self.n]
        self._precompute()

    def xnode(self, j):
        """Узел x_j по каноническому индексу j (j = -2 -> x[0])."""
        return self.x[j + 2]

    def _precompute(self):
        n = self.x
        P = self.phi(n)        # (n+5, 3) значения phi в узлах
        DP = self.dphi(n)      # (n+5, 3) значения phi' в узлах
        self.P, self.DP = P, DP
        # d_j = phi_j x phi'_j для всех узлов сетки
        self.D = np.cross(P, DP)                       # (n+5, 3)
        # a_j^N для j in J_{-2, n-1}  ->  использует узел x_{j+1} и d_{j+2}
        A, ALPHA = [], []
        for j in range(-2, self.n):
            i1 = (j + 1) + 2      # позиция узла x_{j+1}
            i2 = (j + 2) + 2      # позиция узла x_{j+2}
            num = self.D[i2] @ P[i1]
            den = self.D[i2] @ DP[i1]
            alpha = num / den
            ALPHA.append(alpha)
            A.append(P[i1] - alpha * DP[i1])
        self.A = np.array(A)                            # (n+2, 3), строка jj=j+2
        self.alpha = np.array(ALPHA)

    # ---- служебные скаляры формул D4
    def _d(self, j):
        """d_j по каноническому индексу узла."""
        return self.D[j + 2]

    def _aN(self, j):
        """a_j^N по каноническому индексу j in J_{-2,n-1}."""
        return self.A[j + 2]

    def d_dot_a(self, j, k):
        """d_j^T a_k^N."""
        return float(self._d(j) @ self._aN(k))

    def chain_det(self, j):
        """det(a_{j-2}^N, a_{j-1}^N, a_j^N), j in J_{0,n-1}."""
        return float(np.linalg.det(np.stack(
            [self._aN(j - 2), self._aN(j - 1), self._aN(j)], axis=1)))

    # ---- вычисление omega_j^{(i)}
    def _branch(self, j, which, t, deriv=0):
        """Одна ветвь формул D4. which in {'L','C','R'}."""
        F = self.dphi(t) if deriv else self.phi(t)   # (m, 3)
        if which == "L":
            return (F @ self._d(j)) / self.d_dot_a(j, j)
        if which == "C":
            t1 = (F @ self._d(j)) / self.d_dot_a(j, j)
            c = self.d_dot_a(j, j + 1) / self.d_dot_a(j, j)
            t2 = (F @ self._d(j + 1)) / self.d_dot_a(j + 1, j + 1)
            return t1 - c * t2
        if which == "R":
            return (F @ self._d(j + 3)) / self.d_dot_a(j + 3, j)
        raise ValueError(which)

    def eval(self, t, deriv=0):
        """Матрица (len(t), n+2) значений omega_j (или omega_j') на [a,b].

        Точка t=b обрабатывается как левый предел (см. D07-4).
        """
        t = np.atleast_1d(np.asarray(t, dtype=float))
        out = np.zeros((len(t), self.n + 2))
        for m, tm in enumerate(t):
            tt = min(tm, self.b - 1e-14) if tm >= self.b else tm
            for jj in range(self.n + 2):
                j = jj - 2
                xj, xj1 = self.xnode(j), self.xnode(j + 1)
                xj2, xj3 = self.xnode(j + 2), self.xnode(j + 3)
                if xj <= tt < xj1:
                    out[m, jj] = self._branch(j, "L", np.array([tt]), deriv)[0]
                elif xj1 <= tt < xj2:
                    out[m, jj] = self._branch(j, "C", np.array([tt]), deriv)[0]
                elif xj2 <= tt < xj3:
                    out[m, jj] = self._branch(j, "R", np.array([tt]), deriv)[0]
        return out

    # ---- инварианты
    def pou_err(self, npts=400):
        t = np.linspace(self.a, self.b, npts, endpoint=False)
        return float(np.max(np.abs(self.eval(t).sum(1) - 1.0)))

    def repro_err(self, npts=400):
        """max_i || sum_j [a_j^N]_i omega_j - [phi]_i ||_inf  (аппрокс. соотношения)."""
        t = np.linspace(self.a, self.b, npts, endpoint=False)
        W = self.eval(t)
        got = W @ self.A                      # (npts, 3)
        want = self.phi(t)
        return float(np.max(np.abs(got - want)))


def uniform_grid(a, b, n):
    """Равномерная сетка с фантомными узлами: x_{-2}..x_{n+2}, всего n+5."""
    h = (b - a) / n
    return a + h * np.arange(-2, n + 3)


def nonuniform_grid(a, b, n, seed=0):
    """Строго возрастающая неравномерная сетка (для контроля общности)."""
    rng = np.random.default_rng(seed)
    inner = np.sort(rng.uniform(0.3, 1.0, n))
    inner = inner / inner.sum() * (b - a)
    xs = np.concatenate([[a], a + np.cumsum(inner)])
    hL, hR = xs[1] - xs[0], xs[-1] - xs[-2]
    return np.concatenate([[a - 2 * hL, a - hL], xs, [b + hR, b + 2 * hR]])
