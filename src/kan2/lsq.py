"""Прямой МНК для ребра и линейных ОДУ 2-го порядка на «базисе ребра».

basis_like: объект с n_basis и eval(t, deriv) -> (..., n_basis).
Решатель: numpy.linalg.lstsq (SVD, gelsd), rcond = 1e-13.
"""
from __future__ import annotations

import math

import numpy as np
import torch

__all__ = ["fit_edge", "solve_linear_ode", "evaluate", "design", "Reflected",
           "rel_l2", "rel_linf", "deriv_error"]

_DT = torch.float64
_RCOND = 1e-13
_TAU = 1e-8   # r3: порог вырожденности строки коллокации (доля max нормы строк)


def _np(x) -> np.ndarray:
    if torch.is_tensor(x):
        return x.detach().cpu().numpy().astype(np.float64)
    return np.asarray(x, dtype=np.float64)


def design(basis_like, t, deriv: int = 0) -> np.ndarray:
    """Матрица B^{(deriv)}(t_i)_k, shape (M, n_basis)."""
    tt = torch.as_tensor(_np(t).reshape(-1), dtype=_DT)
    with torch.no_grad():
        return _np(basis_like.eval(tt, deriv))


def evaluate(basis_like, coeffs, t, deriv: int = 0) -> np.ndarray:
    return design(basis_like, t, deriv) @ _np(coeffs)


class Reflected:
    """Отражённый базис b_k(a+b-t): производная порядка d -- множитель (-1)^d.

    base должен быть построен на отражённых узлах a+b-x (для равномерной
    сетки -- на тех же). Нужен, чтобы TE_lambda (1,t,e^{-lambda t}) дал
    пространство span{1, t, e^{-lambda(b-t)}} (слой у правого конца).
    """

    def __init__(self, base, a: float, b: float):
        self.base, self.a, self.b = base, float(a), float(b)

    @property
    def n_basis(self) -> int:
        return self.base.n_basis

    def eval(self, t, deriv: int = 0):
        t = torch.as_tensor(t, dtype=_DT)
        return self.base.eval(self.a + self.b - t, deriv) * (-1.0) ** deriv


def fit_edge(basis_like, t, y, weights=None, rcond: float = _RCOND):
    """min ||W^{1/2}(A c - y)||_2, A = B(t). Возвращает (c, невязка)."""
    A = design(basis_like, t, 0)
    yv = _np(y).reshape(-1)
    if weights is not None:
        s = np.sqrt(_np(weights).reshape(-1))
        A, yv = A * s[:, None], yv * s
    c, *_ = np.linalg.lstsq(A, yv, rcond=rcond)
    return torch.from_numpy(c), float(np.linalg.norm(A @ c - yv))


def solve_linear_ode(basis_like, coeffs_fn, f_fn, colloc, bc_rows,
                     w_bc: float = 10.0, rcond: float = _RCOND, tau: float = _TAU):
    """L u = a_2 u'' + a_1 u' + a_0 u = f: МНК-коллокация.

    coeffs_fn(t) -> (a_0, a_1, a_2) (тензоры или скаляры); f_fn(t) -> f;
    bc_rows: список (t0, порядок производной, значение).
    Каждая строка (вместе с правой частью) делится на свою l2-норму, затем
    краевые строки умножаются на w_bc (вес после нормировки, иначе
    нормировка его уничтожила бы). r3: строка коллокации делится на
    max(||строка||, tau*R), R -- максимум норм строк коллокации до
    нормировки; строки с нормой < tau*R ("вырожденные": оператор почти
    уничтожает базис в точке) не раздуваются до единичной нормы, иначе шум
    округления даёт коэффициенты до 1e160 при умеренном cond. Краевые строки
    по-прежнему делятся на свою норму. Возвращает cond -- kappa_2 итоговой
    матрицы, cond_raw -- матрицы до масштабирования, cond_rownorm -- при
    чистой l2-нормировке строк (схема до r3), n_degen -- число вырожденных
    строк, coef_max = max|c|.
    """
    t = torch.as_tensor(_np(colloc).reshape(-1), dtype=_DT)
    M = t.numel()
    a = [np.broadcast_to(_np(v), (M,)) for v in coeffs_fn(t)]
    A = sum(a[k][:, None] * design(basis_like, t, k) for k in range(3))
    rhs = np.broadcast_to(_np(f_fn(t)), (M,)).astype(np.float64)
    Ab = np.stack([design(basis_like, [t0], int(k))[0] for t0, k, _ in bc_rows])
    rb = np.array([float(v) for _, _, v in bc_rows])
    Mat = np.vstack([A, Ab])
    r = np.concatenate([rhs, rb])
    nrm = np.linalg.norm(Mat, axis=1)
    m_max = float(nrm[:M].max()) if M else 0.0
    floor = float(tau) * m_max
    n_degen = int(np.count_nonzero(nrm[:M] < floor))
    nrm_old = nrm.copy()
    nrm_old[nrm_old == 0.0] = 1.0
    nrm[:M] = np.maximum(nrm[:M], floor)      # r3: только строки коллокации
    nrm[nrm == 0.0] = 1.0
    wts = np.concatenate([np.ones(M), np.full(len(bc_rows), float(w_bc))])
    cond_raw = _cond(Mat)
    cond_rownorm = _cond(Mat * (wts / nrm_old)[:, None])
    Mat = Mat * (wts / nrm)[:, None]
    r = r * wts / nrm
    c, _, rank, sv = np.linalg.lstsq(Mat, r, rcond=rcond)
    return {"coeffs": torch.from_numpy(c),
            "cond": float(sv[0] / sv[-1]) if sv[-1] > 0 else float("inf"),
            "residual": float(np.linalg.norm(Mat @ c - r)), "rank": int(rank),
            "n_degen": n_degen, "row_norm_max": m_max, "tau": float(tau),
            "cond_raw": cond_raw, "cond_rownorm": cond_rownorm,
            "coef_max": float(np.max(np.abs(c))) if c.size else 0.0}


def _cond(mat) -> float:
    """kappa_2 = s_max/s_min (inf при s_min = 0 или неконечных элементах)."""
    if not np.isfinite(mat).all():
        return float("inf")
    s = np.linalg.svd(mat, compute_uv=False)
    return float(s[0] / s[-1]) if s[-1] > 0 else float("inf")


def rel_l2(u_h, u):
    """(||u_h-u||_2/||u||_2, False); при ||u||_2 < 1e-12 sqrt(M) -- (RMS, True)."""
    d = _np(u_h).reshape(-1) - _np(u).reshape(-1)
    den = float(np.linalg.norm(_np(u)))
    if den < 1e-12 * math.sqrt(d.size):
        return float(np.linalg.norm(d) / math.sqrt(d.size)), True
    return float(np.linalg.norm(d) / den), False


def rel_linf(u_h, u):
    """(max|u_h-u|/max|u|, False); при max|u| < 1e-12 -- (max|u_h-u|, True)."""
    d = np.abs(_np(u_h).reshape(-1) - _np(u).reshape(-1))
    den = float(np.max(np.abs(_np(u))))
    if den < 1e-12:
        return float(d.max()), True
    return float(d.max() / den), False


def deriv_error(basis_like, coeffs, t, du_exact, k: int = 1):
    """Относительная L2-ошибка производной порядка k (правило rel_l2)."""
    return rel_l2(evaluate(basis_like, coeffs, t, k), du_exact)
