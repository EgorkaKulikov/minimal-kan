#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Независимые эталоны и вспомогательные построения для тестов TP-1..TP-14.

Всё в этом файле написано ВАЛИДАТОРОМ (независимая валидация) и НЕ импортирует внутренние
служебные величины реализации (кэш, `_eval_core`, `diagnostics`). Разрешён
только публичный интерфейс: `BasisConfig`, `MinimalSplineBasis.basis`,
`basis_sparse`, `gen.phi`.

Содержит:
  * конструкторы конфигураций рабочего диапазона;
  * НЕЗАВИСИМОЕ (numpy) вычисление d_j и a_j^N по формулам канона;
  * классические квадратичные B-сплайны замкнутыми формулами (эталон TP-6).
"""

from __future__ import annotations

import numpy as np
import torch

import _helpers  # noqa: F401  (гарантирует sys.path)
from minimal_kan.core.minimal_spline_basis import BasisConfig, MinimalSplineBasis

__all__ = ["BasisConfig", "MinimalSplineBasis"]

A, B = -1.0, 1.0


# ======================================================================
#  Конфигурации рабочего диапазона ([внутр. документ] §6)
# ======================================================================

def h_of(n: int, a: float = A, b: float = B) -> float:
    return (b - a) / n


def cfg_B(n: int, **kw) -> BasisConfig:
    return BasisConfig("B", n=n, a=A, b=B, **kw)


def cfg_T(n: int, gh: float = 2.0, **kw) -> BasisConfig:
    """T_gamma с заданным безразмерным gamma*h."""
    return BasisConfig("T", n=n, a=A, b=B, gamma=gh / h_of(n), **kw)


def cfg_Hkk(n: int, kh: float = 2.0, **kw) -> BasisConfig:
    """H_{k,k} с заданным k*h; сдвиг обязателен (W-2)."""
    k = kh / h_of(n)
    kw.setdefault("shift", True)
    return BasisConfig("H", n=n, a=A, b=B, p=k, q=k, **kw)


def cfg_Hkk_abs(n: int, k: float = 3.0, **kw) -> BasisConfig:
    """H_{k,k} с АБСОЛЮТНЫМ k (умеренным), сдвиг обязателен."""
    kw.setdefault("shift", True)
    return BasisConfig("H", n=n, a=A, b=B, p=k, q=k, **kw)


def cfg_Hpq(n: int, p: float = 1.0, q: float = 2.0, **kw) -> BasisConfig:
    """H_{p,q}, p != q; сдвиг ЗАПРЕЩЁН (W-3)."""
    kw.setdefault("shift", False)
    return BasisConfig("H", n=n, a=A, b=B, p=p, q=q, **kw)


def all_families(n: int):
    """Набор конфигураций, ГЛОБАЛЬНО хорошо масштабированных.

    Все параметры формы умеренны по АБСОЛЮТНОЙ величине, поэтому величины
    d_j и a_j^N представимы в float64 в глобальных координатах. Это
    необходимо для тестов, сравнивающих реализацию с независимо
    посчитанными a_j^N (TP-3) или с эталоном без сдвига (перекрёстная
    проверка).
    """
    return [
        ("B", cfg_B(n)),
        ("T(gh=2)", cfg_T(n, 2.0)),
        ("H_kk(k=3)", cfg_Hkk_abs(n, 3.0)),
        ("H_pq(1,2)", cfg_Hpq(n, 1.0, 2.0)),
    ]


def stress_families(n: int):
    """Конфигурации РАБОЧЕГО ДИАПАЗОНА со большим абсолютным k.

    [внутр. документ] §6 объявляет рабочим k*h in [1e-2, 3.0], то
    есть при n=80 допустимо k=160. Такие конфигурации пригодны ТОЛЬКО со
    стабилизацией сдвигом: в глобальных координатах промежуточные величины
    имеют порядок e^{k|x|} и в float64 не представимы. Поэтому здесь
    проверяются лишь инварианты, не требующие глобальных a_j^N.
    """
    return [
        ("H_kk(kh=1)", cfg_Hkk(n, 1.0)),
        ("H_kk(kh=2)", cfg_Hkk(n, 2.0)),
        ("H_kk(kh=3)", cfg_Hkk(n, 3.0)),
    ]


NS = (5, 10, 20, 40, 80)


# ======================================================================
#  НЕЗАВИСИМОЕ вычисление d_j и a_j^N (numpy, формулы канона)
# ======================================================================

def phi_np(gen, t: np.ndarray, deriv: int = 0) -> np.ndarray:
    """phi^{(deriv)}(t) через порождающую реализации, но в numpy.

    Порождающая (1, rho, sigma) элементарна и проверяется отдельно
    (`test_generating_functions`), поэтому её переиспользование не создаёт
    циклической зависимости с проверяемой конструкцией d_j / a_j^N / omega_j.
    """
    tt = torch.as_tensor(t, dtype=torch.float64)
    return gen.phi(tt, deriv).detach().numpy()


def d_and_aN(gen, nodes: np.ndarray):
    """d_j и a_j^N по каноническим формулам, ПОЛНОСТЬЮ независимо от реализации.

    Вход : nodes -- массив узлов x_{-2}..x_{n+2} (длина n+5), позиция m <-> j = m-2.
    Выход: (D, AN) где D[m] = d_{m-2}, AN[m] = a_{m-2}^N (определён для
           m = 0..n+1, т.е. j in J_{-2,n-1}).

        d_j        = phi_j x phi'_j                      (W-1 / D4-bis)
        alpha_{j+1}= (d_{j+2}^T phi_{j+1}) / (d_{j+2}^T phi'_{j+1})
        a_j^N      = phi_{j+1} - alpha_{j+1} phi'_{j+1}
    """
    P = phi_np(gen, nodes, 0)
    Q = phi_np(gen, nodes, 1)
    D = np.cross(P, Q)
    # позиция m <-> j = m-2; нужны узлы x_{j+1} (позиция m+1) и x_{j+2} (m+2)
    m = np.arange(len(nodes) - 3)
    num = np.einsum("ij,ij->i", D[m + 2], P[m + 1])
    den = np.einsum("ij,ij->i", D[m + 2], Q[m + 1])
    alpha = num / den
    AN = P[m + 1] - alpha[:, None] * Q[m + 1]
    return D, AN, alpha, den


def uniform_nodes(cfg: BasisConfig) -> np.ndarray:
    """Узлы x_{-2}..x_{n+2} конфигурации (длина n+5)."""
    h = (cfg.b - cfg.a) / cfg.n
    return cfg.a + h * np.arange(-2, cfg.n + 3)


def interior_points(cfg: BasisConfig, per_interval=(0.13, 0.37, 0.62, 0.88)):
    """Точки строго внутри сеточных интервалов (вне узлов)."""
    h = (cfg.b - cfg.a) / cfg.n
    k = np.arange(cfg.n)
    return (cfg.a + h * (k[:, None] + np.array(per_interval)[None, :])).ravel()


# ======================================================================
#  Классические квадратичные B-сплайны (независимый эталон TP-6)
# ======================================================================

def wjB(t: np.ndarray, a: float, h: float, j: int) -> np.ndarray:
    """omega_j^B(t) -- классический квадратичный B-сплайн на [x_j, x_{j+3}].

    Замкнутые формулы (s = (t - x_j)/h):
        s in [0,1): s^2/2
        s in [1,2): (-2 s^2 + 6 s - 3)/2
        s in [2,3): (3 - s)^2/2
    Проверка нормировки: сумма трёх сдвигов тождественно равна 1.
    """
    s = (np.asarray(t, dtype=float) - (a + j * h)) / h
    out = np.zeros_like(s)
    m1 = (s >= 0.0) & (s < 1.0)
    m2 = (s >= 1.0) & (s < 2.0)
    m3 = (s >= 2.0) & (s < 3.0)
    out[m1] = 0.5 * s[m1] ** 2
    out[m2] = 0.5 * (-2.0 * s[m2] ** 2 + 6.0 * s[m2] - 3.0)
    out[m3] = 0.5 * (3.0 - s[m3]) ** 2
    return out


def wjB_matrix(t: np.ndarray, cfg: BasisConfig) -> np.ndarray:
    """Матрица (T, n+2) классических квадратичных B-сплайнов."""
    h = (cfg.b - cfg.a) / cfg.n
    return np.stack([wjB(t, cfg.a, h, jj - 2) for jj in range(cfg.n + 2)], axis=-1)


# ======================================================================
#  Утилиты
# ======================================================================

def W_impl(cfg: BasisConfig, t: np.ndarray, deriv: int = 0,
           basis: MinimalSplineBasis | None = None) -> np.ndarray:
    b = basis if basis is not None else MinimalSplineBasis(cfg)
    tt = torch.as_tensor(np.asarray(t, dtype=float), dtype=torch.float64)
    with torch.no_grad():
        return b.basis(tt, deriv=deriv).numpy()


def rel(err: float, scale: float) -> float:
    return err / max(1.0, scale)


def local_aN(gen, cfg: BasisConfig, k: int):
    """a_m^N для m = k-2, k-1, k в ЛОКАЛЬНОЙ координате интервала k.

    Локальное начало координат берётся ТОЧНО таким, как его применяет
    реализация: c_k = x_k при shift=True и c_k = 0 при shift=False
    (последнее — глобальные координаты, обязательные для H_{p,q}, p != q).

    Возвращает ((3,3), c_k): строка i соответствует m = k-2+i, столбцы —
    компоненты a_m^N.

    Нужен для формы TP-3, применимой к конфигурациям с большим
    абсолютным параметром формы: в глобальных координатах a_j^N для
    H_{k,k} при k*|x| >> 1 в float64 не представим (см. дефект D-12-1
    в [внутр. документ]).
    """
    h = (cfg.b - cfg.a) / cfg.n
    ck = (cfg.a + k * h) if cfg.shift else 0.0
    # локальные узлы x_{k-1}, x_k, x_{k+1}, x_{k+2}
    un = np.array([(cfg.a + (k + o) * h) - ck for o in (-1, 0, 1, 2)])
    P = phi_np(gen, un, 0)
    Q = phi_np(gen, un, 1)
    D = np.cross(P, Q)
    Pm, Qm, Dm = P[0:3], Q[0:3], D[1:4]
    num = np.einsum("ij,ij->i", Dm, Pm)
    den = np.einsum("ij,ij->i", Dm, Qm)
    return Pm - (num / den)[:, None] * Qm, ck
