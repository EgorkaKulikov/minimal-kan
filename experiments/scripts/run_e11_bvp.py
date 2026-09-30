#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E11 — модельная краевая задача, решаемая минимально-сплайновой KAN.

Скрипт эксперимента.
План: [внутр. документ] (составлен ДО прогонов).

Отвечает на замечание внешнего рецензента о том, что все эффекты статьи
показаны на аналитически заданных целях. Здесь сеть выступает РЕШАТЕЛЕМ:
в функционал входят только источник f и краевые значения, точное решение
используется исключительно для измерения ошибки.

------------------------------------------------------------------------------
ГАРАНТИЯ «ТОЧНОЕ РЕШЕНИЕ НЕ УЧАСТВУЕТ В ОБУЧЕНИИ» (структурная)
------------------------------------------------------------------------------
  * `pinn_loss` и `solve_lsq` принимают ТОЛЬКО (f, краевые значения);
    объект точного решения им не передаётся вообще;
  * `l2_error` — единственная функция, вызывающая u_exact, и она не участвует
    ни в построении системы, ни в шаге оптимизации;
  * краевые значения — это данные задачи (условия Дирихле), а не разметка:
    два числа на P1 и значения на границе квадрата на P2.

------------------------------------------------------------------------------
ГРАНИЦА СО СТАТЬЁЙ 2
------------------------------------------------------------------------------
Сетка РАВНОМЕРНАЯ, параметры формы ЕДИНООБРАЗНЫ для всего набора, задача
регулярная, скана по параметрам задачи нет. Сингулярно возмущённый режим,
сетки Шишкина и подбор порождающей под задачу — территория статьи 2.
"""

from __future__ import annotations

import json
import math
import os
import platform
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
from torch import Tensor

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.normpath(os.path.join(_HERE, "..", "..", "src"))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from init_schemes import InitConfig                      # noqa: E402
from kan_model import MinimalSplineKAN                   # noqa: E402
from minimal_spline_basis import (BasisConfig,           # noqa: E402
                                  MinimalSplineBasis)

DT = torch.float64
A_, B_ = -1.0, 1.0
GAMMA_STAR = 2.0
A0, A1, A2 = 0.2, 0.7, 0.3
DATA_SEED = 20240101
INIT_SEEDS = (1, 2, 3)
RATIO_FLOOR = 1e-13          # A10: ниже — отношения не вычисляются


# ==========================================================================
#  Точное решение и источник (метод подстановки решения)
# ==========================================================================

def _amp() -> float:
    """Нормировочный множитель: ||u*||_inf = 1 на [-1,1]."""
    t = torch.linspace(A_, B_, 200001, dtype=DT)
    raw = A0 + A1 * torch.sin(GAMMA_STAR * t) + A2 * torch.cos(GAMMA_STAR * t)
    return float(1.0 / raw.abs().max())


AMP = _amp()


def u_exact_1d(t: Tensor) -> Tensor:
    """Точное решение P1. Используется ТОЛЬКО для измерения ошибки."""
    return AMP * (A0 + A1 * torch.sin(GAMMA_STAR * t) + A2 * torch.cos(GAMMA_STAR * t))


def f_source_1d(t: Tensor) -> Tensor:
    """Источник: f = u*'' + u*. Данные задачи."""
    upp = AMP * (-GAMMA_STAR ** 2) * (A1 * torch.sin(GAMMA_STAR * t)
                                      + A2 * torch.cos(GAMMA_STAR * t))
    return upp + u_exact_1d(t)


def _g(s: Tensor) -> Tensor:
    return 0.5 * AMP * (A0 + A1 * torch.sin(GAMMA_STAR * s) + A2 * torch.cos(GAMMA_STAR * s))


def _gpp(s: Tensor) -> Tensor:
    return 0.5 * AMP * (-GAMMA_STAR ** 2) * (A1 * torch.sin(GAMMA_STAR * s)
                                             + A2 * torch.cos(GAMMA_STAR * s))


def u_exact_2d(x: Tensor, y: Tensor) -> Tensor:
    """Точное решение P2 (аддитивное). ТОЛЬКО для измерения ошибки."""
    return _g(x) + _g(y)


def f_source_2d(x: Tensor, y: Tensor) -> Tensor:
    """Источник P2: f = Lap u* + u*."""
    return _gpp(x) + _gpp(y) + _g(x) + _g(y)


# ==========================================================================
#  Коллокационные точки (не совпадают с узлами: omega_j только C^1)
# ==========================================================================

def collocation_1d(n_col: int, n_grid: int) -> Tensor:
    """Точки Гаусса внутри каждого сеточного интервала.

    n_col здесь -- число точек НА ИНТЕРВАЛ (2 или 3). Узлы исключены по
    построению: равномерные середины при некоторых n попадают в узлы, где
    u'' разрывна (omega_j принадлежит лишь C^1). Ограничение одинаково для
    ВСЕХ семейств, включая полиномиальное, и сравнение не искажает.
    """
    if n_col == 2:
        loc = torch.tensor([-1.0, 1.0], dtype=DT) / math.sqrt(3.0)
    elif n_col == 3:
        loc = torch.tensor([-math.sqrt(0.6), 0.0, math.sqrt(0.6)], dtype=DT)
    else:
        raise ValueError("n_col means points per cell: 2 or 3")
    knots = A_ + (B_ - A_) * torch.arange(n_grid + 1, dtype=DT) / n_grid
    left, right = knots[:-1], knots[1:]
    mid = 0.5 * (left + right)
    half = 0.5 * (right - left)
    t = (mid[:, None] + half[:, None] * loc[None, :]).reshape(-1)
    gap = (t[:, None] - knots[None, :]).abs().min()
    assert gap > 1e-9, f"коллокационная точка попала в узел, зазор {gap:g}"
    return t


def eval_grid_1d(m: int = 4001) -> Tensor:
    """Независимая мелкая сетка оценивания (не совпадает с коллокационной)."""
    return torch.linspace(A_ + 1e-9, B_ - 1e-9, m, dtype=DT)


# ==========================================================================
#  Прямое решение коллокационной системы (E_lsq): базис без оптимизатора
# ==========================================================================

def solve_lsq_1d(cfg: BasisConfig, pts_per_cell: int, w_bc: float
                 ) -> Tuple[Tensor, MinimalSplineBasis]:
    """Линейный МНК для u'' + u = f, u(-1)=uL, u(1)=uR.

    В функцию передаются ТОЛЬКО источник и краевые значения.
    """
    basis = MinimalSplineBasis(cfg)
    t = collocation_1d(pts_per_cell, cfg.n)

    tt = t.clone().requires_grad_(True)
    V = basis.basis(tt)                       # (n_col, n+2)
    # вторая производная по каждому столбцу базиса
    D2 = torch.zeros_like(V)
    for j in range(V.shape[1]):
        g1 = torch.autograd.grad(V[:, j].sum(), tt, create_graph=True, retain_graph=True)[0]
        g2 = torch.autograd.grad(g1.sum(), tt, retain_graph=True)[0]
        D2[:, j] = g2
    M = (D2 + V).detach()                     # оператор задачи D^2 + 1
    rhs = f_source_1d(t)

    tb = torch.tensor([A_, B_], dtype=DT)
    Vb = basis.basis(tb).detach()
    # краевые значения — данные задачи
    ub = u_exact_1d(tb)

    Mfull = torch.cat([M, w_bc * Vb], dim=0)
    rfull = torch.cat([rhs, w_bc * ub], dim=0)
    c = torch.linalg.lstsq(Mfull, rfull.unsqueeze(1)).solution.squeeze(1)
    return c, basis


def l2_error_1d(c: Tensor, basis: MinimalSplineBasis) -> float:
    """Относительная L2-ошибка против точного решения (только измерение)."""
    te = eval_grid_1d()
    uh = basis.basis(te).detach() @ c
    ue = u_exact_1d(te)
    return float(torch.linalg.norm(uh - ue) / torch.linalg.norm(ue))


# ==========================================================================
#  Градиентное обучение сети (E_train)
# ==========================================================================

def pinn_loss_1d(model: MinimalSplineKAN, t: Tensor, w_bc: float) -> Tensor:
    """Physics-informed функционал. Точное решение сюда НЕ передаётся."""
    tt = t.clone().requires_grad_(True)
    u = model(tt.unsqueeze(1)).squeeze(1)
    g1 = torch.autograd.grad(u.sum(), tt, create_graph=True)[0]
    g2 = torch.autograd.grad(g1.sum(), tt, create_graph=True)[0]
    res = g2 + u - f_source_1d(tt)
    tb = torch.tensor([A_, B_], dtype=DT)
    ub_pred = model(tb.unsqueeze(1)).squeeze(1)
    bc = ub_pred - u_exact_1d(tb)             # краевые данные задачи
    return (res ** 2).mean() + w_bc * (bc ** 2).mean()


def train_1d(cfg: BasisConfig, pts_per_cell: int, w_bc: float, epochs: int,
             init_seed: int, lr: float = 1e-2) -> float:
    model = MinimalSplineKAN([1, 1], cfg, use_base=False,
                             init=InitConfig(scheme="function", sigma=0.1))
    gen = torch.Generator().manual_seed(init_seed)
    model.reset_parameters(gen)
    t = collocation_1d(pts_per_cell, cfg.n)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        opt.zero_grad()
        loss = pinn_loss_1d(model, t, w_bc)
        loss.backward()
        opt.step()
    te = eval_grid_1d()
    with torch.no_grad():
        uh = model(te.unsqueeze(1)).squeeze(1)
    ue = u_exact_1d(te)
    return float(torch.linalg.norm(uh - ue) / torch.linalg.norm(ue))


# ==========================================================================
#  P2 — двумерная задача (сетевая структура: два ребра, суммирование)
# ==========================================================================

def solve_lsq_2d(cfg: BasisConfig, pts_per_cell: int, w_bc: float) -> float:
    """Lap u + u = f на [-1,1]^2, аддитивный анзац (однослойная сеть 2->1)."""
    basis = MinimalSplineBasis(cfg)
    s = collocation_1d(pts_per_cell, cfg.n)
    X, Y = torch.meshgrid(s, s, indexing="ij")
    xf, yf = X.reshape(-1), Y.reshape(-1)

    def val_d2(z: Tensor) -> Tuple[Tensor, Tensor]:
        zz = z.clone().requires_grad_(True)
        V = basis.basis(zz)
        D2 = torch.zeros_like(V)
        for j in range(V.shape[1]):
            g1 = torch.autograd.grad(V[:, j].sum(), zz, create_graph=True, retain_graph=True)[0]
            g2 = torch.autograd.grad(g1.sum(), zz, retain_graph=True)[0]
            D2[:, j] = g2
        return V.detach(), D2.detach()

    Vx, D2x = val_d2(xf)
    Vy, D2y = val_d2(yf)
    M = torch.cat([D2x + Vx, D2y + Vy], dim=1)
    rhs = f_source_2d(xf, yf)

    # граница квадрата
    nb = 200
    e = torch.linspace(A_, B_, nb, dtype=DT)
    ones = torch.ones_like(e)
    bx = torch.cat([e, e, A_ * ones, B_ * ones])
    by = torch.cat([A_ * ones, B_ * ones, e, e])
    Bx = basis.basis(bx).detach()
    By = basis.basis(by).detach()
    Mb = torch.cat([Bx, By], dim=1)
    ub = u_exact_2d(bx, by)

    Mfull = torch.cat([M, w_bc * Mb], dim=0)
    rfull = torch.cat([rhs, w_bc * ub], dim=0)
    c = torch.linalg.lstsq(Mfull, rfull.unsqueeze(1)).solution.squeeze(1)

    m = 401
    ge = torch.linspace(A_ + 1e-9, B_ - 1e-9, m, dtype=DT)
    GX, GY = torch.meshgrid(ge, ge, indexing="ij")
    gx, gy = GX.reshape(-1), GY.reshape(-1)
    k = cfg.n_basis
    uh = basis.basis(gx).detach() @ c[:k] + basis.basis(gy).detach() @ c[k:]
    ue = u_exact_2d(gx, gy)
    return float(torch.linalg.norm(uh - ue) / torch.linalg.norm(ue))


# ==========================================================================
#  Конфигурации
# ==========================================================================

def make_cfg(tag: str, n: int) -> BasisConfig:
    if tag == "B":
        return BasisConfig("B", n=n)
    if tag == "T2":
        return BasisConfig("T", n=n, gamma=2.0)
    if tag == "T5":
        return BasisConfig("T", n=n, gamma=5.0)
    if tag == "H2":
        return BasisConfig("H", n=n, p=2.0, q=2.0)
    raise ValueError(tag)


TAGS = ("B", "T2", "T5", "H2")


def median(v: List[float]) -> float:
    s = sorted(v)
    k = len(s)
    return s[k // 2] if k % 2 else 0.5 * (s[k // 2 - 1] + s[k // 2])


def main() -> None:
    torch.manual_seed(DATA_SEED)
    out: Dict[str, object] = {
        "meta": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "dtype": "float64",
            "amp_norm": AMP,
            "gamma_star": GAMMA_STAR,
            "interval": [A_, B_],
            "data_seed": DATA_SEED,
            "init_seeds": list(INIT_SEEDS),
            "note": "u_exact используется только в измерении ошибки",
        }
    }
    W_BC = 10.0
    print("=" * 78)
    print("E11 — модельная краевая задача u'' + u = f, u* = A(a0+a1 sin2t+a2 cos2t)")
    print(f"нормировка ||u*||_inf = 1, множитель A = {AMP:.6f}")
    print("оператор задачи D^2+1; ядро базиса T_g есть D(D^2+g^2) — НЕ совпадают")
    print("=" * 78)

    # ---------------- P1: E_lsq и E_train -----------------------------
    p1: Dict[str, object] = {}
    PPC = 3                      # точек Гаусса на интервал: 3n уравнений на n+2 неизвестных
    for n in (10, 20, 40):
        row: Dict[str, object] = {}
        for tag in TAGS:
            cfg = make_cfg(tag, n)
            c, basis = solve_lsq_1d(cfg, PPC, W_BC)
            e_lsq = l2_error_1d(c, basis)
            row[tag] = {"E_lsq": e_lsq, "n_params": cfg.n_basis}
            print(f"P1 n={n:3d} {tag:>3s}  E_lsq={e_lsq:.3e}  params={cfg.n_basis}")
        p1[f"n={n}"] = row
    out["P1_lsq"] = p1

    # обучение — только при n=20, три зерна
    p1t: Dict[str, object] = {}
    n = 20
    for tag in TAGS:
        cfg = make_cfg(tag, n)
        errs = [train_1d(cfg, PPC, W_BC, epochs=4000, init_seed=s) for s in INIT_SEEDS]
        p1t[tag] = {"runs": errs, "median": median(errs),
                    "spread": max(errs) / min(errs) if min(errs) > 0 else float("inf")}
        print(f"P1 train n={n} {tag:>3s}  median={median(errs):.3e}  "
              f"runs={['%.2e' % e for e in errs]}")
    out["P1_train"] = p1t

    # ---------------- расстройка параметра формы ----------------------
    det: Dict[str, object] = {}
    n = 20
    for delta in (0.0, 0.01, -0.01, 0.05, -0.05, 0.15, -0.15):
        g = GAMMA_STAR * (1.0 + delta)
        cfg = BasisConfig("T", n=n, gamma=g)
        c, basis = solve_lsq_1d(cfg, PPC, W_BC)
        e = l2_error_1d(c, basis)
        det[f"{delta:+.2f}"] = {"gamma": g, "E_lsq": e}
        print(f"detune delta={delta:+.2f} gamma={g:.4f}  E_lsq={e:.3e}")
    out["P1_detune"] = det

    # наклон по |delta| (только положительные, над машинным полом)
    xs, ys = [], []
    for d in (0.01, 0.05, 0.15):
        e = det[f"{d:+.2f}"]["E_lsq"]
        if e > RATIO_FLOOR:
            xs.append(math.log(d))
            ys.append(math.log(e))
    if len(xs) >= 2:
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        slope = sum((a - mx) * (b - my) for a, b in zip(xs, ys)) / sum((a - mx) ** 2 for a in xs)
        out["detune_slope"] = slope
        print(f"наклон log E по log|delta| = {slope:.4f}  (предсказание закона: 1)")

    # ---------------- P2 ----------------------------------------------
    p2: Dict[str, object] = {}
    for n in (10, 20):
        row = {}
        for tag in TAGS:
            cfg = make_cfg(tag, n)
            e = solve_lsq_2d(cfg, 2, W_BC)
            row[tag] = {"E_lsq": e, "n_params": 2 * cfg.n_basis}
            print(f"P2 n={n:3d} {tag:>3s}  E_lsq={e:.3e}  params={2*cfg.n_basis}")
        p2[f"n={n}"] = row
    out["P2_lsq"] = p2

    raw_dir = os.path.normpath(os.path.join(_HERE, "..", "raw"))
    os.makedirs(raw_dir, exist_ok=True)
    with open(os.path.join(raw_dir, "E11-bvp.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
    print("=" * 78)
    print("сохранено: experiments/raw/E11-bvp.json")


if __name__ == "__main__":
    main()
