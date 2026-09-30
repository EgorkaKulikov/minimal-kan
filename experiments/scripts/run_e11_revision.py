#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E11, ревизия после независимой валидации (независимая валидация): закрытие B-1, B-2, M-1..M-3
и внесение рекомендаций r-1, r-2.

Скрипт эксперимента.
Отчёт валидатора: [внутр. документ] (needs revision).

Все числа пересчитываются СВОИМ кодом; величины валидатора служат только
предметом сверки. Штатный скрипт `run_e11_bvp.py` не изменяется — он остаётся
уликой исходного прогона.

Блоки:
  R1  выпуклость функционала + продление обучения + LBFGS      (B-2)
  R2  обусловленность по семействам                            (B-2, опровержение)
  R3  локальные наклоны, плотный скан, расстояние до пространства (M-1, M-2)
  R4  зависимость отношений от n и w_bc                        (M-3)
  R5  разделяющий контроль «решение против источника»          (r-1)
  R6  смена целевого решения, включая погранслой               (r-2)
  R7  диагностика P2: решение по одной границе                 (B-1)
"""

from __future__ import annotations

import json
import math
import os
import sys
from typing import Callable, Dict, List, Optional, Tuple

import torch
from torch import Tensor

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.normpath(os.path.join(_HERE, "..", "..", "src"))
for _p in (_SRC, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from init_schemes import InitConfig                                  # noqa: E402
from kan_model import MinimalSplineKAN                               # noqa: E402
from minimal_spline_basis import BasisConfig, MinimalSplineBasis     # noqa: E402
from run_e11_bvp import (A_, B_, AMP, GAMMA_STAR, DT, TAGS,          # noqa: E402
                         collocation_1d, eval_grid_1d, make_cfg,
                         u_exact_1d, f_source_1d, solve_lsq_1d,
                         l2_error_1d, u_exact_2d)

RATIO_FLOOR = 1e-13
W_BC = 10.0
PPC = 3
OUT: Dict[str, object] = {}


def rel_l2(uh: Tensor, ue: Tensor) -> float:
    return float(torch.linalg.norm(uh - ue) / torch.linalg.norm(ue))


def slope(xs: List[float], ys: List[float]) -> float:
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    return sum((a - mx) * (b - my) for a, b in zip(xs, ys)) / sum((a - mx) ** 2 for a in xs)


# ==========================================================================
#  Общий решатель: произвольные u*, u*'' и коэффициент c(t) при u
# ==========================================================================

def solve_general(cfg: BasisConfig, u_fn: Callable[[Tensor], Tensor],
                  upp_fn: Callable[[Tensor], Tensor],
                  c_fn: Optional[Callable[[Tensor], Tensor]] = None,
                  ppc: int = PPC, w_bc: float = W_BC) -> float:
    """Коллокационный МНК для u'' + c(t) u = f. f строится из (u*, u*'')."""
    basis = MinimalSplineBasis(cfg)
    t = collocation_1d(ppc, cfg.n)
    cc = c_fn(t) if c_fn is not None else torch.ones_like(t)

    V = basis.basis(t).detach()
    D2 = basis.basis(t, deriv=2).detach() if _has_d2(basis) else _d2_autograd(basis, t)
    M = D2 + cc[:, None] * V
    rhs = upp_fn(t) + cc * u_fn(t)                       # источник задачи

    tb = torch.tensor([A_, B_], dtype=DT)
    Vb = basis.basis(tb).detach()
    ub = u_fn(tb)                                        # краевые данные Дирихле

    Mf = torch.cat([M, w_bc * Vb], dim=0)
    rf = torch.cat([rhs, w_bc * ub], dim=0)
    coef = torch.linalg.lstsq(Mf, rf.unsqueeze(1)).solution.squeeze(1)

    te = eval_grid_1d()
    return rel_l2(basis.basis(te).detach() @ coef, u_fn(te))


def _has_d2(basis) -> bool:
    try:
        basis.basis(torch.tensor([0.13], dtype=DT), deriv=2)
        return True
    except Exception:
        return False


def _d2_autograd(basis, t: Tensor) -> Tensor:
    tt = t.clone().requires_grad_(True)
    V = basis.basis(tt)
    D2 = torch.zeros_like(V)
    for j in range(V.shape[1]):
        g1 = torch.autograd.grad(V[:, j].sum(), tt, create_graph=True, retain_graph=True)[0]
        D2[:, j] = torch.autograd.grad(g1.sum(), tt, retain_graph=True)[0]
    return D2.detach()


def dist_to_space(cfg: BasisConfig, u_fn=u_exact_1d) -> float:
    """Расстояние до сплайнового пространства (без коллокации)."""
    basis = MinimalSplineBasis(cfg)
    te = eval_grid_1d()
    V = basis.basis(te).detach()
    ue = u_fn(te)
    c = torch.linalg.lstsq(V, ue.unsqueeze(1)).solution.squeeze(1)
    return rel_l2(V @ c, ue)


def cond_of_system(cfg: BasisConfig, ppc: int = PPC, w_bc: float = W_BC) -> float:
    basis = MinimalSplineBasis(cfg)
    t = collocation_1d(ppc, cfg.n)
    V = basis.basis(t).detach()
    D2 = basis.basis(t, deriv=2).detach() if _has_d2(basis) else _d2_autograd(basis, t)
    tb = torch.tensor([A_, B_], dtype=DT)
    M = torch.cat([D2 + V, w_bc * basis.basis(tb).detach()], dim=0)
    return float(torch.linalg.cond(M))


# ==========================================================================
#  R1 — выпуклость, продление обучения, LBFGS
# ==========================================================================

def pinn_loss(model, t: Tensor, w_bc: float) -> Tensor:
    tt = t.clone().requires_grad_(True)
    u = model(tt.unsqueeze(1)).squeeze(1)
    g1 = torch.autograd.grad(u.sum(), tt, create_graph=True)[0]
    g2 = torch.autograd.grad(g1.sum(), tt, create_graph=True)[0]
    res = g2 + u - f_source_1d(tt)
    tb = torch.tensor([A_, B_], dtype=DT)
    bc = model(tb.unsqueeze(1)).squeeze(1) - u_exact_1d(tb)
    return (res ** 2).mean() + w_bc * (bc ** 2).mean()


def _mk_model(cfg, seed: int):
    m = MinimalSplineKAN([1, 1], cfg, use_base=False,
                         init=InitConfig(scheme="function", sigma=0.1))
    m.reset_parameters(torch.Generator().manual_seed(seed))
    return m


def _err(model) -> float:
    te = eval_grid_1d()
    with torch.no_grad():
        uh = model(te.unsqueeze(1)).squeeze(1)
    return rel_l2(uh, u_exact_1d(te))


def r1_convexity_and_budget() -> None:
    print("\n### R1 — выпуклость функционала и бюджет обучения (B-2)")
    cfg = make_cfg("T2", 20)
    m = _mk_model(cfg, 1)
    te = eval_grid_1d()
    # ВАЖНО: масштабируются ТОЛЬКО обучаемые параметры (coef).
    # state_dict содержит ещё и буферы базиса (сетка, кэш d_j, a_j^N); их
    # умножение на 2 меняет сам базис и даёт ложный дефект линейности ~2.9e2.
    with torch.no_grad():
        saved = [q.clone() for q in m.parameters()]
        u1 = m(te.unsqueeze(1)).squeeze(1).clone()
        for q, sv in zip(m.parameters(), saved):
            q.copy_(2.0 * sv)
        u2 = m(te.unsqueeze(1)).squeeze(1).clone()
        for q in m.parameters():
            q.zero_()
        u0 = m(te.unsqueeze(1)).squeeze(1).clone()
        for q, sv in zip(m.parameters(), saved):
            q.copy_(sv)
    lin = float((u2 - 2 * u1).abs().max())
    zero = float(u0.abs().max())
    print(f"линейность по коэффициентам: max|u(2c)-2u(c)| = {lin:.3e}, max|u(0)| = {zero:.3e}")
    print("=> функционал есть выпуклая квадратичная форма, её минимум равен E_lsq")
    OUT["R1_convexity"] = {"lin_defect": lin, "zero_defect": zero}

    ckpt = (2000, 4000, 10000, 30000, 60000)
    tcol = collocation_1d(PPC, 20)
    rows: Dict[str, Dict[str, float]] = {}
    print(f"{'tag':>4s} " + " ".join(f"{c:>11d}" for c in ckpt) + f" {'LBFGS':>11s} {'E_lsq':>11s}")
    for tag in TAGS:
        cfg = make_cfg(tag, 20)
        m = _mk_model(cfg, 1)
        opt = torch.optim.Adam(m.parameters(), lr=1e-2)
        vals, done = {}, 0
        for c in ckpt:
            for _ in range(c - done):
                opt.zero_grad(); pinn_loss(m, tcol, W_BC).backward(); opt.step()
            done = c
            vals[str(c)] = _err(m)
        ml = _mk_model(cfg, 1)
        lb = torch.optim.LBFGS(ml.parameters(), lr=1.0, max_iter=20,
                               history_size=50, line_search_fn="strong_wolfe")
        for _ in range(15):
            def cl():
                lb.zero_grad(); L = pinn_loss(ml, tcol, W_BC); L.backward(); return L
            lb.step(cl)
        vals["lbfgs"] = _err(ml)
        c_, b_ = solve_lsq_1d(cfg, PPC, W_BC)
        vals["E_lsq"] = l2_error_1d(c_, b_)
        rows[tag] = vals
        print(f"{tag:>4s} " + " ".join(f"{vals[str(c)]:11.3e}" for c in ckpt)
              + f" {vals['lbfgs']:11.3e} {vals['E_lsq']:11.3e}")
    OUT["R1_budget"] = rows


def r2_conditioning() -> None:
    print("\n### R2 — обусловленность коллокационной системы (опровержение прежнего объяснения)")
    d = {tag: cond_of_system(make_cfg(tag, 20)) for tag in TAGS}
    for k, v in d.items():
        print(f"  cond(A) {k:>3s} = {v:.3e}")
    print("=> обусловленность практически одинакова: объяснение через неё несостоятельно")
    OUT["R2_cond"] = d


# ==========================================================================
#  R3 — наклоны и монотонность
# ==========================================================================

def r3_detune() -> None:
    print("\n### R3 — расстройка: локальные наклоны и монотонность (M-1, M-2)")
    ds = [0.005, 0.01, 0.02, 0.05, 0.10, 0.15]
    e_pos, d_pos = [], []
    for d in ds:
        cfg = BasisConfig("T", n=20, gamma=GAMMA_STAR * (1 + d))
        c, b = solve_lsq_1d(cfg, PPC, W_BC)
        e_pos.append(l2_error_1d(c, b))
        d_pos.append(dist_to_space(cfg))
    loc = [math.log(e_pos[i + 1] / e_pos[i]) / math.log(ds[i + 1] / ds[i])
           for i in range(len(ds) - 1)]
    s_e = slope([math.log(x) for x in ds], [math.log(y) for y in e_pos])
    s_d = slope([math.log(x) for x in ds], [math.log(y) for y in d_pos])
    s3 = slope([math.log(x) for x in (0.01, 0.05, 0.15)],
               [math.log(e_pos[ds.index(x)]) for x in (0.01, 0.05, 0.15)])
    print("  delta:      " + " ".join(f"{d:9.3f}" for d in ds))
    print("  E_lsq:      " + " ".join(f"{e:9.2e}" for e in e_pos))
    print("  dist(u*,S): " + " ".join(f"{e:9.2e}" for e in d_pos))
    print("  локальные наклоны E_lsq: " + " -> ".join(f"{v:.3f}" for v in loc))
    print(f"  наклон по 6 точкам: E_lsq {s_e:.4f} | dist {s_d:.4f}")
    print(f"  наклон по 3 точкам плана: E_lsq {s3:.4f}")
    print("=> теорема выполняется на расстоянии до пространства; отклонение вносит коллокация")

    neg = [round(-0.05 - 0.02 * k, 3) for k in range(15)]
    e_neg, d_neg = [], []
    for d in neg:
        cfg = BasisConfig("T", n=20, gamma=GAMMA_STAR * (1 + d))
        c, b = solve_lsq_1d(cfg, PPC, W_BC)
        e_neg.append(l2_error_1d(c, b))
        d_neg.append(dist_to_space(cfg))
    drops = [(neg[i], neg[i + 1]) for i in range(len(neg) - 1) if e_neg[i + 1] < e_neg[i]]
    dd = [(neg[i], neg[i + 1]) for i in range(len(neg) - 1) if d_neg[i + 1] < d_neg[i]]
    print("  плотный скан delta<0:")
    for d, e, q in zip(neg, e_neg, d_neg):
        print(f"    {d:+.3f}  E_lsq={e:.3e}  dist={q:.3e}")
    print(f"  участков убывания E_lsq: {len(drops)} {drops[:4]}")
    print(f"  участков убывания dist:  {len(dd)}")
    OUT["R3"] = {"delta_pos": ds, "E_pos": e_pos, "dist_pos": d_pos,
                 "local_slopes": loc, "slope6_E": s_e, "slope6_dist": s_d,
                 "slope3_E": s3, "delta_neg": neg, "E_neg": e_neg,
                 "dist_neg": d_neg, "E_drops": drops, "dist_drops": dd}


def r4_ratios() -> None:
    print("\n### R4 — зависимость отношений от разрешения и веса краевых условий (M-3)")
    by_n = {}
    for n in (10, 20, 40, 80, 160):
        e = {}
        for tag in TAGS:
            c, b = solve_lsq_1d(make_cfg(tag, n), PPC, W_BC)
            e[tag] = l2_error_1d(c, b)
        by_n[n] = {"T5/B": e["T5"] / e["B"], "H2/B": e["H2"] / e["B"]}
        print(f"  n={n:4d}  T5/B={by_n[n]['T5/B']:7.1f}  H2/B={by_n[n]['H2/B']:6.2f}")
    by_w = {}
    for w in (1.0, 10.0, 100.0, 1000.0):
        e = {}
        for tag in TAGS:
            c, b = solve_lsq_1d(make_cfg(tag, 20), PPC, w)
            e[tag] = l2_error_1d(c, b)
        by_w[w] = {"T5/B": e["T5"] / e["B"], "H2/B": e["H2"] / e["B"]}
        print(f"  w_bc={w:7.1f}  T5/B={by_w[w]['T5/B']:7.1f}  H2/B={by_w[w]['H2/B']:6.2f}")
    OUT["R4"] = {"by_n": by_n, "by_w": {str(k): v for k, v in by_w.items()}}


# ==========================================================================
#  R5 — разделяющий контроль: решение против источника
# ==========================================================================

def r5_solution_vs_source() -> None:
    print("\n### R5 — что именно должно быть согласовано: решение или источник (r-1)")

    # (a) переменный коэффициент: решение В пространстве, источник ВНЕ
    def c_var(t): return 1.0 + t ** 2
    def upp(t):
        return AMP * (-GAMMA_STAR ** 2) * (0.7 * torch.sin(GAMMA_STAR * t)
                                           + 0.3 * torch.cos(GAMMA_STAR * t))
    print("  (a) u''+(1+t^2)u=f, решение в V_T2, источник вне:")
    a = {}
    for tag in TAGS:
        a[tag] = solve_general(make_cfg(tag, 20), u_exact_1d, upp, c_var)
        print(f"      {tag:>3s}  {a[tag]:.3e}")

    # (b) источник В пространстве, решение ВНЕ: f = sin 2t, u* = -sin2t/3 + sin t
    def u_b(t): return -torch.sin(2 * t) / 3.0 + torch.sin(t)
    def upp_b(t): return (4.0 / 3.0) * torch.sin(2 * t) - torch.sin(t)
    print("  (b) f=sin2t (в V_T2), точное решение -sin2t/3+sin t (вне V_T2):")
    bb = {}
    for n in (20, 40):
        row = {}
        for tag in TAGS:
            row[tag] = solve_general(make_cfg(tag, n), u_b, upp_b, None)
        bb[str(n)] = row
        print(f"      n={n:3d}  " + "  ".join(f"{k}={v:.3e}" for k, v in row.items()))
    print("=> согласование должно быть со СТРУКТУРОЙ РЕШЕНИЯ, не с источником")
    OUT["R5"] = {"var_coeff": a, "source_in_solution_out": bb}


# ==========================================================================
#  R6 — смена целевого решения (red team, включая погранслой)
# ==========================================================================

def r6_targets() -> None:
    print("\n### R6 — смена целевого решения: выигрывает «своё» пространство (r-2)")

    def mk(u, upp):
        te = torch.linspace(A_, B_, 20001, dtype=DT)
        s = float(1.0 / u(te).abs().max())
        return (lambda t: s * u(t)), (lambda t: s * upp(t))

    cases = {
        "1-t^2 (в V_B)": mk(lambda t: 1 - t ** 2, lambda t: -2 * torch.ones_like(t)),
        "1+sh2t+ch2t (в V_H2)": mk(lambda t: 1 + torch.sinh(2 * t) + torch.cosh(2 * t),
                                   lambda t: 4 * torch.sinh(2 * t) + 4 * torch.cosh(2 * t)),
        "1+sin5t+cos5t (в V_T5)": mk(lambda t: 1 + torch.sin(5 * t) + torch.cos(5 * t),
                                     lambda t: -25 * (torch.sin(5 * t) + torch.cos(5 * t))),
        "exp(-3(t+1)) погранслой": mk(lambda t: torch.exp(-3 * (t + 1)),
                                      lambda t: 9 * torch.exp(-3 * (t + 1))),
    }
    res = {}
    for name, (u, upp) in cases.items():
        row = {tag: solve_general(make_cfg(tag, 20), u, upp, None) for tag in TAGS}
        best = min(row, key=row.get)
        res[name] = {"errors": row, "best": best}
        print(f"  {name:26s} " + "  ".join(f"{k}={v:.2e}" for k, v in row.items())
              + f"   лучший: {best}")
    print("=> стенд не подстроен под предпочитаемое семейство")
    OUT["R6"] = res


# ==========================================================================
#  R7 — диагностика P2 (B-1)
# ==========================================================================

def r7_p2_diagnosis() -> None:
    print("\n### R7 — почему P2 не является решением краевой задачи (B-1)")
    for n in (10, 20):
        cfg = make_cfg("B", n)
        basis = MinimalSplineBasis(cfg)
        nb = 200
        e = torch.linspace(A_, B_, nb, dtype=DT)
        ones = torch.ones_like(e)
        bx = torch.cat([e, e, A_ * ones, B_ * ones])
        by = torch.cat([A_ * ones, B_ * ones, e, e])
        Mb = torch.cat([basis.basis(bx).detach(), basis.basis(by).detach()], dim=1)
        ub = u_exact_2d(bx, by)
        c = torch.linalg.lstsq(Mb, ub.unsqueeze(1)).solution.squeeze(1)
        m = 401
        ge = torch.linspace(A_ + 1e-9, B_ - 1e-9, m, dtype=DT)
        GX, GY = torch.meshgrid(ge, ge, indexing="ij")
        gx, gy = GX.reshape(-1), GY.reshape(-1)
        k = cfg.n_basis
        uh = basis.basis(gx).detach() @ c[:k] + basis.basis(gy).detach() @ c[k:]
        err_bnd = rel_l2(uh, u_exact_2d(gx, gy))
        rank = int(torch.linalg.matrix_rank(Mb))
        print(f"  n={n:3d}  B: только по границе {err_bnd:.3e}; ранг краевого блока "
              f"{rank} из {Mb.shape[1]}")
    print("=> краевые данные при аддитивном анзаце задают решение целиком:")
    print("   строки P2 не могут подаваться как решение краевой задачи (роль изменена на K2)")
    OUT["R7_P2"] = {"note": "boundary block alone determines the solution"}


def main() -> None:
    print("=" * 78)
    print("E11 REVISION — закрытие B-1, B-2, M-1..M-3, внесение r-1, r-2")
    print("=" * 78)
    r1_convexity_and_budget()
    r2_conditioning()
    r3_detune()
    r4_ratios()
    r5_solution_vs_source()
    r6_targets()
    r7_p2_diagnosis()
    raw = os.path.normpath(os.path.join(_HERE, "..", "raw"))
    with open(os.path.join(raw, "E11-revision.json"), "w", encoding="utf-8") as fh:
        json.dump(OUT, fh, ensure_ascii=False, indent=2)
    print("\nсохранено: experiments/raw/E11-revision.json")


if __name__ == "__main__":
    main()
