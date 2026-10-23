#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Эксперимент E13: прямое решение против градиентного обучения при L=1.

Скрипт эксперимента. План: [внутр. документ]
(составлен ДО прогонов).

Проверяется положение: при L=1 выход сети линеен по всем коэффициентам, поэтому
коэффициенты находятся одной линейной задачей наименьших квадратов, а не
градиентным обучением. Измеряется время и достигаемая ошибка.

Все процедуры получают одни и те же данные и одну и ту же тестовую выборку;
число коэффициентов d(n+2) одинаково везде.
"""
from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import torch

ROOT = Path(__file__).resolve().parents[4]

from minimal_kan.core.minimal_spline_basis import BasisConfig, MinimalSplineBasis  # noqa: E402
from minimal_kan.core.kan_model import MinimalSplineKAN                            # noqa: E402

torch.manual_seed(20240101)
DT = torch.float64

RAW = Path(__file__).resolve().parents[1] / "raw"
TAB = Path(__file__).resolve().parents[1] / "tables"
LINES: List[str] = []


def log(s: str = "") -> None:
    print(s)
    LINES.append(s)


# --------------------------------------------------------------------------
# цели (нормировка ||f||_inf = 1 на рабочем отрезке, решение)
# --------------------------------------------------------------------------
def t_harm(x: torch.Tensor) -> torch.Tensor:
    """sin(8 x1) + cos(8 x2), нормировано."""
    v = torch.sin(8.0 * x[..., 0]) + torch.cos(8.0 * x[..., 1])
    return v / 2.0


def t_runge(x: torch.Tensor) -> torch.Tensor:
    """1/(1+25 u^2) по каждой координате: вне всех порождающих пространств."""
    v = 1.0 / (1.0 + 25.0 * x[..., 0] ** 2) + 1.0 / (1.0 + 25.0 * x[..., 1] ** 2)
    return v / 2.0


TARGETS: Dict[str, Callable] = {"harm": t_harm, "runge": t_runge}


def make_cfg(family: str, n: int) -> BasisConfig:
    if family == "T":
        return BasisConfig("T", n=n, gamma=4.0, dtype=DT)
    if family == "H":
        return BasisConfig("H", n=n, p=3.0, q=3.0, dtype=DT)
    return BasisConfig("B", n=n, dtype=DT)


def make_data(tgt: Callable, n_tr: int = 1000, n_te: int = 2000
              ) -> Tuple[torch.Tensor, ...]:
    g = torch.Generator().manual_seed(20240101)
    x_tr = torch.rand(n_tr, 2, generator=g, dtype=DT) * 2.0 - 1.0
    x_te = torch.rand(n_te, 2, generator=g, dtype=DT) * 2.0 - 1.0
    return x_tr, tgt(x_tr), x_te, tgt(x_te)


def rmse(pred: torch.Tensor, y: torch.Tensor) -> float:
    return float(torch.sqrt(((pred - y) ** 2).mean()))


# --------------------------------------------------------------------------
# (а) прямое решение: блочная матрица плана [A_1 | A_2]
# --------------------------------------------------------------------------
def design(basis: MinimalSplineBasis, x: torch.Tensor) -> torch.Tensor:
    """(N, d*(n+2)) — блоки по координатам."""
    return torch.cat([basis.basis(x[:, p].contiguous()) for p in range(x.shape[1])], dim=1)


def direct_solve(family: str, n: int, data, repeats: int = 5) -> Dict:
    x_tr, y_tr, x_te, y_te = data
    cfg = make_cfg(family, n)
    basis = MinimalSplineBasis(cfg)
    times: List[float] = []
    coef = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        A = design(basis, x_tr)
        sol = torch.linalg.lstsq(A, y_tr.unsqueeze(-1), driver="gelsd")
        coef = sol.solution.squeeze(-1)
        times.append(time.perf_counter() - t0)
    A_te = design(basis, x_te)
    times.sort()
    return {"family": family, "n": n, "n_coef": int(coef.numel()),
            "rmse": rmse(A_te @ coef, y_te),
            "sec_median": times[len(times) // 2],
            "sec_spread": times[-1] / max(times[0], 1e-12),
            "cond": float(torch.linalg.cond(design(basis, x_tr)))}


# --------------------------------------------------------------------------
# (б,в) градиентное обучение
# --------------------------------------------------------------------------
def grad_train(family: str, n: int, data, epochs: int, opt_name: str,
               lr: float = 1e-2, seed: int = 1) -> Dict:
    x_tr, y_tr, x_te, y_te = data
    cfg = make_cfg(family, n)
    model = MinimalSplineKAN([2, 1], cfg, use_base=False)
    gen = torch.Generator().manual_seed(seed)
    model.reset_parameters(gen)
    if opt_name == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=lr)
    else:
        opt = torch.optim.LBFGS(model.parameters(), lr=lr, max_iter=20,
                                history_size=50, line_search_fn="strong_wolfe")
    t0 = time.perf_counter()
    for _ in range(epochs):
        def closure():
            opt.zero_grad(set_to_none=True)
            loss = ((model(x_tr).squeeze(-1) - y_tr) ** 2).mean()
            loss.backward()
            return loss
        if opt_name == "lbfgs":
            opt.step(closure)
        else:
            closure()
            opt.step()
    sec = time.perf_counter() - t0
    with torch.no_grad():
        err = rmse(model(x_te).squeeze(-1), y_te)
    return {"family": family, "n": n, "opt": opt_name, "epochs": epochs,
            "n_coef": sum(p.numel() for p in model.parameters()),
            "rmse": err, "sec": sec}


def main() -> None:
    log("=" * 78)
    log("E13. Прямое решение против градиентного обучения (L=1)")
    log("=" * 78)
    log(f"Оборудование: {platform.platform()} / {platform.processor() or 'arm64'}")
    log(f"torch {torch.__version__}, dtype float64, CPU")
    log()

    res: Dict = {"direct": [], "grad": [], "checks": {}}
    combos = [("harm", "T", "matched"), ("harm", "H", "mismatched"),
              ("harm", "B", "baseline"), ("runge", "T", "outside-T"),
              ("runge", "B", "outside-B")]

    # ---- часть 1: основное сравнение ------------------------------------
    log("-" * 78)
    log("ЧАСТЬ 1. Ошибка и время: прямое решение против Adam и LBFGS")
    log("-" * 78)
    for tname, fam, label in combos:
        data = make_data(TARGETS[tname])
        for n in (10, 20, 40):
            d = direct_solve(fam, n, data)
            d.update({"target": tname, "label": label})
            res["direct"].append(d)
            log(f"[{label:12s} n={n:3d}] прямое: rmse={d['rmse']:.3e}  "
                f"t={1e3*d['sec_median']:.2f} мс (разброс {d['sec_spread']:.2f}x)  "
                f"coef={d['n_coef']}  cond={d['cond']:.2e}")
            for ep in (1000, 3000, 10000, 30000, 60000):
                g = grad_train(fam, n, data, ep, "adam")
                g.update({"target": tname, "label": label})
                res["grad"].append(g)
                log(f"{'':16s} adam {ep:6d}: rmse={g['rmse']:.3e}  "
                    f"t={g['sec']:.2f} с  coef={g['n_coef']}")
            for it in (100, 300, 1000):
                g = grad_train(fam, n, data, it, "lbfgs", lr=1.0)
                g.update({"target": tname, "label": label})
                res["grad"].append(g)
                log(f"{'':16s} lbfgs{it:6d}: rmse={g['rmse']:.3e}  "
                    f"t={g['sec']:.2f} с  coef={g['n_coef']}")
            log()

    # ---- часть 2: H-C, линейность при L=1 и её отсутствие при L=2 --------
    log("-" * 78)
    log("ЧАСТЬ 2. H-C: линейность по коэффициентам при L=1 и L=2")
    log("-" * 78)
    x = torch.rand(64, 2, dtype=DT) * 2 - 1
    for L, widths in ((1, [2, 1]), (2, [2, 3, 1])):
        cfg = make_cfg("T", 20)
        m = MinimalSplineKAN(widths, cfg, use_base=False)
        m.reset_parameters(torch.Generator().manual_seed(7))
        with torch.no_grad():
            y1 = m(x).clone()
            for p in m.parameters():
                p.mul_(2.0)
            y2 = m(x).clone()
        ratio = float((y2 / y1).median())
        dev = float((y2 / y1 - 2.0).abs().max())
        log(f"  L={L}: медиана y(2c)/y(c) = {ratio:.6f}, max|откл. от 2| = {dev:.3e}"
            f"  -> {'линейно' if dev < 1e-10 else 'НЕ линейно'}")
        res["checks"][f"L{L}_scale_ratio"] = ratio
        res["checks"][f"L{L}_scale_dev"] = dev
    log()

    # ---- часть 3: H-D, остаточный член ----------------------------------
    log("-" * 78)
    log("ЧАСТЬ 3. H-D: применимость прямого решения при обучаемом w_b")
    log("-" * 78)
    data = make_data(TARGETS["harm"])
    x_tr, y_tr, x_te, y_te = data
    for n in (10, 20, 40):
        cfg = make_cfg("T", n)
        basis = MinimalSplineBasis(cfg)
        silu = lambda t: t * torch.sigmoid(t)
        A_tr = torch.cat([design(basis, x_tr),
                          silu(x_tr[:, 0:1]), silu(x_tr[:, 1:2])], dim=1)
        A_te = torch.cat([design(basis, x_te),
                          silu(x_te[:, 0:1]), silu(x_te[:, 1:2])], dim=1)
        t0 = time.perf_counter()
        c = torch.linalg.lstsq(A_tr, y_tr.unsqueeze(-1), driver="gelsd").solution.squeeze(-1)
        sec = time.perf_counter() - t0
        e = rmse(A_te @ c, y_te)
        base = [d for d in res["direct"]
                if d["label"] == "matched" and d["n"] == n][0]["rmse"]
        log(f"  n={n:3d}: с остаточным членом rmse={e:.3e} (t={1e3*sec:.2f} мс) "
            f"против {base:.3e} при w_b=0")
        res["checks"][f"resid_n{n}"] = {"rmse_with_base": e, "rmse_wb0": base}
    log()

    RAW.mkdir(parents=True, exist_ok=True)
    (RAW / "E13-direct.json").write_text(json.dumps(res, indent=1, ensure_ascii=False),
                                         encoding="utf-8")
    (RAW / "E13-direct.txt").write_text("\n".join(LINES), encoding="utf-8")
    print(f"\nсохранено: {RAW/'E13-direct.json'}")


if __name__ == "__main__":
    main()
