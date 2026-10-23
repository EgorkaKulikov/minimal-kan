#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E13, дополнительный прогон: ИСТИННО согласованная конфигурация.

Причина (врезка «изменено ПОСЛЕ прогонов», см. results-E13.md §0): в основном
прогоне `run_e13_direct.py` строка `matched` была помечена ошибочно. Цель
sin(8 x1)+cos(8 x2) задана в рабочей переменной x из [-1,1], поэтому
согласованная порождающая — T с gamma=8, тогда как в прогоне взята gamma=4
(расстройка ровно вдвое). Проверено: gamma=8 даёт 1.07e-15, gamma=4 даёт
1.50e-02 при n=10.

Здесь прогоняется истинно согласованная конфигурация. Именно она отвечает на
замечание рецензента: достигает ли градиентное обучение уровня прямого решения
там, где этот уровень есть машинный пол.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import torch

ROOT = Path(__file__).resolve().parents[4]

from minimal_kan.core.minimal_spline_basis import BasisConfig, MinimalSplineBasis  # noqa: E402
from minimal_kan.core.kan_model import MinimalSplineKAN                            # noqa: E402

DT = torch.float64
RAW = Path(__file__).resolve().parents[1] / "raw"
LINES: List[str] = []


def log(s: str = "") -> None:
    print(s, flush=True)
    LINES.append(s)


def tgt(x):
    return (torch.sin(8.0 * x[..., 0]) + torch.cos(8.0 * x[..., 1])) / 2.0


def design(b, x):
    return torch.cat([b.basis(x[:, p].contiguous()) for p in range(x.shape[1])], dim=1)


def main() -> None:
    g = torch.Generator().manual_seed(20240101)
    x_tr = torch.rand(1000, 2, generator=g, dtype=DT) * 2 - 1
    y_tr = tgt(x_tr)
    x_te = torch.rand(2000, 2, generator=g, dtype=DT) * 2 - 1
    y_te = tgt(x_te)

    res: Dict = {"direct": [], "grad": []}
    log("=" * 78)
    log("E13-доп. Истинно согласованная конфигурация: T с gamma=8")
    log("=" * 78)

    for n in (10, 20, 40):
        cfg = BasisConfig("T", n=n, gamma=8.0, dtype=DT)
        b = MinimalSplineBasis(cfg)
        times = []
        for _ in range(5):
            t0 = time.perf_counter()
            A = design(b, x_tr)
            c = torch.linalg.lstsq(A, y_tr.unsqueeze(-1), driver="gelsd").solution.squeeze(-1)
            times.append(time.perf_counter() - t0)
        times.sort()
        e = float(torch.sqrt(((design(b, x_te) @ c - y_te) ** 2).mean()))
        d = {"n": n, "rmse": e, "sec_median": times[len(times) // 2],
             "sec_spread": times[-1] / max(times[0], 1e-12),
             "n_coef": int(c.numel())}
        res["direct"].append(d)
        log(f"[n={n:3d}] прямое: rmse={e:.3e}  t={1e3*d['sec_median']:.2f} мс  "
            f"(разброс {d['sec_spread']:.2f}x)  coef={d['n_coef']}")

        for opt_name, budgets, lr in (("adam", (1000, 10000, 60000), 1e-2),
                                      ("lbfgs", (100, 1000), 1.0)):
            for ep in budgets:
                m = MinimalSplineKAN([2, 1], cfg, use_base=False)
                m.reset_parameters(torch.Generator().manual_seed(1))
                opt = (torch.optim.Adam(m.parameters(), lr=lr) if opt_name == "adam"
                       else torch.optim.LBFGS(m.parameters(), lr=lr, max_iter=20,
                                              history_size=50,
                                              line_search_fn="strong_wolfe"))
                t0 = time.perf_counter()
                for _ in range(ep):
                    def closure():
                        opt.zero_grad(set_to_none=True)
                        loss = ((m(x_tr).squeeze(-1) - y_tr) ** 2).mean()
                        loss.backward()
                        return loss
                    if opt_name == "lbfgs":
                        opt.step(closure)
                    else:
                        closure()
                        opt.step()
                sec = time.perf_counter() - t0
                with torch.no_grad():
                    err = float(torch.sqrt(((m(x_te).squeeze(-1) - y_te) ** 2).mean()))
                res["grad"].append({"n": n, "opt": opt_name, "epochs": ep,
                                    "rmse": err, "sec": sec})
                log(f"{'':9s} {opt_name:5s}{ep:6d}: rmse={err:.3e}  t={sec:.2f} с  "
                    f"отставание от прямого: {err/max(e,1e-300):.2e}x")
        log()

    (RAW / "E13-matched.json").write_text(json.dumps(res, indent=1, ensure_ascii=False),
                                          encoding="utf-8")
    (RAW / "E13-matched.txt").write_text("\n".join(LINES), encoding="utf-8")


if __name__ == "__main__":
    main()
