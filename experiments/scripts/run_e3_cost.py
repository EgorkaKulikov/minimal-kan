#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E3 — вычислительная стоимость (RQ6) и фальсификация модели L7.

Модель L7 (статус `conjecture`, [внутр. документ]) предсказывает:
  (L7a) eta = dC/(C + 3*N_out) = O(1/N_out)  -- overhead убывает с шириной;
  (L7b) eta не зависит от числа узлов n при разреженной схеме;
  (L7c) dC сводится к ДВУМ трансцендентным вызовам, поэтому overhead
        семейств T и H должен быть ОДИНАКОВ.

(L7c) — основная проверка: она не зависит от абсолютных величин.

Замеряется: forward, backward, полный шаг обучения, разовая стоимость
МНК-проекции схемы 'function' (L-17: её нельзя смешивать с per-step).
Все замеры — медиана из 7 повторов после 3 прогревочных, float64, CPU.
"""

from __future__ import annotations

import json
import os

import torch

from common_e347 import Tee, machine_info, median_iqr, timeit
from baseline_kan import BSplineKAN
from init_schemes import InitConfig
from kan_model import MinimalSplineKAN
from minimal_spline_basis import BasisConfig, MinimalSplineBasis, runtime_checks

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "raw")

SEED = 20240101


def cfg_for(family: str, n: int, mode: str = "auto") -> BasisConfig:
    """Конфигурация базиса с параметрами формы в рабочем диапазоне.

    gamma и q подобраны так, чтобы безразмерный параметр gamma*h = q*h = 1.0
    при ЛЮБОМ n. Это существенно: по L8 базис зависит от (gamma,h) только
    через произведение, поэтому фиксация произведения делает сравнение по n
    честным (иначе менялась бы «трудность» конфигурации, а не только n).
    """
    h = 2.0 / n
    if family == "B":
        return BasisConfig("B", n=n, eval_mode=mode)
    if family == "T":
        return BasisConfig("T", n=n, gamma=1.0 / h, eval_mode=mode)
    return BasisConfig("H", n=n, p=1.0 / h, q=1.0 / h, eval_mode=mode)


def bench_forward_backward(family: str, n: int, n_in: int, n_out: int,
                           batch: int, depth: int = 1, mode: str = "auto"):
    """Замер forward / backward / (forward+backward) одного прогона."""
    torch.manual_seed(SEED)
    bc = cfg_for(family, n, mode)
    widths = [n_in] + [n_out] * depth
    m = MinimalSplineKAN(widths, bc)
    x = torch.rand(batch, n_in, dtype=torch.float64) * 2 - 1

    with runtime_checks(False):
        fwd, fwd_iqr = timeit(lambda: m(x))

        def fb():
            m.zero_grad(set_to_none=True)
            m(x).sum().backward()

        tot, tot_iqr = timeit(fb)
    return dict(family=family, n=n, n_in=n_in, n_out=n_out, batch=batch,
                depth=depth, mode=mode, fwd=fwd, fwd_iqr=fwd_iqr,
                total=tot, total_iqr=tot_iqr, bwd=max(tot - fwd, 0.0),
                params=m.n_trainable())


def overhead(rows, key_fn, families=("T", "H")):
    """eta = (t_family - t_B)/t_B при совпадающих остальных параметрах."""
    out = []
    base = {key_fn(r): r for r in rows if r["family"] == "B"}
    for r in rows:
        if r["family"] in families and key_fn(r) in base:
            b = base[key_fn(r)]
            out.append(dict(**{k: r[k] for k in
                              ("family", "n", "n_out", "batch", "depth", "mode")},
                            eta_fwd=(r["fwd"] - b["fwd"]) / b["fwd"],
                            eta_total=(r["total"] - b["total"]) / b["total"],
                            t=r["fwd"], t_base=b["fwd"]))
    return out


def main() -> None:
    print("=" * 78)
    print("E3 — вычислительная стоимость; фальсификация модели L7")
    print("=" * 78)
    print(json.dumps(machine_info(), ensure_ascii=False, indent=2))
    print("\nЗамеры: медиана из 7 повторов, 3 прогревочных, float64, CPU.")
    print("Параметры формы: gamma*h = q*h = 1.0 при любом n (по L8).\n")

    all_rows = []

    # ---------------------------------------------------------------
    # (L7a) зависимость overhead от ширины слоя N_out
    # ---------------------------------------------------------------
    print("-" * 78)
    print("(L7a) overhead vs ширина N_out   [n=16, batch=1024, depth=1]")
    print("-" * 78)
    rows_a = []
    for nout in (1, 4, 16, 64, 256):
        for fam in ("B", "T", "H"):
            rows_a.append(bench_forward_backward(fam, 16, 1, nout, 1024))
    all_rows += rows_a
    ov_a = overhead(rows_a, lambda r: (r["n"], r["n_out"], r["batch"], r["depth"]))
    print(f"{'N_out':>6} | {'eta_fwd(T)':>12} {'eta_fwd(H)':>12} | "
          f"{'t_B,ms':>9} {'t_T,ms':>9} {'t_H,ms':>9}")
    for nout in (1, 4, 16, 64, 256):
        et = [o for o in ov_a if o["family"] == "T" and o["n_out"] == nout]
        eh = [o for o in ov_a if o["family"] == "H" and o["n_out"] == nout]
        tb = [r for r in rows_a if r["family"] == "B" and r["n_out"] == nout]
        tt = [r for r in rows_a if r["family"] == "T" and r["n_out"] == nout]
        th = [r for r in rows_a if r["family"] == "H" and r["n_out"] == nout]
        print(f"{nout:6d} | {et[0]['eta_fwd']:12.3f} {eh[0]['eta_fwd']:12.3f} | "
              f"{tb[0]['fwd']*1e3:9.3f} {tt[0]['fwd']*1e3:9.3f} {th[0]['fwd']*1e3:9.3f}")

    # ---------------------------------------------------------------
    # (L7b) зависимость overhead от числа узлов n
    # ---------------------------------------------------------------
    print("\n" + "-" * 78)
    print("(L7b) overhead vs число узлов n   [N_out=16, batch=1024, depth=1]")
    print("-" * 78)
    rows_b = []
    for n in (4, 8, 16, 32, 64):
        for fam in ("B", "T", "H"):
            rows_b.append(bench_forward_backward(fam, n, 1, 16, 1024))
    all_rows += rows_b
    ov_b = overhead(rows_b, lambda r: (r["n"], r["n_out"], r["batch"], r["depth"]))
    print(f"{'n':>6} | {'eta_fwd(T)':>12} {'eta_fwd(H)':>12} | "
          f"{'t_B,ms':>9} {'t_T,ms':>9} {'t_H,ms':>9}")
    for n in (4, 8, 16, 32, 64):
        et = [o for o in ov_b if o["family"] == "T" and o["n"] == n]
        eh = [o for o in ov_b if o["family"] == "H" and o["n"] == n]
        tb = [r for r in rows_b if r["family"] == "B" and r["n"] == n]
        tt = [r for r in rows_b if r["family"] == "T" and r["n"] == n]
        th = [r for r in rows_b if r["family"] == "H" and r["n"] == n]
        print(f"{n:6d} | {et[0]['eta_fwd']:12.3f} {eh[0]['eta_fwd']:12.3f} | "
              f"{tb[0]['fwd']*1e3:9.3f} {tt[0]['fwd']*1e3:9.3f} {th[0]['fwd']*1e3:9.3f}")

    # ---------------------------------------------------------------
    # (L7c) T против H — ключевая проверка
    # ---------------------------------------------------------------
    print("\n" + "-" * 78)
    print("(L7c) T против H: overhead ОБЯЗАН совпадать (оба = 2 трансц. вызова)")
    print("-" * 78)
    print(f"{'конфигурация':>28} | {'eta(T)':>9} {'eta(H)':>9} | "
          f"{'|разность|':>10} {'H/T':>7}")
    l7c = []
    for src, label in ((ov_a, "N_out"), (ov_b, "n")):
        for o_t in [o for o in src if o["family"] == "T"]:
            o_h = [o for o in src if o["family"] == "H"
                   and o["n"] == o_t["n"] and o["n_out"] == o_t["n_out"]]
            if not o_h:
                continue
            o_h = o_h[0]
            d = abs(o_t["eta_fwd"] - o_h["eta_fwd"])
            ratio = o_h["eta_fwd"] / o_t["eta_fwd"] if o_t["eta_fwd"] else float("nan")
            l7c.append(dict(n=o_t["n"], n_out=o_t["n_out"], eta_T=o_t["eta_fwd"],
                            eta_H=o_h["eta_fwd"], diff=d, ratio=ratio))
            label_cfg = f"n={o_t['n']}, N_out={o_t['n_out']}"
            print(f"{label_cfg:>28} | "
                  f"{o_t['eta_fwd']:9.3f} {o_h['eta_fwd']:9.3f} | {d:10.3f} {ratio:7.2f}")

    # ---------------------------------------------------------------
    # размер батча
    # ---------------------------------------------------------------
    print("\n" + "-" * 78)
    print("Размер батча   [n=16, N_out=16, depth=1]")
    print("-" * 78)
    rows_c = []
    for batch in (64, 1024):
        for fam in ("B", "T", "H"):
            rows_c.append(bench_forward_backward(fam, 16, 1, 16, batch))
    all_rows += rows_c
    ov_c = overhead(rows_c, lambda r: (r["n"], r["n_out"], r["batch"], r["depth"]))
    for batch in (64, 1024):
        et = [o for o in ov_c if o["family"] == "T" and o["batch"] == batch][0]
        eh = [o for o in ov_c if o["family"] == "H" and o["batch"] == batch][0]
        print(f"  batch={batch:5d}: eta(T)={et['eta_fwd']:7.3f}  eta(H)={eh['eta_fwd']:7.3f}")

    # ---------------------------------------------------------------
    # глубина
    # ---------------------------------------------------------------
    print("\n" + "-" * 78)
    print("Глубина L   [n=16, N_out=16, batch=1024]")
    print("-" * 78)
    rows_d = []
    for depth in (1, 2, 3):
        for fam in ("B", "T", "H"):
            rows_d.append(bench_forward_backward(fam, 16, 1, 16, 1024, depth=depth))
    all_rows += rows_d
    ov_d = overhead(rows_d, lambda r: (r["n"], r["n_out"], r["batch"], r["depth"]))
    for depth in (1, 2, 3):
        et = [o for o in ov_d if o["family"] == "T" and o["depth"] == depth][0]
        eh = [o for o in ov_d if o["family"] == "H" and o["depth"] == depth][0]
        print(f"  L={depth}: eta(T)={et['eta_fwd']:7.3f}  eta(H)={eh['eta_fwd']:7.3f}")

    # ---------------------------------------------------------------
    # backward отдельно (пробел G-L7-1: модель не покрывает обратный проход)
    # ---------------------------------------------------------------
    print("\n" + "-" * 78)
    print("Прямой и обратный проход раздельно (пробел G-L7-1)")
    print("-" * 78)
    print(f"{'семейство':>10} {'N_out':>6} | {'fwd,ms':>9} {'bwd,ms':>9} "
          f"{'bwd/fwd':>8} | {'eta_fwd':>8} {'eta_total':>10}")
    for nout in (4, 64):
        base = [r for r in rows_a if r["family"] == "B" and r["n_out"] == nout][0]
        for fam in ("B", "T", "H"):
            r = [x for x in rows_a if x["family"] == fam and x["n_out"] == nout][0]
            print(f"{fam:>10} {nout:6d} | {r['fwd']*1e3:9.3f} {r['bwd']*1e3:9.3f} "
                  f"{r['bwd']/max(r['fwd'],1e-12):8.2f} | "
                  f"{(r['fwd']-base['fwd'])/base['fwd']:8.3f} "
                  f"{(r['total']-base['total'])/base['total']:10.3f}")

    # ---------------------------------------------------------------
    # dense против sparse (пробел G-L7-2: порог n=16 постулирован)
    # ---------------------------------------------------------------
    print("\n" + "-" * 78)
    print("dense против sparse   [N_out=16, batch=1024] (пробел G-L7-2)")
    print("-" * 78)
    print(f"{'n':>6} | " + " | ".join(f"{f'{f} dense/sparse':>20}" for f in ("B", "T", "H")))
    rows_e = []
    for n in (4, 8, 16, 32, 64, 128):
        cells = []
        for fam in ("B", "T", "H"):
            rd = bench_forward_backward(fam, n, 1, 16, 1024, mode="dense")
            rs = bench_forward_backward(fam, n, 1, 16, 1024, mode="sparse")
            rows_e += [rd, rs]
            cells.append(f"{rd['fwd']*1e3:9.3f}/{rs['fwd']*1e3:9.3f}")
        print(f"{n:6d} | " + " | ".join(f"{c:>20}" for c in cells))
    all_rows += rows_e

    # ---------------------------------------------------------------
    # внешний кубический ориентир (проектное решение: обязателен в каждой таблице)
    # ---------------------------------------------------------------
    print("\n" + "-" * 78)
    print("Внешний кубический ориентир при равном бюджете (G+k = n+2)")
    print("-" * 78)
    ext = []
    for n in (8, 16, 32):
        torch.manual_seed(SEED)
        mb = BSplineKAN([1, 16], grid_size=n - 1, order=3, use_base=False)
        x = torch.rand(1024, 1, dtype=torch.float64) * 2 - 1
        tf, _ = timeit(lambda: mb(x))

        def fb():
            mb.zero_grad(set_to_none=True)
            mb(x).sum().backward()

        tt, _ = timeit(fb)
        b = [r for r in rows_b if r["family"] == "B" and r["n"] == n][0]
        ext.append(dict(n=n, fwd=tf, total=tt, params=mb.n_trainable(),
                        params_ms=b["params"],
                        eta_vs_quadratic=(tf - b["fwd"]) / b["fwd"]))
        print(f"  n={n:3d}: кубический fwd={tf*1e3:8.3f} ms (params={mb.n_trainable()}) | "
              f"квадратичный B fwd={b['fwd']*1e3:8.3f} ms (params={b['params']}) | "
              f"eta={ext[-1]['eta_vs_quadratic']:+.3f}")

    # ---------------------------------------------------------------
    # разовая стоимость МНК-проекции схемы 'function' (L-17)
    # ---------------------------------------------------------------
    print("\n" + "-" * 78)
    print("Разовая стоимость инициализации 'function' (МНК-проекция), L-17")
    print("-" * 78)
    init_rows = []
    for fam in ("B", "T", "H"):
        bc = cfg_for(fam, 16)
        for scheme in ("coef", "function"):
            ic = InitConfig(scheme=scheme, sigma=0.1)

            def build(_bc=bc, _ic=ic):
                torch.manual_seed(SEED)
                MinimalSplineKAN([1, 16], _bc, init=_ic)

            t, _ = timeit(build, repeats=5, warmup=2)
            init_rows.append(dict(family=fam, scheme=scheme, seconds=t))
        c = [r for r in init_rows if r["family"] == fam and r["scheme"] == "coef"][0]
        f = [r for r in init_rows if r["family"] == fam and r["scheme"] == "function"][0]
        step = [r for r in rows_b if r["family"] == fam and r["n"] == 16][0]["total"]
        print(f"  {fam}: coef={c['seconds']*1e3:8.3f} ms  function={f['seconds']*1e3:8.3f} ms  "
              f"(= {f['seconds']/max(step,1e-12):7.1f} шагов обучения)")

    with open(os.path.join(RAW, "e3-cost.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(rows=all_rows, l7c=l7c, external=ext, init=init_rows,
                       machine=machine_info()), fh, ensure_ascii=False, indent=1)
    print(f"\n[сохранено] raw/e3-cost.json ({len(all_rows)} замеров)")


if __name__ == "__main__":
    os.makedirs(RAW, exist_ok=True)
    with Tee(os.path.join(RAW, "e3-cost.txt")):
        main()
