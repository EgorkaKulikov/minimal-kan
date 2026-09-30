#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E3 (версия 2) — вычислительная стоимость с КОНТРОЛЕМ ШУМА ИЗМЕРЕНИЯ.

ПОЧЕМУ ПОНАДОБИЛАСЬ ВЕРСИЯ 2
----------------------------
Первый прогон (`raw/e3-cost.txt`) дал ОТРИЦАТЕЛЬНЫЕ значения overhead
(до eta = -0.40), то есть «тригонометрический базис быстрее полиномиального».
Это физически невозможно: T выполняет ту же арифметику, что и B, ПЛЮС два
трансцендентных вызова. Следовательно, в том прогоне шум измерения превышал
измеряемый эффект, и ни одно из тех чисел не интерпретируемо.

Это ровно условие 2 из раздела «Условия, при которых модель НЕ работает»
самой модели L7: «в PyTorch реальное время определяется обращениями к памяти
и диспетчеризацией ядер, а не числом арифметических операций».

ЧТО ИСПРАВЛЕНО
--------------
1. **Контроль шума (главное).** Измеряется eta(B vs B) — две независимые
   реализации ОДНОГО И ТОГО ЖЕ семейства. Истинное значение равно нулю,
   поэтому наблюдаемое отклонение и есть шумовой пол. Ни одно значение
   |eta| ниже этого пола не интерпретируется.
2. **Чередование замеров** (round-robin по семействам внутри повтора):
   тепловой дрейф и планировщик влияют на все семейства одинаково,
   а не накапливаются в том, что измерялось последним.
3. **Минимум вместо медианы** как основная оценка: минимум — наименее
   загрязнённая планировщиком статистика (медиана приводится тоже).
4. **Крупная нагрузка**: батч до 65536, чтобы арифметика доминировала над
   диспетчеризацией.
5. **Изоляция базиса**: замеряется ОТДЕЛЬНО чистое вычисление базиса
   (там и живёт различие семейств) и полный слой.
"""

from __future__ import annotations

import json
import math
import os
import time

import torch

from common_e347 import Tee, machine_info, median_iqr
from baseline_kan import BSplineKAN
from init_schemes import InitConfig
from kan_model import MinimalSplineKAN
from minimal_spline_basis import BasisConfig, MinimalSplineBasis, runtime_checks

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "raw")
SEED = 20240101


def cfg_for(family: str, n: int, mode: str = "auto") -> BasisConfig:
    """Конфигурация с фиксированным безразмерным параметром gamma*h = q*h = 1.

    По L8 базис зависит от (gamma,h) только через произведение, поэтому его
    фиксация делает сравнение по n честным: меняется n, а не «трудность».
    """
    h = 2.0 / n
    if family == "B":
        return BasisConfig("B", n=n, eval_mode=mode)
    if family == "T":
        return BasisConfig("T", n=n, gamma=1.0 / h, eval_mode=mode)
    return BasisConfig("H", n=n, p=1.0 / h, q=1.0 / h, eval_mode=mode)


def timed_interleaved(tasks: dict, repeats: int = 15, warmup: int = 5) -> dict:
    """Чередующийся замер набора задач.

    tasks: {метка: callable}. Внутри каждого повтора задачи выполняются
    по кругу, поэтому дрейф частоты/температуры действует на все задачи
    одинаково и не создаёт систематического преимущества.

    Возвращает {метка: {'min','med','iqr','all'}}.
    """
    for _ in range(warmup):
        for fn in tasks.values():
            fn()
    acc = {k: [] for k in tasks}
    for _ in range(repeats):
        for k, fn in tasks.items():
            t0 = time.perf_counter()
            fn()
            acc[k].append(time.perf_counter() - t0)
    out = {}
    for k, ts in acc.items():
        med, iqr = median_iqr(ts)
        out[k] = dict(min=min(ts), med=med, iqr=iqr)
    return out


def basis_tasks(n: int, batch: int, mode: str = "auto"):
    """Задачи «чистое вычисление базиса» + контрольная копия B."""
    x = torch.rand(batch, dtype=torch.float64) * 2 - 1
    tasks, objs = {}, {}
    for fam in ("B", "T", "H"):
        b = MinimalSplineBasis(cfg_for(fam, n, mode))
        objs[fam] = b
        tasks[fam] = (lambda _b=b: _b.basis(x))
    # КОНТРОЛЬ: второй независимый экземпляр того же семейства B.
    b2 = MinimalSplineBasis(cfg_for("B", n, mode))
    objs["B_ctrl"] = b2
    tasks["B_ctrl"] = (lambda _b=b2: _b.basis(x))
    return tasks, objs


def main() -> None:
    print("=" * 78)
    print("E3 v2 — вычислительная стоимость с контролем шума измерения")
    print("=" * 78)
    print(json.dumps(machine_info(), ensure_ascii=False, indent=2))
    print("\nОценка: МИНИМУМ из 15 чередующихся повторов (5 прогревочных).")
    print("B_ctrl — вторая независимая копия семейства B; её истинный")
    print("overhead равен НУЛЮ, поэтому |eta(B_ctrl)| = шумовой пол.\n")

    out = dict(machine=machine_info(), basis=[], layer=[], noise=[],
               external=[], init=[], dense_sparse=[])

    with runtime_checks(False):
        # ==============================================================
        # 1. Чистое вычисление базиса при разных батчах
        # ==============================================================
        print("=" * 78)
        print("1. ЧИСТОЕ ВЫЧИСЛЕНИЕ БАЗИСА (там и живёт различие семейств)")
        print("=" * 78)
        print(f"{'batch':>8} {'n':>5} | {'t_B,ms':>9} {'t_T,ms':>9} {'t_H,ms':>9} | "
              f"{'eta_T':>8} {'eta_H':>8} | {'шум':>8}")
        for batch in (1024, 16384, 65536):
            for n in (8, 16, 32):
                tasks, _ = basis_tasks(n, batch)
                r = timed_interleaved(tasks)
                tb = r["B"]["min"]
                eta_t = (r["T"]["min"] - tb) / tb
                eta_h = (r["H"]["min"] - tb) / tb
                noise = abs(r["B_ctrl"]["min"] - tb) / tb
                out["basis"].append(dict(batch=batch, n=n, mode="auto",
                                         t_B=tb, t_T=r["T"]["min"],
                                         t_H=r["H"]["min"],
                                         t_Bctrl=r["B_ctrl"]["min"],
                                         eta_T=eta_t, eta_H=eta_h, noise=noise,
                                         med_B=r["B"]["med"], med_T=r["T"]["med"],
                                         med_H=r["H"]["med"]))
                mark = "" if max(abs(eta_t), abs(eta_h)) > 3 * noise else "  (< 3x шума)"
                print(f"{batch:8d} {n:5d} | {tb*1e3:9.3f} {r['T']['min']*1e3:9.3f} "
                      f"{r['H']['min']*1e3:9.3f} | {eta_t:8.3f} {eta_h:8.3f} | "
                      f"{noise:8.3f}{mark}")

        # ==============================================================
        # 2. (L7c) T против H при большой нагрузке
        # ==============================================================
        print("\n" + "=" * 78)
        print("2. (L7c) T против H — ключевая проверка модели L7")
        print("=" * 78)
        print("Оба семейства делают РОВНО 2 трансцендентных вызова, поэтому")
        print("их overhead обязан совпадать в пределах шума.\n")
        print(f"{'batch':>8} {'n':>5} | {'eta_T':>8} {'eta_H':>8} | "
              f"{'|разн.|':>8} {'шум':>8} | вердикт")
        for row in out["basis"]:
            if row["batch"] < 16384:
                continue
            d = abs(row["eta_T"] - row["eta_H"])
            verdict = "совместимо" if d <= 3 * row["noise"] else "РАЗЛИЧАЮТСЯ"
            print(f"{row['batch']:8d} {row['n']:5d} | {row['eta_T']:8.3f} "
                  f"{row['eta_H']:8.3f} | {d:8.3f} {row['noise']:8.3f} | {verdict}")

        # ==============================================================
        # 3. (L7a) overhead vs ширина слоя
        # ==============================================================
        print("\n" + "=" * 78)
        print("3. (L7a) overhead ПОЛНОГО СЛОЯ vs ширина N_out  [n=16, batch=16384]")
        print("=" * 78)
        print("Модель предсказывает eta = O(1/N_out): базис считается один раз")
        print("на ребро, а агрегирование растёт линейно по N_out.\n")
        print(f"{'N_out':>7} | {'t_B,ms':>9} {'t_T,ms':>9} {'t_H,ms':>9} | "
              f"{'eta_T':>8} {'eta_H':>8} | {'шум':>8}")
        batch = 16384
        for nout in (1, 4, 16, 64, 256):
            x = torch.rand(batch, 1, dtype=torch.float64) * 2 - 1
            tasks = {}
            for fam in ("B", "T", "H"):
                torch.manual_seed(SEED)
                m = MinimalSplineKAN([1, nout], cfg_for(fam, 16))
                tasks[fam] = (lambda _m=m: _m(x))
            torch.manual_seed(SEED)
            mc = MinimalSplineKAN([1, nout], cfg_for("B", 16))
            tasks["B_ctrl"] = (lambda _m=mc: _m(x))

            r = timed_interleaved(tasks, repeats=11, warmup=4)
            tb = r["B"]["min"]
            eta_t = (r["T"]["min"] - tb) / tb
            eta_h = (r["H"]["min"] - tb) / tb
            noise = abs(r["B_ctrl"]["min"] - tb) / tb
            out["layer"].append(dict(n_out=nout, batch=batch, t_B=tb,
                                     t_T=r["T"]["min"], t_H=r["H"]["min"],
                                     eta_T=eta_t, eta_H=eta_h, noise=noise))
            print(f"{nout:7d} | {tb*1e3:9.3f} {r['T']['min']*1e3:9.3f} "
                  f"{r['H']['min']*1e3:9.3f} | {eta_t:8.3f} {eta_h:8.3f} | {noise:8.3f}")

        # ==============================================================
        # 4. (L7b) overhead vs число узлов
        # ==============================================================
        print("\n" + "=" * 78)
        print("4. (L7b) overhead vs число узлов n  [N_out=16, batch=16384]")
        print("=" * 78)
        print(f"{'n':>7} {'режим':>8} | {'t_B,ms':>9} {'t_T,ms':>9} {'t_H,ms':>9} | "
              f"{'eta_T':>8} {'eta_H':>8} | {'шум':>8}")
        for mode in ("sparse", "dense"):
            for n in (4, 8, 16, 32, 64, 128):
                x = torch.rand(batch, 1, dtype=torch.float64) * 2 - 1
                tasks = {}
                for fam in ("B", "T", "H"):
                    torch.manual_seed(SEED)
                    m = MinimalSplineKAN([1, 16], cfg_for(fam, n, mode))
                    tasks[fam] = (lambda _m=m: _m(x))
                torch.manual_seed(SEED)
                mc = MinimalSplineKAN([1, 16], cfg_for("B", n, mode))
                tasks["B_ctrl"] = (lambda _m=mc: _m(x))

                r = timed_interleaved(tasks, repeats=11, warmup=4)
                tb = r["B"]["min"]
                eta_t = (r["T"]["min"] - tb) / tb
                eta_h = (r["H"]["min"] - tb) / tb
                noise = abs(r["B_ctrl"]["min"] - tb) / tb
                out["dense_sparse"].append(dict(n=n, mode=mode, t_B=tb,
                                                t_T=r["T"]["min"], t_H=r["H"]["min"],
                                                eta_T=eta_t, eta_H=eta_h, noise=noise))
                print(f"{n:7d} {mode:>8} | {tb*1e3:9.3f} {r['T']['min']*1e3:9.3f} "
                      f"{r['H']['min']*1e3:9.3f} | {eta_t:8.3f} {eta_h:8.3f} | {noise:8.3f}")

        # ==============================================================
        # 5. dense против sparse: измерение порога (пробел G-L7-2)
        # ==============================================================
        print("\n" + "=" * 78)
        print("5. Порог переключения dense/sparse (пробел G-L7-2)")
        print("=" * 78)
        print("Агент 04 постулировал порог n=16 БЕЗ измерения. Здесь он измеряется.")
        print("Отношение = t_dense / t_sparse; > 1 означает выгоду sparse.\n")
        print(f"{'n':>7} | " + " | ".join(f"{f:>16}" for f in ("B", "T", "H")))
        for n in (4, 8, 16, 32, 64, 128):
            cells = []
            for fam in ("B", "T", "H"):
                d = [r for r in out["dense_sparse"]
                     if r["n"] == n and r["mode"] == "dense"][0][f"t_{fam}"]
                s = [r for r in out["dense_sparse"]
                     if r["n"] == n and r["mode"] == "sparse"][0][f"t_{fam}"]
                cells.append(f"{d/s:16.3f}")
            print(f"{n:7d} | " + " | ".join(cells))

        # ==============================================================
        # 6. Прямой и обратный проход (пробел G-L7-1)
        # ==============================================================
        print("\n" + "=" * 78)
        print("6. Прямой и обратный проход раздельно (пробел G-L7-1)")
        print("=" * 78)
        print("Модель L7 сформулирована ТОЛЬКО для прямого прохода; для")
        print("обратного предсказания нет. Здесь оно измеряется.\n")
        print(f"{'N_out':>7} {'сем.':>6} | {'fwd,ms':>9} {'fwd+bwd,ms':>12} "
              f"{'bwd/fwd':>9} | {'eta_fwd':>9} {'eta_full':>9}")
        bwd_rows = []
        for nout in (4, 64):
            x = torch.rand(4096, 1, dtype=torch.float64) * 2 - 1
            models = {}
            for fam in ("B", "T", "H"):
                torch.manual_seed(SEED)
                models[fam] = MinimalSplineKAN([1, nout], cfg_for(fam, 16))
            f_tasks = {f: (lambda _m=m: _m(x)) for f, m in models.items()}

            def make_fb(mm):
                def fb():
                    mm.zero_grad(set_to_none=True)
                    mm(x).sum().backward()
                return fb

            fb_tasks = {f: make_fb(m) for f, m in models.items()}
            rf = timed_interleaved(f_tasks, repeats=11, warmup=4)
            rfb = timed_interleaved(fb_tasks, repeats=11, warmup=4)
            for fam in ("B", "T", "H"):
                ef = (rf[fam]["min"] - rf["B"]["min"]) / rf["B"]["min"]
                eu = (rfb[fam]["min"] - rfb["B"]["min"]) / rfb["B"]["min"]
                bwd_rows.append(dict(n_out=nout, family=fam, fwd=rf[fam]["min"],
                                     full=rfb[fam]["min"], eta_fwd=ef, eta_full=eu))
                print(f"{nout:7d} {fam:>6} | {rf[fam]['min']*1e3:9.3f} "
                      f"{rfb[fam]['min']*1e3:12.3f} "
                      f"{(rfb[fam]['min']-rf[fam]['min'])/rf[fam]['min']:9.2f} | "
                      f"{ef:9.3f} {eu:9.3f}")
        out["backward"] = bwd_rows

        # ==============================================================
        # 7. Внешний кубический ориентир
        # ==============================================================
        print("\n" + "=" * 78)
        print("7. Внешний кубический ориентир при равном бюджете (G+k = n+2)")
        print("=" * 78)
        for n in (8, 16, 32):
            x = torch.rand(16384, 1, dtype=torch.float64) * 2 - 1
            torch.manual_seed(SEED)
            mq = MinimalSplineKAN([1, 16], cfg_for("B", n))
            torch.manual_seed(SEED)
            mc = BSplineKAN([1, 16], grid_size=n - 1, order=3, use_base=False)
            r = timed_interleaved({"quad": (lambda: mq(x)),
                                   "cubic": (lambda: mc(x))}, repeats=11, warmup=4)
            eta = (r["cubic"]["min"] - r["quad"]["min"]) / r["quad"]["min"]
            out["external"].append(dict(n=n, quad=r["quad"]["min"],
                                        cubic=r["cubic"]["min"], eta=eta,
                                        p_quad=mq.n_trainable(),
                                        p_cubic=mc.n_trainable()))
            print(f"  n={n:3d}: квадратичный {r['quad']['min']*1e3:8.3f} ms "
                  f"({mq.n_trainable()} пар.) | кубический {r['cubic']['min']*1e3:8.3f} ms "
                  f"({mc.n_trainable()} пар.) | eta={eta:+.3f}")

        # ==============================================================
        # 8. Разовая стоимость инициализации 'function' (L-17)
        # ==============================================================
        print("\n" + "=" * 78)
        print("8. Разовая стоимость инициализации 'function' (L-17)")
        print("=" * 78)
        print("Схема 'function' добавляет РАЗОВОЕ МНК на слой. Её нельзя")
        print("смешивать с per-step стоимостью: она платится один раз.\n")
        for fam in ("B", "T", "H"):
            bc = cfg_for(fam, 16)
            tasks = {}
            for scheme in ("coef", "function"):
                ic = InitConfig(scheme=scheme, sigma=0.1)

                def build(_bc=bc, _ic=ic):
                    torch.manual_seed(SEED)
                    MinimalSplineKAN([1, 16], _bc, init=_ic)

                tasks[scheme] = build
            r = timed_interleaved(tasks, repeats=7, warmup=3)
            step = [x for x in out["layer"] if x["n_out"] == 16][0][f"t_{fam}"]
            extra = r["function"]["min"] - r["coef"]["min"]
            out["init"].append(dict(family=fam, coef=r["coef"]["min"],
                                    function=r["function"]["min"], extra=extra,
                                    fwd_equiv=extra / step))
            print(f"  {fam}: coef={r['coef']['min']*1e3:8.3f} ms  "
                  f"function={r['function']['min']*1e3:8.3f} ms  "
                  f"надбавка={extra*1e3:8.3f} ms (= {extra/step:6.1f} прямых проходов)")

    with open(os.path.join(RAW, "e3-cost-v2.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(f"\n[сохранено] raw/e3-cost-v2.json")


if __name__ == "__main__":
    os.makedirs(RAW, exist_ok=True)
    with Tee(os.path.join(RAW, "e3-cost-v2.txt")):
        main()
