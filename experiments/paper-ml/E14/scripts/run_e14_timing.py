#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E14 — ВРЕМЯ ОБУЧЕНИЯ: закрытие оси (iii) заявленного результата 5.

План: [внутр. документ] (составлен до прогонов).

------------------------------------------------------------------------------
ЧТО МЕРИТСЯ
------------------------------------------------------------------------------
  M1  время одной эпохи обучения (forward + backward + шаг оптимизатора);
  M2  время и число эпох до достижения допуска eps in {1e-3,1e-5,1e-7};
  M3  время построения базиса (однократная стоимость), отдельно от обучения.

------------------------------------------------------------------------------
ПОЧЕМУ ЗДЕСЬ ЕСТЬ КОНТРОЛЬНАЯ ПАРАМЕТРИЗАЦИЯ B_ctrl
------------------------------------------------------------------------------
Дефект D-13-3 (эксперимент E3): разброс относительного overhead между
НЕЗАВИСИМЫМИ прогонами сопоставим с самим эффектом, а контроль «B против
второго экземпляра B», истинное eta которого равно нулю по построению, давал
по модулю до 0.233. Поэтому величины E3 в рукопись не вошли.

Здесь контроль встроен в схему: B_ctrl — второй независимый экземпляр
полиномиальной параметризации, проходящий весь путь измерения наравне с
остальными. Наблюдаемое |eta_ctrl| есть РАЗРЕШАЮЩАЯ СПОСОБНОСТЬ метода:
всякий эффект, не превосходящий её с запасом, объявляется неразличимым.

------------------------------------------------------------------------------
ЕДИНЫЕ УСЛОВИЯ (A7)
------------------------------------------------------------------------------
float64, CPU, полный батч, одни и те же данные и seeds, Adam с шагом 1e-2,
бюджет параметров n+2 на ребро у всех параметризаций. Внутри реплики
параметризации обходятся по кругу, поэтому тепловой дрейф действует на все
одинаково. Дорогие runtime-assertions отключены: они не входят в предмет
замера и не меняют численный результат.

Прогон должен выполняться ИЗОЛИРОВАННО, без параллельной нагрузки.
"""

from __future__ import annotations

import json
import math
import os
import statistics
import sys
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "common"))  # experiments/paper-ml/common
from common_e347 import (GAMMA_BASIS, KAPPA_BASIS, Tee, machine_info,
                         median_iqr, normalize_target)
from minimal_kan.core.competing_bases import StructuredKAN, equalize_budget
from minimal_kan.core.lsq_fit import lsq_fit_edge
from minimal_kan.core.kan_model import MinimalSplineKAN
from minimal_kan.core.minimal_spline_basis import BasisConfig, MinimalSplineBasis, runtime_checks
from minimal_kan.core.targets import get_target
from minimal_kan.core.training import TrainConfig, make_dataset

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.abspath(os.path.join(HERE, "..", "raw"))

DT = torch.float64

# --- M1 -------------------------------------------------------------------
R_REPLICATES = 40      # независимых реплик полного замера
EPOCH_BLOCK = 100      # эпох в измеряемом блоке одной реплики
WARMUP_EPOCHS = 20     # отбрасываемый прогрев (измеряется отдельно)
N_VALUES = (10, 20, 40)

# --- M2 -------------------------------------------------------------------
N_TOL = 20             # разрешение для замера времени до допуска
EPS_LEVELS = (1e-3, 1e-5, 1e-7)   # те же уровни, что в table-E2-nodes.tex
MAX_EPOCHS = 60000
CHECK_EVERY = 50

# --- M3 -------------------------------------------------------------------
BUILD_REPEATS = 30

# Порядок обхода фиксирован: контроль идёт последним, чтобы он не оказывался
# систематически в более выгодной позиции по тепловому режиму, чем B.
FAMILIES = ("B", "T", "H", "cheb", "B_ctrl")

LABELS = {
    "B": r"$\mathcal{B}$",
    "T": r"$\mathcal{T}_{4}$",
    "H": r"$\mathcal{H}_{3,3}$",
    "cheb": r"Чебышёв",
    "B_ctrl": r"$\mathcal{B}^{\mathrm{ctrl}}$",
}


def basis_cfg(family: str, n: int) -> BasisConfig:
    """Конфигурация минимально-сплайнового базиса.

    Параметры формы взяты те же, что в основных экспериментах статьи
    (GAMMA_BASIS = 4, KAPPA_BASIS = 3), чтобы замер относился к той же
    конфигурации, в которой измерена точность.
    """
    if family in ("B", "B_ctrl"):
        return BasisConfig("B", n=n, dtype=DT)
    if family == "T":
        return BasisConfig("T", n=n, gamma=GAMMA_BASIS, dtype=DT)
    if family == "H":
        return BasisConfig("H", n=n, p=KAPPA_BASIS, q=KAPPA_BASIS, dtype=DT)
    raise ValueError(family)


def make_model(family: str, n: int, seed: int = 1) -> torch.nn.Module:
    """Свежая модель L=1, d->1 с уравненным бюджетом n+2 на ребро."""
    if family == "cheb":
        m = StructuredKAN([1, 1], "chebyshev", equalize_budget(n, "chebyshev"),
                          dtype=DT)
    else:
        m = MinimalSplineKAN([1, 1], basis_cfg(family, n))
    m.reset_parameters(torch.Generator().manual_seed(seed))
    return m


def n_coef(m: torch.nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def run_epochs(m: torch.nn.Module, opt, x: torch.Tensor, y: torch.Tensor,
               epochs: int) -> None:
    """Ровно `epochs` шагов обучения по протоколу `training.train_model`."""
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        loss = ((m(x).squeeze(-1) - y) ** 2).mean()
        loss.backward()
        opt.step()


def summarize(vals: Sequence[float]) -> Dict[str, float]:
    """Медиана, IQR, среднее, СКО и стандартная ошибка среднего."""
    v = [float(t) for t in vals]
    med, iqr = median_iqr(v)
    sd = statistics.stdev(v) if len(v) > 1 else float("nan")
    return dict(median=med, iqr=iqr, mean=statistics.fmean(v), sd=sd,
                se=sd / math.sqrt(len(v)) if len(v) > 1 else float("nan"),
                lo=min(v), hi=max(v), n=len(v))


def sign_test(vals: Sequence[float]) -> Dict[str, float]:
    """Знаковый критерий: доля положительных значений и двустороннее p.

    Применяется к ПАРНОЙ разности eta_G - eta_ctrl в одних и тех же репликах.
    В отличие от сравнения среднего с 3SE не опирается на оценку дисперсии и на
    нормальность, поэтому вердикт устойчив между прогонами: при эффекте
    порядка СКО шума контроля порог 3SE даёт переворот вердикта.
    """
    v = [float(t) for t in vals]
    n = len(v)
    pos = sum(1 for t in v if t > 0)
    obs = abs(pos - n / 2)
    p = sum(math.comb(n, i) for i in range(n + 1)
            if abs(i - n / 2) >= obs - 1e-12) / 2.0 ** n
    return dict(pos=pos, n=n, p=p)


# ==========================================================================
#  M1 — время одной эпохи обучения
# ==========================================================================

def m1_replicate(n: int, x: torch.Tensor, y: torch.Tensor, rep: int
                 ) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Одна независимая реплика замера времени эпохи.

    Модели и оптимизаторы создаются ЗАНОВО: иначе реплики делили бы прогретые
    кэши и состояние Adam и не были бы независимыми. Возвращает время эпохи
    (секунды) и отдельно время эпохи на прогреве — второе нужно, чтобы
    утверждение «прогрев отброшен» было проверяемым, а не декларативным.

    Порядок обхода ЦИКЛИЧЕСКИ СДВИГАЕТСЯ по номеру реплики, поэтому каждая
    параметризация одинаково часто оказывается на каждой позиции. Без этого
    первая в порядке параметризация систематически впитывала бы разовые
    издержки первого вызова, и сравнение измеряло бы порядок, а не базис.
    """
    order = FAMILIES[rep % len(FAMILIES):] + FAMILIES[:rep % len(FAMILIES)]
    models = {f: make_model(f, n) for f in order}
    opts = {f: torch.optim.Adam(models[f].parameters(), lr=1e-2)
            for f in order}

    warm: Dict[str, float] = {}
    for f in order:
        t0 = time.perf_counter()
        run_epochs(models[f], opts[f], x, y, WARMUP_EPOCHS)
        warm[f] = (time.perf_counter() - t0) / WARMUP_EPOCHS

    per: Dict[str, float] = {}
    for f in order:
        t0 = time.perf_counter()
        run_epochs(models[f], opts[f], x, y, EPOCH_BLOCK)
        per[f] = (time.perf_counter() - t0) / EPOCH_BLOCK
    return per, warm


def m1(x: torch.Tensor, y: torch.Tensor) -> List[dict]:
    print("=" * 78)
    print("M1 — время одной эпохи обучения")
    print("=" * 78)
    print(f"{R_REPLICATES} реплик x {EPOCH_BLOCK} эпох в блоке, "
          f"прогрев {WARMUP_EPOCHS} эпох отбрасывается.")
    print("eta_G = (t_G - t_B) / t_B в каждой реплике; разброс — ПО РЕПЛИКАМ.")
    print("Порядок обхода циклически сдвигается по репликам (анти-позиционный "
          "контроль).")
    print("Контроль B_ctrl: истинное eta = 0, наблюдаемое есть разрешающая "
          "способность.\n")

    cells: List[dict] = []
    for n in N_VALUES:
        reps = [m1_replicate(n, x, y, r) for r in range(R_REPLICATES)]
        per = [r[0] for r in reps]
        warm = [r[1] for r in reps]

        sd_ctrl = statistics.stdev([(p["B_ctrl"] - p["B"]) / p["B"]
                                    for p in per])
        t_stats = {f: summarize([p[f] for p in per]) for f in FAMILIES}
        w_stats = {f: summarize([w[f] for w in warm]) for f in FAMILIES}
        eta = {f: summarize([(p[f] - p["B"]) / p["B"] for p in per])
               for f in FAMILIES if f != "B"}
        # Отличие эффекта от контроля в тех же репликах: парная разность
        # устраняет общую для реплики составляющую шума.
        vs_ctrl = {f: summarize([((p[f] - p["B"]) / p["B"])
                                 - ((p["B_ctrl"] - p["B"]) / p["B"])
                                 for p in per])
                   for f in ("T", "H", "cheb")}

        coefs = {f: n_coef(make_model(f, n)) for f in FAMILIES}
        cells.append(dict(n=n, t=t_stats, warm=w_stats, eta=eta,
                          vs_ctrl=vs_ctrl, n_coef=coefs,
                          raw=[{f: p[f] for f in FAMILIES} for p in per]))

        print("-" * 78)
        print(f"n = {n}   (коэффициентов на ребро: "
              + ", ".join(f"{f}={coefs[f]}" for f in FAMILIES) + ")")
        print("-" * 78)
        print(f"{'параметризация':>16} | {'t эпохи, мс':>22} | "
              f"{'eta':>21} | прогрев/блок")
        for f in FAMILIES:
            s = t_stats[f]
            e = (f"{eta[f]['median']:+.4f} (SE {eta[f]['se']:.4f})"
                 if f != "B" else "       — (база)      ")
            print(f"{f:>16} | {1e3*s['median']:8.4f} "
                  f"(IQR {1e3*s['iqr']:.4f}) | {e:>21} | "
                  f"{w_stats[f]['median']/s['median']:.2f}x")
        print()
        for f in ("T", "H", "cheb"):
            d = vs_ctrl[f]
            s = sign_test([((p[f] - p["B"]) / p["B"])
                           - ((p["B_ctrl"] - p["B"]) / p["B"]) for p in per])
            cells[-1].setdefault("sign", {})[f] = s
            print(f"  {f:>6} против контроля: разность eta = "
                  f"{d['median']:+.4f} (IQR {d['iqr']:.4f}); "
                  f"знаковый критерий {s['pos']}/{s['n']}, "
                  f"p = {s['p']:.2e}; эффект/СКО_контроля = "
                  f"{abs(eta[f]['mean'])/sd_ctrl:.2f}")
        print("  (вердикт о знаке — по знаковому критерию; поклеточное сравнение")
        print("   среднего с 3SE не используется: оно неустойчиво между прогонами)")
        print()
    return cells


# ==========================================================================
#  M2 — время и число эпох до достижения допуска
# ==========================================================================

def m2_run(family: str, n: int, data, seed: int = 1) -> dict:
    """Обучение до исчерпания бюджета с регистрацией прохождения допусков.

    Допуск считается достигнутым на первой проверке, где RMSE на НЕЗАВИСИМОЙ
    тестовой выборке впервые оказывается не больше eps. Время проверок ИЗ ЗАМЕРА
    ИСКЛЮЧАЕТСЯ: оно есть служебная стоимость наблюдения, а не обучения,
    и в практическом режиме её не платят на каждой эпохе.
    """
    x_tr, y_tr, x_te, y_te = data
    m = make_model(family, n, seed=seed)
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)

    hit: Dict[str, Optional[dict]] = {f"{e:g}": None for e in EPS_LEVELS}
    best = float("inf")
    elapsed = 0.0
    ep = 0
    while ep < MAX_EPOCHS:
        t0 = time.perf_counter()
        run_epochs(m, opt, x_tr, y_tr, CHECK_EVERY)
        elapsed += time.perf_counter() - t0
        ep += CHECK_EVERY

        with torch.no_grad():
            rmse = float(torch.sqrt(((m(x_te).squeeze(-1) - y_te) ** 2).mean()))
        best = min(best, rmse)
        for e in EPS_LEVELS:
            k = f"{e:g}"
            if hit[k] is None and rmse <= e:
                hit[k] = dict(epochs=ep, seconds=elapsed, rmse=rmse)
        if all(v is not None for v in hit.values()):
            break

    return dict(family=family, n=n, best_rmse=best, epochs_run=ep,
                seconds_run=elapsed, hit=hit, n_coef=n_coef(m))


def ceiling_e0(family: str, n: int, t) -> float:
    """Approximation ceiling: direct LSQ error of the edge basis at this n."""
    f_edge = lambda u, _t=t: _t(((u + 1.0) * 0.5).unsqueeze(-1))   # noqa: E731
    if family == "cheb":
        from common_e810 import design_of, lsq_ceiling
        des, nb, ok = design_of("chebyshev", n)
        return float(lsq_ceiling(des, f_edge, "chebyshev", n, nb, ok=ok).rmse)
    return float(lsq_fit_edge(basis_cfg(family, n), f_edge).rmse)


def m2(targets: Dict[str, str]) -> List[dict]:
    print("=" * 78)
    print("M2 — время и число эпох до достижения допуска")
    print("=" * 78)
    print(f"n = {N_TOL}, бюджет {MAX_EPOCHS} эпох, проверка каждые "
          f"{CHECK_EVERY} эпох, уровни допуска — те же, что в tab:e2-nodes.")
    print("«—» в строке: допуск не достигнут; если допуск ниже потолка E0 "
          "при данном n, он НЕДОСТИЖИМ при данном n (D-14-2).\n")

    out: List[dict] = []
    for tname, tlabel in targets.items():
        t = normalize_target(get_target(tname))
        cfg = TrainConfig(dtype=DT, log_every=0)
        data = make_dataset(t, cfg)
        print("-" * 78)
        print(f"цель {tlabel}   ({t.formula})")
        print("-" * 78)
        print(f"{'параметризация':>16} | {'1e-3':>18} | {'1e-5':>18} | "
              f"{'1e-7':>18} | лучшая RMSE")
        for f in FAMILIES:
            r = m2_run(f, N_TOL, data)
            r["target"] = tname
            # D-14-2: approximation ceiling E0 at the same n (direct LSQ, no
            # optimisation).  A tolerance below E0 is unreachable at this n,
            # whatever the training budget.
            r["ceiling_e0"] = ceiling_e0(f, N_TOL, t)
            r["best_over_ceiling"] = r["best_rmse"] / r["ceiling_e0"]
            r["unreachable_at_n"] = {f"{e:g}": (r["hit"][f"{e:g}"] is None
                                                and e < r["ceiling_e0"])
                                     for e in EPS_LEVELS}
            out.append(r)
            cols = []
            for e in EPS_LEVELS:
                v = r["hit"][f"{e:g}"]
                cols.append(f"{v['seconds']:7.2f} с/{v['epochs']:>6d}"
                            if v else f"{'—':>15}")
            print(f"{f:>16} | " + " | ".join(f"{c:>18}" for c in cols)
                  + f" | {r['best_rmse']:.3e}  (E0 {r['ceiling_e0']:.3e}, "
                  f"best/E0 {r['best_over_ceiling']:.3f})")
        print()
    return out


# ==========================================================================
#  M3 — время построения базиса (однократная стоимость)
# ==========================================================================

def m3() -> List[dict]:
    print("=" * 78)
    print("M3 — время построения базиса (однократная стоимость)")
    print("=" * 78)
    print(f"{BUILD_REPEATS} повторов; измеряется конструирование объекта базиса,")
    print("включая решение аппроксимационных соотношений и нормировку цепочки.\n")

    out: List[dict] = []
    for n in N_VALUES:
        row = {"n": n}
        for f in ("B", "T", "H", "B_ctrl"):
            cfg = basis_cfg(f, n)
            for _ in range(3):
                MinimalSplineBasis(cfg)
            ts = []
            for _ in range(BUILD_REPEATS):
                t0 = time.perf_counter()
                MinimalSplineBasis(cfg)
                ts.append(time.perf_counter() - t0)
            row[f] = summarize(ts)
        out.append(row)

        print(f"n = {n}")
        for f in ("B", "T", "H", "B_ctrl"):
            s = row[f]
            rel = (s["median"] - row["B"]["median"]) / row["B"]["median"]
            tail = "— (база)" if f == "B" else f"{rel:+.4f}"
            print(f"{f:>16} | {1e3*s['median']:8.4f} мс "
                  f"(IQR {1e3*s['iqr']:.4f}) | относительно B: {tail}")
        print()
    return out


def main() -> None:
    torch.manual_seed(20240101)
    with Tee(os.path.join(RAW, "E14-timing.txt")):
        print("=" * 78)
        print("E14 — ВРЕМЯ ОБУЧЕНИЯ: ось (iii) результата 5")
        print("=" * 78)
        print(json.dumps(machine_info(), ensure_ascii=False, indent=2))
        print()

        t = normalize_target(get_target("harm1d"))
        cfg = TrainConfig(dtype=DT, log_every=0)
        x_tr, y_tr, _, _ = make_dataset(t, cfg)

        with runtime_checks(False):
            cells_m1 = m1(x_tr, y_tr)
            rows_m2 = m2({"harm1d": "$\\sin 8x$ (согласована с T)",
                          "poly1d": "$1+u/2-4u^2/5$ (согласована с B)"})
            rows_m3 = m3()

        out = dict(machine=machine_info(),
                   config=dict(replicates=R_REPLICATES,
                               epoch_block=EPOCH_BLOCK,
                               warmup_epochs=WARMUP_EPOCHS,
                               n_values=list(N_VALUES), n_tol=N_TOL,
                               eps_levels=list(EPS_LEVELS),
                               max_epochs=MAX_EPOCHS,
                               check_every=CHECK_EVERY,
                               build_repeats=BUILD_REPEATS,
                               optimizer="adam", lr=1e-2, dtype="float64"),
                   m1=cells_m1, m2=rows_m2, m3=rows_m3)
        with open(os.path.join(RAW, "E14-timing.json"), "w",
                  encoding="utf-8") as fh:
            json.dump(out, fh, ensure_ascii=False, indent=1)
        print("Записано: raw/E14-timing.json, raw/E14-timing.txt")


if __name__ == "__main__":
    main()
