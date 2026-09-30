#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E10 -- разбор аномалии `add2d_harm`.

Замечание рецензента: «Для add2d_harm потолок даёт выигрыш 1.65e10, а после
обучения -- только 3.47e4... Для add4d_harm, наоборот, 1.17e10 против
8.21e9... Почему более простая 2D-задача настолько сильнее недобирает
потенциал базиса, чем 4D? Если ответ -- stochastic optimization, значит фраза
"эффект имеет аппроксимационную природу" требует аккуратной квалификации в
multidimensional setting.»

Проверяемые гипотезы (различаются по построению):
  H1 -- недостаточный бюджет оптимизации (варьируем эпохи);
  H2 -- число параметров (в 4D их вдвое больше; добавляем d=3 и 2D с
        удвоенной шириной);
  H3 -- АМПЛИТУДНЫЙ АРТЕФАКТ НОРМИРОВКИ: ||f||_inf суммы растёт с d, поэтому
        после деления амплитуда КАЖДОЙ компоненты падает; в 2D компонента
        крупнее, в 4D мельче;
  H4 -- разброс по seed (в раунде 1 было 3 seed).

Запуск: python experiments/scripts/run_e10_anomaly.py
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(__file__))
from common_e810 import A, B, EPS_FLOOR, fmt, log, log_open, safe_ratio  # noqa: E402

_SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "src"))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
from minimal_spline_basis import BasisConfig, MinimalSplineBasis        # noqa: E402
from kan_model import MinimalSplineKAN                                  # noqa: E402
from training import TrainConfig, make_dataset                          # noqa: E402

RAW = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "raw"))
os.makedirs(RAW, exist_ok=True)
OUT_TXT = os.path.join(RAW, "E10-anomaly.txt")
OUT_JSON = os.path.join(RAW, "E10-anomaly.json")
if os.path.exists(OUT_TXT):
    os.remove(OUT_TXT)

GAMMA_X = 8.0          # частота по x, как в src/targets.py
GAMMA_B = GAMMA_X / 2  # согласованная частота по u
N = 10
results = {}


# ==========================================================================
#  Цели: аддитивная гармоническая размерности d, с контролем нормировки
# ==========================================================================

class AddHarm:
    """f(x) = sum_p trig(GAMMA_X * x_p), нормировка -- ключевой фактор H3.

    norm='sup'  : делим на ||f||_inf СУММЫ  (как в раунде 1, проектное решение);
    norm='comp' : делим на амплитуду ОДНОЙ КОМПОНЕНТЫ (=1), то есть
                  оставляем компоненты одинаковыми при всех d.
    """

    structure = "additive"

    def __init__(self, d: int, norm: str = "sup", n_probe: int = 60000,
                 seed: int = 777):
        self.d, self.norm = int(d), norm
        self.name = f"add{d}d_harm[{norm}]"
        gen = torch.Generator().manual_seed(seed)
        x = torch.rand(n_probe, d, generator=gen)
        self.scale = 1.0 if norm == "comp" else float(self._raw(x).abs().max())

    def _raw(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(x.shape[:-1], dtype=x.dtype)
        for p in range(self.d):
            fn = torch.sin if p % 2 == 0 else torch.cos
            out = out + fn(GAMMA_X * x[..., p])
        return out

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self._raw(x) / self.scale

    def component_amplitude(self) -> float:
        """Амплитуда ОДНОЙ компоненты после нормировки (величина для H3)."""
        return 1.0 / self.scale


def ceiling_L1(target, cfg: BasisConfig, n_fit: int = 20000,
               n_eval: int = 40000) -> float:
    """Потолок однослойной KAN [d,1] прямым НК (оптимизация исключена)."""
    bas = MinimalSplineBasis(cfg)
    d = target.d
    with torch.no_grad():
        g1 = torch.Generator().manual_seed(4041)
        g2 = torch.Generator().manual_seed(9091)
        xf = 2.0 * torch.rand(n_fit, d, generator=g1) - 1.0
        xe = 2.0 * torch.rand(n_eval, d, generator=g2) - 1.0
        Mf = torch.cat([bas.basis(xf[:, p]) for p in range(d)], dim=-1)
        yf = target((xf + 1.0) / 2.0)
        c = torch.linalg.lstsq(Mf, yf.unsqueeze(-1), driver="gelsd").solution.squeeze(-1)
        Me = torch.cat([bas.basis(xe[:, p]) for p in range(d)], dim=-1)
        r = (Me @ c) - target((xe + 1.0) / 2.0)
        return float(torch.sqrt((r ** 2).mean()))


def train_best(target, cfg: BasisConfig, epochs: int, seed: int,
               width: int = 1, lr: float = 1e-2) -> dict:
    """Обучение с устойчивой метрикой (лучшая достигнутая ошибка)."""
    tcfg = TrainConfig(epochs=epochs, lr=lr, n_train=1000, n_test=2000)
    x_tr, y_tr, x_te, y_te = make_dataset(target, tcfg)
    widths = [target.d, 1] if width == 1 else [target.d, width, 1]
    model = MinimalSplineKAN(widths, cfg, use_base=False, sigma_c=0.1)
    gen = torch.Generator().manual_seed(seed)
    model.reset_parameters(gen)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best, t0 = float("inf"), time.perf_counter()
    for ep in range(epochs):
        opt.zero_grad(set_to_none=True)
        ((model(x_tr).squeeze(-1) - y_tr) ** 2).mean().backward()
        opt.step()
        if ep % 25 == 0 or ep == epochs - 1:
            with torch.no_grad():
                r = model(x_te).squeeze(-1) - y_te
                best = min(best, float(torch.sqrt((r ** 2).mean())))
    return {"rmse": best, "seconds": time.perf_counter() - t0,
            "n_params": sum(p.numel() for p in model.parameters() if p.requires_grad)}


CFG_T = BasisConfig("T", N, a=A, b=B, gamma=GAMMA_B)
CFG_B = BasisConfig("B", N, a=A, b=B)

log_open(OUT_TXT, "E10 -- РАЗБОР АНОМАЛИИ add2d_harm")
log("Раунд 1: add2d_harm -- потолок 1.84e-15, обучение 4.74e-08 (7 порядков);")
log("add4d_harm -- потолок 1.26e-15, обучение 1.49e-13 (2 порядка).")
log("Вопрос рецензента: почему более простая 2D-задача недобирает сильнее.")
log()

# --- 0. воспроизведение + амплитуда компоненты (ключ к H3) ---------------
log("-" * 92)
log("ЧАСТЬ 0. Воспроизведение и амплитуда компоненты после нормировки (H3)")
log("-" * 92)
log(f"{'d':>3}{'||f||_inf суммы':>18}{'ампл. компоненты':>19}"
    f"{'потолок T':>13}{'обучение T':>13}{'E1/E0':>11}")
rep = []
for d in (1, 2, 3, 4):
    tgt = AddHarm(d, "sup")
    e0 = ceiling_L1(tgt, CFG_T)
    e1 = train_best(tgt, CFG_T, 2000, 101)["rmse"]
    amp = tgt.component_amplitude()
    rep.append({"d": d, "scale": tgt.scale, "comp_amp": amp,
                "e0": e0, "e1": e1, "ratio": safe_ratio(e1, e0)})
    log(f"{d:>3}{tgt.scale:>18.4f}{amp:>19.4f}{e0:>13.2e}{e1:>13.2e}"
        f"{fmt(safe_ratio(e1, e0), 11)}")
results["part0_reproduce"] = rep
log()
log("  Амплитуда ОДНОЙ компоненты после деления на ||f||_inf суммы падает с")
log("  ростом d. Если разрыв следует за нею, объяснение -- H3, а не размерность.")
log()

# --- 1. H3: равная амплитуда КОМПОНЕНТЫ ----------------------------------
log("-" * 92)
log("ЧАСТЬ 1 (H3). Тот же тест при РАВНОЙ амплитуде компоненты (norm='comp')")
log("-" * 92)
log(f"{'d':>3}{'норм.':>8}{'ампл. комп.':>14}{'потолок':>12}{'обучение':>12}"
    f"{'E1/E0':>11}")
h3 = []
for d in (2, 3, 4):
    for norm in ("sup", "comp"):
        tgt = AddHarm(d, norm)
        e0 = ceiling_L1(tgt, CFG_T)
        vals = [train_best(tgt, CFG_T, 2000, s)["rmse"] for s in (101, 102, 103)]
        e1 = sorted(vals)[1]
        h3.append({"d": d, "norm": norm, "comp_amp": tgt.component_amplitude(),
                   "e0": e0, "e1": e1, "ratio": safe_ratio(e1, e0),
                   "e1_all": vals})
        log(f"{d:>3}{norm:>8}{tgt.component_amplitude():>14.4f}{e0:>12.2e}"
            f"{e1:>12.2e}{fmt(safe_ratio(e1, e0), 11)}")
results["part1_H3"] = h3
log()
log("  Если при norm='comp' отношение E1/E0 перестаёт зависеть от d, гипотеза")
log("  H3 подтверждена: аномалия -- следствие нормировки суммы, а не 2D.")
log()

# --- 2. H1: бюджет оптимизации -------------------------------------------
log("-" * 92)
log("ЧАСТЬ 2 (H1). Бюджет оптимизации")
log("-" * 92)
log(f"{'d':>3}{'эпох':>7}{'потолок':>12}{'обучение (мед.)':>18}{'E1/E0':>11}")
h1 = []
for d in (2, 4):
    tgt = AddHarm(d, "sup")
    e0 = ceiling_L1(tgt, CFG_T)
    for ep in (500, 1000, 2000, 4000, 8000):
        vals = [train_best(tgt, CFG_T, ep, s)["rmse"] for s in (101, 102, 103)]
        e1 = sorted(vals)[1]
        h1.append({"d": d, "epochs": ep, "e0": e0, "e1": e1,
                   "ratio": safe_ratio(e1, e0)})
        log(f"{d:>3}{ep:>7}{e0:>12.2e}{e1:>18.2e}{fmt(safe_ratio(e1, e0), 11)}")
    log()
results["part2_H1"] = h1
log("  Замечание: при большом числе эпох вступает в силу известное")
log("  ограничение протокола (Adam уходит от достигнутого минимума), поэтому")
log("  метрика -- ЛУЧШАЯ достигнутая ошибка, а не конечная.")
log()

# --- 3. H2: число параметров и ширина ------------------------------------
log("-" * 92)
log("ЧАСТЬ 3 (H2). Число параметров: d=3 и 2D с увеличенной шириной")
log("-" * 92)
log(f"{'конфигурация':<26}{'пар.':>7}{'потолок':>12}{'обучение':>12}{'E1/E0':>11}")
h2 = []
for d in (2, 3, 4):
    tgt = AddHarm(d, "sup")
    e0 = ceiling_L1(tgt, CFG_T)
    r = train_best(tgt, CFG_T, 2000, 101)
    h2.append({"cfg": f"[{d},1]", "d": d, "width": 1, "n_params": r["n_params"],
               "e0": e0, "e1": r["rmse"], "ratio": safe_ratio(r["rmse"], e0)})
    log(f"{f'[{d},1] d={d}':<26}{r['n_params']:>7}{e0:>12.2e}{r['rmse']:>12.2e}"
        f"{fmt(safe_ratio(r['rmse'], e0), 11)}")
tgt2 = AddHarm(2, "sup")
e0_2 = ceiling_L1(tgt2, CFG_T)
for w in (2, 4):
    r = train_best(tgt2, CFG_T, 2000, 101, width=w)
    h2.append({"cfg": f"[2,{w},1]", "d": 2, "width": w,
               "n_params": r["n_params"], "e0": e0_2, "e1": r["rmse"],
               "ratio": safe_ratio(r["rmse"], e0_2)})
    log(f"{f'[2,{w},1] шир.={w}':<26}{r['n_params']:>7}{e0_2:>12.2e}"
        f"{r['rmse']:>12.2e}{fmt(safe_ratio(r['rmse'], e0_2), 11)}")
results["part3_H2"] = h2
log()
log("  ВАЖНО: конфигурации [2,w,1] имеют L=2, поэтому потолок однослойной")
log("  архитектуры для них -- лишь ориентир, а не потолок задачи.")
log()

# --- 4. H4: разброс по seed ----------------------------------------------
log("-" * 92)
log("ЧАСТЬ 4 (H4). Разброс по seed (7 запусков)")
log("-" * 92)
log(f"{'d':>3}{'потолок':>12}{'мин':>12}{'медиана':>12}{'макс':>12}"
    f"{'макс/мин':>11}")
h4 = []
for d in (2, 4):
    tgt = AddHarm(d, "sup")
    e0 = ceiling_L1(tgt, CFG_T)
    vals = sorted(train_best(tgt, CFG_T, 2000, s)["rmse"]
                  for s in (101, 102, 103, 104, 105, 106, 107))
    h4.append({"d": d, "e0": e0, "min": vals[0], "median": vals[3],
               "max": vals[-1], "spread": vals[-1] / vals[0], "all": vals})
    log(f"{d:>3}{e0:>12.2e}{vals[0]:>12.2e}{vals[3]:>12.2e}{vals[-1]:>12.2e}"
        f"{vals[-1]/vals[0]:>11.1f}")
results["part4_H4"] = h4
log()

# --- 5. базлайн: сохраняется ли выигрыш ----------------------------------
log("-" * 92)
log("ЧАСТЬ 5. Выигрыш над полиномиальным базлайном (обе абсолютные величины)")
log("-" * 92)
log(f"{'d':>3}{'норм.':>8}{'E(B) обуч.':>13}{'E(T) обуч.':>13}"
    f"{'B/T':>11}{'E0(B)':>12}{'E0(T)':>12}{'B/T (потолки)':>15}")
p5 = []
for d in (2, 4):
    for norm in ("sup", "comp"):
        tgt = AddHarm(d, norm)
        e0b, e0t = ceiling_L1(tgt, CFG_B), ceiling_L1(tgt, CFG_T)
        e1b = sorted(train_best(tgt, CFG_B, 2000, s)["rmse"] for s in (101, 102, 103))[1]
        e1t = sorted(train_best(tgt, CFG_T, 2000, s)["rmse"] for s in (101, 102, 103))[1]
        p5.append({"d": d, "norm": norm, "e1_B": e1b, "e1_T": e1t,
                   "gain_trained": safe_ratio(e1b, e1t), "e0_B": e0b,
                   "e0_T": e0t, "gain_ceiling": safe_ratio(e0b, e0t)})
        log(f"{d:>3}{norm:>8}{e1b:>13.2e}{e1t:>13.2e}"
            f"{fmt(safe_ratio(e1b, e1t), 11)}{e0b:>12.2e}{e0t:>12.2e}"
            f"{fmt(safe_ratio(e0b, e0t), 15)}")
results["part5_gain"] = p5
log()
log("  '—' в колонке отношения означает, что знаменатель ниже машинного пола")
log("  и отношение по правилу протокола (A10) не вычисляется. Именно поэтому")
log("  приводятся ДВЕ абсолютные величины: это исправляет противоречие,")
log("  указанное рецензентом (таблица 4 раунда 1 считала отношение при 1e-15).")
log()

with open(OUT_JSON, "w", encoding="utf-8") as fh:
    json.dump(results, fh, ensure_ascii=False, indent=1)
log(f"JSON: {OUT_JSON}")
log("Готово. E10.")
