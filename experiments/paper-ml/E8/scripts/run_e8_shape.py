#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E8 -- оценка параметра формы из данных.

Отвечает на замечание рецензента: «откуда пользователь знает gamma или
kappa? ... является ли это реально применимым inductive bias или просто
oracle experiment».

Части:
  1. (Q1) двухэтапная оценка: скан по gamma*h, коэффициенты прямым НК,
     выбор -- по ВАЛИДАЦИОННОЙ выборке (тест не используется);
  2. (Q2) совместная градиентная оптимизация (обучаемый параметр формы);
  3. критерий практичности: попадает ли оценка в окно допуска раунда 1;
  4. цена оценки против выигрыша;
  5. режимы отказа: цели без истинного параметра.

Запуск: python experiments/paper-ml/E8/scripts/run_e8_shape.py
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "common"))  # experiments/paper-ml/common
from common_e810 import (A, B, EPS_FLOOR, design_of, fit_val_error, fmt,  # noqa: E402
                         log, log_open, lsq_ceiling, make_target,
                         predicted_gain, safe_ratio, split_fit_val,
                         tolerance_window)

from minimal_kan.core.minimal_spline_basis import BasisConfig                              # noqa: E402
from minimal_kan.core.shape_estimation import (ShapeRange, TrainableShapeKAN,              # noqa: E402
                             verify_gradient_path)
from minimal_kan.core.training import TrainConfig, make_dataset                            # noqa: E402

RAW = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "raw"))
os.makedirs(RAW, exist_ok=True)
OUT_TXT = os.path.join(RAW, "E8-shape.txt")
OUT_JSON = os.path.join(RAW, "E8-shape.json")
if os.path.exists(OUT_TXT):
    os.remove(OUT_TXT)

RNG = ShapeRange()
SEEDS = [11, 12, 13, 14, 15]
results = {}


# ==========================================================================
def two_stage(target, family: str, n: int, n_scan: int = 40,
              refine: int = 2, seed: int = 20240201):
    """(Q1) Оценка параметра формы по валидационной ошибке. Ответ не используется."""
    h = (B - A) / n
    u_f, y_f, u_v, y_v, u_t, y_t = split_fit_val(target, seed=seed)
    scan, rejected, n_evals = [], [], 0

    def probe(vals):
        nonlocal n_evals
        for v in vals:
            if not (RNG.lo <= v <= RNG.hi):
                continue
            phys = v / h
            kw = ({"family": "T", "gamma": phys} if family == "T"
                  else {"family": "H", "p": phys, "q": phys})
            try:
                design, nb, ok = design_of("spline", n, **kw)
            except ValueError:
                rejected.append(v)
                continue
            if not ok:
                rejected.append(v)
                continue
            e_val, e_te = fit_val_error(design, u_f, y_f, u_v, y_v, u_t, y_t)
            scan.append((v, e_val, e_te))
            n_evals += 1

    grid = torch.logspace(math.log10(RNG.lo), math.log10(RNG.hi), n_scan).tolist()
    probe(grid)
    for _ in range(refine):
        scan.sort(key=lambda p: p[1])
        v0 = scan[0][0]
        span = max(0.25 * v0, 1e-3)
        probe(torch.linspace(max(RNG.lo, v0 - span),
                             min(RNG.hi, v0 + span), 9).tolist())
    scan.sort(key=lambda p: p[1])
    v_best, e_val, e_te = scan[0]
    return {"value": v_best, "physical": v_best / h, "e_val": e_val,
            "e_test": e_te, "n_evals": n_evals, "n_rejected": len(rejected),
            "scan": sorted(scan, key=lambda p: p[0])}


def joint_optimize(target, family: str, n: int, start_gh: float,
                   seed: int, epochs: int = 3000, lr: float = 1e-2):
    """(Q2) Совместная оптимизация коэффициентов и параметра формы."""
    h = (B - A) / n
    phys0 = start_gh / h
    kw = ({"gamma": phys0} if family == "T" else {"p": phys0, "q": phys0})
    cfg = BasisConfig(family, n, a=A, b=B, **kw)

    class _T:                       # обёртка цели под интерфейс make_dataset
        d, name, structure = 1, "e8", "harmonic"
        def __call__(self, x):      # x в [0,1]^1 -> u в [-1,1]
            return target(2.0 * x[..., 0] - 1.0)

    tcfg = TrainConfig(epochs=epochs, lr=lr, n_train=1000, n_test=2000)
    x_tr, y_tr, x_te, y_te = make_dataset(_T(), tcfg)
    model = TrainableShapeKAN([1, 1], cfg, RNG, use_base=False)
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
    gh, phys = model.shape_value()
    return {"start_gh": start_gh, "final_gh": gh, "physical": phys,
            "rmse": best, "seconds": time.perf_counter() - t0,
            "edge": model.gen.bounded.edge_proximity(),
            "n_params": model.n_trainable()}


# ==========================================================================
log_open(OUT_TXT, "E8 -- ОЦЕНКА ПАРАМЕТРА ФОРМЫ ИЗ ДАННЫХ")
log("Замечание рецензента: применимый inductive bias или oracle experiment?")
log("Все цели нормированы на ||f||_inf = 1 (D-S14). Выбор параметра -- по")
log("ВАЛИДАЦИОННОЙ выборке; тестовые данные в выборе не участвуют.")
log()

# --- 0. целостность пути градиента ---------------------------------------
log("-" * 78)
log("ЧАСТЬ 0. Целостность пути градиента по параметру формы (проверка D-4')")
log("-" * 78)
grad_checks = {}
for fam, kw in (("T", {"gamma": 4.0}), ("H", {"p": 3.0, "q": 3.0})):
    cfg = BasisConfig(fam, 20, a=A, b=B, **kw)
    r = verify_gradient_path(cfg, RNG)
    grad_checks[fam] = r
    log(f"  {fam}: grad={r['grad']:+.6e}  ЦР={r['fd']:+.6e}  "
        f"отн={r['rel_err']:.2e}  кэш_в_графе={bool(r['cache_in_graph'])}  "
        f"passes={bool(r['passes'])}")
results["grad_path"] = grad_checks
log()

# --- 1. (Q1) двухэтапная оценка ------------------------------------------
log("-" * 78)
log("ЧАСТЬ 1 (Q1). Двухэтапная оценка: извлекается ли параметр из данных?")
log("-" * 78)
log(f"{'цель':<16}{'сем':>4}{'n':>4}{'истина':>9}{'оценка':>10}"
    f"{'откл,%':>9}{'e_test':>11}{'оценок':>8}{'прогноз по окну'}")
q1 = []
cases = ([("sin", g, "T") for g in (2.0, 3.0, 4.0, 5.0, 6.0)]
         + [("trig_full", 4.0, "T")]
         + [("sinh", k, "H") for k in (1.5, 2.0, 3.0)]
         + [("hyp_full", 3.0, "H")])
for kind, sh, fam in cases:
    tgt = make_target(kind, sh)
    for n in (10, 20):
        for seed in SEEDS[:3]:
            r = two_stage(tgt, fam, n, seed=20240201 + seed)
            dev = abs(r["physical"] - sh) / sh
            row = {"target": tgt.name, "family": fam, "n": n, "seed": seed,
                   "true": sh, "est": r["physical"], "rel_dev": dev,
                   "e_val": r["e_val"], "e_test": r["e_test"],
                   "n_evals": r["n_evals"], "n_rejected": r["n_rejected"]}
            q1.append(row)
            if seed == SEEDS[0]:
                log(f"{tgt.name:<16}{fam:>4}{n:>4}{sh:>9.3f}{r['physical']:>10.4f}"
                    f"{100*dev:>9.2f}{r['e_test']:>11.2e}{r['n_evals']:>8}"
                    f"  {predicted_gain(dev)}")
results["q1_two_stage"] = q1
log()
devs = [r["rel_dev"] for r in q1]
log(f"  Отклонение оценки: медиана {sorted(devs)[len(devs)//2]*100:.2f}%, "
    f"макс {max(devs)*100:.2f}%, мин {min(devs)*100:.2f}%")
log(f"  Стоимость оценки: {sorted(r['n_evals'] for r in q1)[len(q1)//2]} решений НК (медиана)")
log()

# --- 2. (Q2) совместная оптимизация --------------------------------------
log("-" * 78)
log("ЧАСТЬ 2 (Q2). Совместная градиентная оптимизация (обучаемый параметр)")
log("-" * 78)
log(f"{'цель':<14}{'сем':>4}{'n':>4}{'истина':>8}{'старт gh':>10}"
    f"{'итог':>9}{'откл,%':>9}{'rmse':>11}{'край':>7}{'пар':>5}")
q2 = []
for kind, sh, fam in (("sin", 4.0, "T"), ("sin", 2.0, "T"), ("sin", 6.0, "T"),
                      ("trig_full", 4.0, "T"), ("sinh", 3.0, "H"),
                      ("sinh", 1.5, "H")):
    tgt = make_target(kind, sh)
    for n in (10, 20):
        for start in (0.3, 0.8, 1.5, 2.5):
            for seed in SEEDS[:3]:
                r = joint_optimize(tgt, fam, n, start, seed)
                dev = abs(r["physical"] - sh) / sh
                q2.append({"target": tgt.name, "family": fam, "n": n,
                           "seed": seed, "true": sh, **r, "rel_dev": dev})
                if seed == SEEDS[0] and n == 10:
                    log(f"{tgt.name:<14}{fam:>4}{n:>4}{sh:>8.2f}{start:>10.2f}"
                        f"{r['physical']:>9.4f}{100*dev:>9.2f}{r['rmse']:>11.2e}"
                        f"{r['edge']:>7.2f}{r['n_params']:>5}")
results["q2_joint"] = q2
log()
d2 = [r["rel_dev"] for r in q2]
ok2 = sum(1 for d in d2 if d < 0.05)
log(f"  Сошлось с отклонением <5%: {ok2}/{len(d2)} прогонов")
log(f"  Отклонение: медиана {sorted(d2)[len(d2)//2]*100:.2f}%, макс {max(d2)*100:.2f}%")
log()

# --- 3. практичность: попадает ли оценка в окно допуска -------------------
log("-" * 78)
log("ЧАСТЬ 3. Критерий практичности: сохраняется ли выигрыш при ОЦЕНЁННОМ параметре")
log("-" * 78)
log("Сравниваются три величины при одном n: базлайн B, базис при ОЦЕНЁННОМ")
log("параметре, базис при ИСТИННОМ параметре. Отношения не вычисляются, если")
log("знаменатель ниже машинного пола (A10) -- тогда печатается '—'.")
log()
log(f"{'цель':<14}{'n':>4}{'E(B)':>11}{'E(оценка)':>12}{'E(истина)':>12}"
    f"{'B/оценка':>11}{'потеря':>9}")
prac = []
for kind, sh, fam in (("sin", 4.0, "T"), ("sin", 2.0, "T"), ("sin", 6.0, "T"),
                      ("trig_full", 4.0, "T"), ("sinh", 3.0, "H"),
                      ("sinh", 1.5, "H")):
    tgt = make_target(kind, sh)
    for n in (10, 20):
        est = [r for r in q1 if r["target"] == tgt.name and r["n"] == n]
        if not est:
            continue
        g_hat = sorted(r["est"] for r in est)[len(est) // 2]
        db, _, okb = design_of("spline", n, family="B")
        e_b = lsq_ceiling(db, tgt, "B", n, n + 2, ok=okb).rmse
        out = {}
        for tag, phys in (("est", g_hat), ("true", sh)):
            kw = ({"family": "T", "gamma": phys} if fam == "T"
                  else {"family": "H", "p": phys, "q": phys})
            d, nb, ok = design_of("spline", n, **kw)
            out[tag] = lsq_ceiling(d, tgt, tag, n, nb, ok=ok).rmse
        ratio = safe_ratio(e_b, out["est"])
        loss = safe_ratio(out["est"], out["true"])
        prac.append({"target": tgt.name, "n": n, "gamma_hat": g_hat,
                     "e_baseline": e_b, "e_est": out["est"],
                     "e_true": out["true"], "gain_vs_baseline": ratio,
                     "loss_vs_oracle": loss})
        log(f"{tgt.name:<14}{n:>4}{e_b:>11.2e}{out['est']:>12.2e}"
            f"{out['true']:>12.2e}{fmt(ratio, 11)}{fmt(loss, 9)}")
results["practicality"] = prac
log()
log("  'B/оценка' -- выигрыш над базлайном при ОЦЕНЁННОМ параметре (то, что")
log("  доступно пользователю без априорного знания). 'потеря' -- во сколько")
log("  раз оценка хуже оракула; '—' означает, что оракул на машинном полу и")
log("  отношение по правилу протокола не вычисляется.")
log()

# --- 4. цена оценки -------------------------------------------------------
log("-" * 78)
log("ЧАСТЬ 4. Цена оценки против выигрыша")
log("-" * 78)
n_ev = sorted(r["n_evals"] for r in q1)[len(q1) // 2]
t0 = time.perf_counter()
d_b, _, _ = design_of("spline", 10, family="B")
tgt = make_target("sin", 4.0)
for _ in range(5):
    lsq_ceiling(d_b, tgt, "B", 10, 12)
t_one = (time.perf_counter() - t0) / 5
log(f"  Одно решение НК: {1e3*t_one:.2f} мс")
log(f"  Двухэтапная оценка: {n_ev} решений = {1e3*n_ev*t_one:.1f} мс "
    f"(медиана по прогонам части 1)")
log(f"  Совместная оптимизация: {sorted(r['seconds'] for r in q2)[len(q2)//2]:.2f} с "
    f"(медиана, 3000 эпох)")
log("  Для сравнения: обучение базлайна тем же протоколом -- та же величина,")
log("  поэтому накладные расходы оценки относятся к ней как n_evals : 1.")
results["cost"] = {"t_lsq_ms": 1e3 * t_one, "n_evals_median": n_ev,
                   "joint_seconds_median": sorted(r["seconds"] for r in q2)[len(q2) // 2]}
log()

# --- 5. режимы отказа -----------------------------------------------------
log("-" * 78)
log("ЧАСТЬ 5. Режимы отказа: цели БЕЗ истинного параметра формы")
log("-" * 78)
log(f"{'цель':<14}{'сем':>4}{'n':>4}{'оценка':>10}{'e_test':>11}"
    f"{'E(B)':>11}{'B/оценка':>11}{'край диапазона':>16}")
fail = []
for kind, fam in (("two_freq", "T"), ("mixed", "T"), ("runge", "T"),
                  ("mixed", "H"), ("runge", "H"), ("poly", "T")):
    tgt = make_target(kind, 4.0 if kind in ("two_freq",) else None)
    for n in (10, 20):
        try:
            r = two_stage(tgt, fam, n)
        except Exception as exc:               # отказ оценки -- тоже результат
            fail.append({"target": tgt.name, "family": fam, "n": n,
                         "est": None, "error": str(exc)[:80]})
            log(f"{tgt.name:<14}{fam:>4}{n:>4}{'ОТКАЗ':>10}  {str(exc)[:44]}")
            continue
        d_b, _, _ = design_of("spline", n, family="B")
        e_b = lsq_ceiling(d_b, tgt, "B", n, n + 2).rmse
        gh = r["value"]
        edge = "низ" if gh < 1.05 * RNG.lo else ("верх" if gh > 0.95 * RNG.hi else "внутри")
        fail.append({"target": tgt.name, "family": fam, "n": n,
                     "est": r["physical"], "gh": gh, "e_test": r["e_test"],
                     "e_baseline": e_b,
                     "gain": safe_ratio(e_b, r["e_test"]), "edge": edge})
        log(f"{tgt.name:<14}{fam:>4}{n:>4}{r['physical']:>10.4f}{r['e_test']:>11.2e}"
            f"{e_b:>11.2e}{fmt(safe_ratio(e_b, r['e_test']), 11)}{edge:>16}")
results["failure_modes"] = fail
log()
log("  'край диапазона' = низ/верх означает, что оптимум оценки лежит ВНЕ")
log("  рабочего диапазона и результат ограничен репараметризацией, а не")
log("  данными. Это обязательная диагностика: иначе ограничение выглядело бы")
log("  как содержательная оценка.")
log()

with open(OUT_JSON, "w", encoding="utf-8") as fh:
    json.dump(results, fh, ensure_ascii=False, indent=1)
log(f"JSON: {OUT_JSON}")
log("Готово. E8.")
