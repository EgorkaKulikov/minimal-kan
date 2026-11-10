#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Численный gate исправности конфигурации базиса.

Библиотечный код. Реализует ШАГ 0 docs/implementation-notes.md
и предположение A3 (docs/implementation-notes.md).

------------------------------------------------------------------------------
ПОЧЕМУ GATE ОБЯЗАТЕЛЕН
------------------------------------------------------------------------------
Канон гарантирует полноту цепочки A^N лишь «при достаточно малом h_X», БЕЗ
количественной границы. Поэтому полнота не постулируется, а ПРОВЕРЯЕТСЯ для
каждой конфигурации перед её включением в эксперимент (A3).

Последствие пропуска gate (A3, «Последствия нарушения»): почти вырожденная
конфигурация даёт большую ошибку, которая будет ошибочно интерпретирована как
«базис плох» — то есть способна ИСКАЗИТЬ ОСНОВНОЙ ВЫВОД РАБОТЫ.

------------------------------------------------------------------------------
W-5 (контракт): GATE НЕ ОПИРАЕТСЯ НА `den_min`
------------------------------------------------------------------------------
Критерий отбраковки — ПРЯМЫЕ ИНВАРИАНТЫ (разбиение единицы, носитель,
воспроизведение порождающей, C^1). Величина `den_min` может быть ~1e-23 при
полностью корректном базисе (H_{p,q}, p != q), поэтому порог по ней дал бы
ложную отбраковку рабочей конфигурации. `den_min`/`chain_min`/`gram_cond`
вычисляются и логируются ТОЛЬКО как диагностика.

------------------------------------------------------------------------------
проектное решение / D07-5: СИММЕТРИЧНОЕ ПРИМЕНЕНИЕ
------------------------------------------------------------------------------
Эксперт предметной области (docs/implementation-notes.md, D07-5) указал:
для family='B' полнота A^N выполняется на любой строго возрастающей сетке,
тогда как T/H могут быть отсеяны — сама асимметрия gate есть источник
систематического смещения сравнения.

Решение проектное решение: gate применяется ОДИНАКОВО ко всем семействам и
ЛОГИРУЕТСЯ, даже если для 'B' он всегда проходит. Отчёт по каждому запуску
обязан сообщать, сколько конфигураций отсеяно по каждому семейству.

ЗАПРЕТ (docs/implementation-notes.md): конфигурацию, не прошедшую gate, НЕЛЬЗЯ «чинить»
подстройкой s, регуляризацией знаменателя или добавлением eps. Она
исключается из эксперимента с фиксацией в отчёте.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch
from torch import Tensor

from minimal_kan.core.minimal_spline_basis import (ALPHA_DEN_REL_MIN, BasisConfig, MinimalSplineBasis,
                                                   make_generating)

__all__ = ["GateThresholds", "GateReport", "run_gate", "GateRejected", "gate_summary"]


class GateRejected(RuntimeError):
    """Конфигурация не прошла gate и не может использоваться в эксперименте."""


@dataclass(frozen=True)
class GateThresholds:
    """Пороги критериев отбраковки (docs/implementation-notes.md, шаг 0).

    Все значения — для float64 на [-1,1] (ограничение L-1 контракта).
    """
    pou: float = 1e-11        # Q1 / TP-1  разбиение единицы
    support: float = 1e-12    # Q2 / TP-2  носитель
    repro: float = 1e-11      # Q4 / TP-3  воспроизведение порождающей
    c1: float = 1e-11         # Q6 / TP-4  C^1-склейка
    alpha_den: float = ALPHA_DEN_REL_MIN  # Q7  chain denominator d.phi' not at rounding level
    dense_points: int = 40    # плотность контрольной сетки: dense_points * n


@dataclass
class GateReport:
    """Результат gate: вердикт, метрики, диагностика.

    Поля:
      ok         -- пройден ли gate (все прямые инварианты в пределах порогов);
      reasons    -- список нарушенных критериев (пусто, если ok);
      metrics    -- значения прямых инвариантов (критерии отбраковки);
      diagnostics-- den_min, chain_min, gram_cond (СПРАВКА, не критерий, W-5);
      config     -- строковое описание конфигурации (для лога, docs/implementation-notes.md).
    """
    ok: bool
    config: str
    family: str
    metrics: Dict[str, float] = field(default_factory=dict)
    diagnostics: Dict[str, float] = field(default_factory=dict)
    reasons: List[str] = field(default_factory=list)

    def __str__(self) -> str:
        head = "PASS" if self.ok else "REJECT"
        m = "  ".join(f"{k}={v:.3e}" for k, v in self.metrics.items())
        d = "  ".join(f"{k}={v:.3e}" for k, v in self.diagnostics.items()
                      if isinstance(v, float))
        s = f"[GATE {head}] {self.config}\n    metrics    : {m}\n    diagnostics: {d}"
        if self.reasons:
            s += "\n    reasons    : " + "; ".join(self.reasons)
        return s

    def raise_if_rejected(self) -> "GateReport":
        if not self.ok:
            raise GateRejected(str(self))
        return self


def _gauss_legendre(basis: MinimalSplineBasis, npt: int = 8):
    """Узлы и веса Гаусса-Лежандра по каждому сеточному интервалу.

    Используются для матрицы Грама (диагностика обусловленности задачи НК,
    относящейся к эксперименту E0).
    """
    cfg = basis.cfg
    gx, gw = torch.from_numpy(
        __import__("numpy").polynomial.legendre.leggauss(npt)[0]
    ), torch.from_numpy(
        __import__("numpy").polynomial.legendre.leggauss(npt)[1]
    )
    gx = gx.to(dtype=cfg.dtype)
    gw = gw.to(dtype=cfg.dtype)
    xs, ws = [], []
    for k in range(cfg.n):
        lo = basis.x[k + 2]
        hi = basis.x[k + 3]
        xs.append(0.5 * (hi - lo) * gx + 0.5 * (hi + lo))
        ws.append(0.5 * (hi - lo) * gw)
    return torch.cat(xs), torch.cat(ws)


def run_gate(cfg: BasisConfig,
             thresholds: Optional[GateThresholds] = None,
             basis: Optional[MinimalSplineBasis] = None) -> GateReport:
    """Проверить конфигурацию по прямым инвариантам (ШАГ 0 спецификации).

    Вход : cfg        -- конфигурация базиса;
           thresholds -- пороги (по умолчанию GateThresholds());
           basis      -- уже построенный базис (иначе строится здесь).
    Выход: GateReport.

    Проверяемые КРИТЕРИИ ОТБРАКОВКИ (прямые инварианты):
      pou_err     Q1  max_t |sum_j omega_j(t) - 1|
      support_err Q2  max_j |omega_j| в точках вне [x_j, x_{j+3}];
                      дополнительно omega_j(x_j) и omega_j(x_{j+3}^-),
                      которые обязаны быть нулями ТОЧНО, поскольку
                      d_j^T phi(x_j) = det(phi_j, phi'_j, phi_j) = 0
      nnz_max     Q3  максимальное число ненулевых значений на точку (<= 3)
      repro_err   Q4  max_i max_t |sum_j [a_j^N]_i omega_j(t) - [phi(t)]_i|
      c1_jump     Q6  скачок omega_j и omega_j' в узлах (точные односторонние
                      ветви, без конечных разностей)

    ДИАГНОСТИКА (НЕ критерий, W-5): den_min, chain_min, gram_cond, min_val.
    """
    th = thresholds or GateThresholds()
    n = cfg.n

    metrics: Dict[str, float] = {}
    diag: Dict[str, float] = {}
    reasons: List[str] = []

    # Gate НИКОГДА не должен падать исключением: его назначение -- вынести
    # вердикт REJECT для вырожденной конфигурации. Режимы отказа F1/F2
    # (nan/inf в базисе, например при gamma*h = 2*pi) проявляются именно
    # исключением из runtime-проверки базиса — здесь оно перехватывается
    # и превращается в обычный вердикт.
    try:
        b = basis if basis is not None else MinimalSplineBasis(cfg)
    except (FloatingPointError, ValueError, RuntimeError) as exc:
        reasons.append(f"построение базиса невозможно: {type(exc).__name__}: {exc}")
        return GateReport(False, cfg.describe(), cfg.family, metrics, diag, reasons)

    try:
        return _run_gate_body(cfg, b, th, metrics, diag, reasons)
    except FloatingPointError as exc:
        reasons.append(f"F1/F2 режим отказа: {exc}")
        return GateReport(False, cfg.describe(), cfg.family, metrics, diag, reasons)


def _run_gate_body(cfg: BasisConfig,
                   b: MinimalSplineBasis,
                   th: GateThresholds,
                   metrics: Dict[str, float],
                   diag: Dict[str, float],
                   reasons: List[str]) -> GateReport:
    """Тело проверки gate (выделено ради перехвата режимов отказа)."""
    n = cfg.n

    with torch.no_grad():
        # ---- плотная контрольная сетка (без правого конца, как в спецификации)
        td = torch.linspace(cfg.a, cfg.b, th.dense_points * n + 1, dtype=cfg.dtype)[:-1]
        W = b.basis(td)                                    # (T, n+2)

        if not torch.isfinite(W).all():
            metrics["pou_err"] = float("nan")
            reasons.append("F1/F2: базис содержит nan/inf")
            return GateReport(False, cfg.describe(), cfg.family, metrics, diag, reasons)

        # ---- Q1 разбиение единицы (A4) -------------------------------------
        metrics["pou_err"] = float((W.sum(-1) - 1.0).abs().max())

        # ---- Q3 число ненулевых на точку -----------------------------------
        nnz = (W.abs() > th.support).sum(-1)
        metrics["nnz_max"] = float(nnz.max())

        # ---- Q2 носитель ---------------------------------------------------
        # supp omega_j subset [x_j, x_{j+3}]  (кодовый индекс jj = j+2)
        jj = torch.arange(n + 2)
        lo = b.x[jj]           # x_j
        hi = b.x[jj + 3]       # x_{j+3}
        outside = (td[:, None] < lo[None, :] - 1e-15) | (td[:, None] > hi[None, :] + 1e-15)
        support_err = float((W * outside).abs().max()) if outside.any() else 0.0

        # Концы носителя: omega_j(x_j) = 0 и omega_j(x_{j+3}^-) = 0 ТОЧНО.
        # Это независимая проверка самих формул, а не структуры scatter.
        #
        # Индекс интервала вычисляется ЦЕЛОЧИСЛЕННО, а НЕ через floor
        # от деления: узлы -- точки разрыва ветвления, и (x_m-a)/h в
        # плавающей точке даёт 1.9999... вместо 2.0, т.е. ошибку на единицу
        # (наблюдалось при n=20). Соответствие: узел b.x[m] есть x_{m-2};
        # интервал, начинающийся в нём, имеет номер k = m-2; интервал,
        # заканчивающийся в нём (левый предел), -- номер k = m-3.
        #
        # ИСПРАВЛЕНО (дефект D-12-3, `minor`): вместо служебного `force_k`
        # используется `nextafter` (приём валидатора): левый предел берётся
        # в ближайшем представимом числе слева от узла, то есть индекс
        # интервала определяет сама реализация штатным путём. Ручная
        # арифметика по индексам больше не может дать согласованный,
        # но неверный вердикт.
        ends = []
        for jj_ in range(n + 2):
            for m, is_right in ((jj_, False), (jj_ + 3, True)):
                node = float(b.x[m])
                if not (cfg.a - 1e-15 <= node <= cfg.b + 1e-15):
                    continue
                if is_right:
                    # левый предел в правом конце носителя
                    tt = torch.nextafter(torch.tensor(node, dtype=cfg.dtype),
                                         torch.tensor(float("-inf"), dtype=cfg.dtype))
                else:
                    tt = torch.tensor(node, dtype=cfg.dtype)
                if not (cfg.a <= float(tt) <= cfg.b):
                    continue
                val = b.basis(tt.reshape(1))[0, jj_]
                ends.append(float(val.abs()))
        metrics["support_err"] = max([support_err] + ends) if ends else support_err

        # ---- Q4 воспроизведение порождающей (фундамент D11) ----------------
        #
        # ИСПРАВЛЕНО (дефект D-12-2, `major`).
        #
        # Прежняя версия перевычисляла a_m^N в ТЕХ ЖЕ ЛОКАЛЬНЫХ координатах,
        # в которых считается сам базис (беря начало координат из кэша
        # `cch["c"]`). Поэтому Q4 проверял тождество, выполненное ПО ПОСТРОЕНИЮ,
        # и не видел молчаливую подмену базиса сдвигом (режим отказа F3):
        # валидатор измерил `repro_err` ~1e-15 при независимом значении
        # 5.5e-2 ... 8.5, т.е. критерий был близок к тавтологии, а отбраковка
        # держалась ИСКЛЮЧИТЕЛЬНО на Q6.
        #
        # Теперь проверка НЕ ЗАВИСИТ от проверяемого механизма:
        #   * аппроксимационные соотношения (D3) записаны в ГЛОБАЛЬНЫХ
        #     координатах и НЕ используют кэш реализации (ни `cch["c"]`,
        #     ни локальные D/A);
        #   * a_j^N строится заново из узлов сетки и порождающей.
        # Подмена базиса сдвигом при p != q теперь ловится именно Q4.
        #
        # ОГРАНИЧЕНИЕ (дефект контракта D-12-1): в глобальных координатах
        # величины a_j^N для H_{k,k} растут как e^{k|x|} и в float64 непредставимы.
        # Поэтому невязка НОРМИРУЕТСЯ на масштаб самих a_j^N: это делает
        # критерий осмысленным во всём рабочем диапазоне и одинаковым для
        # всех семейств (требование симметричности gate, проектное решение).
        repro = 0.0
        W_sparse, idx = b.basis_sparse(td)                 # (T,3), (T,3)

        # a_j^N в ГЛОБАЛЬНЫХ координатах, независимо от кэша:
        #   d_j = phi_j x phi'_j ;  a_j^N = phi_{j+1} - alpha * phi'_{j+1}
        xg = b.x                                            # узлы, глобальные
        jj_all = torch.arange(n + 2)                        # кодовый индекс = j+2
        i1 = jj_all + 1                                     # позиция j+1
        id_ = jj_all + 2                                    # позиция j+2

        def _an_global(gen):
            Pg, Qg = gen.phi(xg, 0), gen.phi(xg, 1)         # (n+5,3)
            Dg = torch.cross(Pg, Qg, dim=-1)
            num = (Dg[id_] * Pg[i1]).sum(-1)
            den = (Dg[id_] * Qg[i1]).sum(-1)
            return Pg[i1] - (num / den).unsqueeze(-1) * Qg[i1]  # (n+2,3)

        # The relations hold in ANY frame of the same space; the global-coordinate test is evaluated
        # in the basis's own frame and, if that is a well-conditioned local frame of T / H_{p,p}
        # (make_generating default since 2026-11-10), also in the classical frame (1, sin, cos) /
        # (1, sh, ch). Each frame loses accuracy in global coordinates in its own regime (classical:
        # eps/(lambda h)^2 at small lambda h; local: large lambda|x|), so the smaller residual is
        # taken; a wrong basis (F3) fails both. The choice global/local path below is made in the
        # classical frame, as before the default changed.
        gens = [b.gen]
        if type(b.gen).__name__ in ("LocalTrigGenerating", "LocalHypGenerating"):
            gens.append(make_generating(cfg, stable=False))
        AN_g = _an_global(gens[-1])

        # Глобальный путь применим только пока a_j^N умеренны по МОДУЛЮ.
        # Критерий `isfinite` недостаточен: для H_{k,k} при k*h ~ 2..3
        # величины ещё конечны (~1e4..1e10), но уже теряют значащие разряды,
        # и нормированная невязка достигает 1e-8..1e-3 ПРИ КОРРЕКТНОМ базисе
        # (дефект контракта D-12-1: порог в глобальных координатах недостижим
        # по причине, НЕ связанной с базисом). Без этого порога gate давал бы
        # ЛОЖНЫЙ REJECT рабочих конфигураций H — ровно тот механизм искажения
        # вывода («базис плох»), о котором предупреждает A3.
        # Консервативный порог: при |a^N| ~ 1e4 (т.е. k*|b| ~ 10) нормированная
        # невязка в глобальных координатах уже достигает 1e-8 при КОРРЕКТНОМ
        # базисе (измерено: H с k=10 даёт 3.4e-8..7.5e-8), т.е. сокращение
        # усиливает потерю значности сильнее, чем даёт оценка eps*|a^N|.
        AN_MAX = 1.0e3
        if torch.isfinite(AN_g).all() and float(AN_g.abs().max()) <= AN_MAX:
            repro = float("inf")
            for gen in gens:
                AN_gg = _an_global(gen)
                if not (torch.isfinite(AN_gg).all() and float(AN_gg.abs().max()) <= AN_MAX):
                    continue
                phi_t = gen.phi(td, 0)                      # (T,3)
                AN_sel = AN_gg[idx]                         # (T,3,3)
                an_scale = float(AN_gg.abs().max())
                r_gen = 0.0
                for i in range(3):
                    got = (W_sparse * AN_sel[:, :, i]).sum(-1)
                    want = phi_t[:, i]
                    scale = max(1.0, float(want.abs().max()), an_scale)
                    r_gen = max(r_gen, float((got - want).abs().max()) / scale)
                repro = min(repro, r_gen)
        else:
            # Глобальные a_j^N непредставимы: для H_{k,k} они растут как
            # e^{k|x|} и при рабочем k*h в float64 непредставимы (дефект
            # контракта D-12-1). Это НЕ признак непригодности базиса:
            # сам базис считается в локальных координатах и корректен.
            #
            # Запасной путь: проверка в ЛОКАЛЬНЫХ координатах интервала,
            # но С НЕЗАВИСИМЫМ началом координат: оно берётся из сетки
            # (c_k = x_k), а НЕ из кэша реализации. Это сохраняет
            # независимость от проверяемого механизма (главное требование
            # D-12-2): при подмене базиса сдвигом (p != q) реализация
            # вычисляет ДРУГИЕ omega_j, чем требуют аппроксимационные
            # соотношения в этих координатах, и невязка вырастает.
            # (Запасной путь срабатывает только для H_{k,k} с большим k|b|,
            # где p == q и сдвиг легален.)
            k_all = torch.floor((td - cfg.a) / cfg.h).to(torch.long).clamp(0, n - 1)
            c_ind = b.x[k_all + 2] if cfg.shift else torch.zeros_like(td)
            offs = torch.arange(-1, 3)
            node_idx = (k_all[:, None] + offs[None, :]) + 2
            un = b.x[node_idx] - c_ind[:, None]
            P = b.gen.phi(un, 0)
            Q = b.gen.phi(un, 1)
            D = torch.cross(P, Q, dim=-1)
            Pm, Qm, Dm = P[:, 0:3], Q[:, 0:3], D[:, 1:4]
            A_loc = Pm - ((Dm * Pm).sum(-1) / (Dm * Qm).sum(-1)).unsqueeze(-1) * Qm
            phi_u = b.gen.phi(td - c_ind, 0)
            an_scale = float(A_loc.abs().max())
            for i in range(3):
                got = (W_sparse * A_loc[:, :, i]).sum(-1)
                want = phi_u[:, i]
                scale = max(1.0, float(want.abs().max()), an_scale)
                repro = max(repro, float((got - want).abs().max()) / scale)
            diag["repro_coords"] = 1.0      # 1 = локальные (запасной путь)
        metrics["repro_err"] = repro
        diag.setdefault("repro_coords", 0.0)   # 0 = глобальные (основной путь)

        # ---- Q6 C^1-склейка: точные односторонние ветви в узлах ------------
        # В узле x_m сравниваются значения, посчитанные по интервалу m
        # (правая ветвь) и по интервалу m-1 (левая ветвь). Конечные разности
        # НЕ используются, поэтому порог 1e-11 достижим.
        #
        # ИСПРАВЛЕНО (D-12-3): односторонние значения берутся через
        # `nextafter`, без служебного `force_k`. Конечные разности НЕ
        # используются (это точные односторонние значения), поэтому порог
        # 1e-11 остаётся достижим.
        c1 = 0.0
        if n >= 2:
            nodes = b.x[3:n + 2]                            # x_1 .. x_{n-1}
            nodes_left = torch.nextafter(
                nodes, torch.full_like(nodes, float("-inf")))
            for dv in (0, 1):
                w_right = b.basis(nodes, deriv=dv)
                w_left = b.basis(nodes_left, deriv=dv)
                sc = torch.maximum(torch.ones_like(w_right),
                                   torch.maximum(w_right.abs(), w_left.abs()))
                c1 = max(c1, float(((w_right - w_left).abs() / sc).max()))
        metrics["c1_jump"] = c1

        # ---- Q7 знаменатель цепочки (резонанс T при gamma*h = pi*m) ------------
        # At gamma*h = pi*m the chain coefficient is 0/0; the computed spline is then arbitrary but
        # can pass Q1..Q6 (n=10, gamma*h = pi: max|omega| = 4.13 with all invariants at rounding level).
        metrics["alpha_den"] = b.alpha_den_rel_min()

        # ---- ДИАГНОСТИКА (W-5: не критерий отбраковки) ---------------------
        diag.update(b.diagnostics())
        diag["min_val"] = float(W.min())           # неотрицательность (TP-7)
        try:
            tq, wq = _gauss_legendre(b)
            Wq = b.basis(tq)
            G = (Wq * wq[:, None]).T @ Wq
            diag["gram_cond"] = float(torch.linalg.cond(G))
        except Exception:
            diag["gram_cond"] = float("inf")
        if cfg.shape_scale is not None:
            diag["shape_scale"] = float(cfg.shape_scale)

    # ---- вердикт ----------------------------------------------------------
    if not (metrics["pou_err"] <= th.pou):
        reasons.append(f"Q1 разбиение единицы: {metrics['pou_err']:.3e} > {th.pou:.0e}")
    if not (metrics["support_err"] <= th.support):
        reasons.append(f"Q2 носитель: {metrics['support_err']:.3e} > {th.support:.0e}")
    if metrics["nnz_max"] > 3:
        reasons.append(f"Q3 ненулевых на точку: {metrics['nnz_max']:.0f} > 3")
    if not (metrics["repro_err"] <= th.repro):
        reasons.append(f"Q4 воспроизведение phi: {metrics['repro_err']:.3e} > {th.repro:.0e}")
    if not (metrics["c1_jump"] <= th.c1):
        reasons.append(f"Q6 C^1-склейка: {metrics['c1_jump']:.3e} > {th.c1:.0e}")
    if not (metrics["alpha_den"] > th.alpha_den):
        reasons.append(f"Q7 chain denominator d.phi' at rounding level: {metrics['alpha_den']:.1e} "
                       f"<= {th.alpha_den:.0e} (gamma*h is a multiple of pi)")

    return GateReport(len(reasons) == 0, cfg.describe(), cfg.family,
                      metrics, diag, reasons)


def gate_summary(reports: List[GateReport]) -> str:
    """Сводка по серии конфигураций с разбивкой отказов ПО СЕМЕЙСТВАМ.

    Разбивка обязательна: асимметрия отсева между семействами сама по себе
    является источником систематического смещения сравнения
    (docs/implementation-notes.md, D07-5; решение).
    """
    fams = sorted({r.family for r in reports})
    lines = ["GATE SUMMARY (отсев по семействам — контроль смещения, D07-5)"]
    for f in fams:
        sub = [r for r in reports if r.family == f]
        bad = [r for r in sub if not r.ok]
        lines.append(f"  family={f}: всего {len(sub)}, отвергнуто {len(bad)}")
        for r in bad:
            lines.append(f"      REJECT {r.config}")
            for why in r.reasons:
                lines.append(f"              {why}")
    return "\n".join(lines)
