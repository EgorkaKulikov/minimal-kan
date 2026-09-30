#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Эксперимент E12: гетерогенные порождающие на рёбрах одного слоя.

Скрипт эксперимента.
Реализует [внутр. документ], составленный ДО прогонов.

Проверяемое: `src/kan_layer.py:64` требует общей порождающей на весь слой
(допущение A7, введено ради однофакторности). Конструкция минимальных сплайнов
этого не требует. Здесь измеряется, есть ли за снятием ограничения выигрыш.

Основная величина — E_0: прямое решение линейной задачи НК для однослойной
сети ширины d->1. Выход слоя есть sum_i sum_j c_ij omega_j^(i)(u_i), то есть
линейная функция коэффициентов; матрица плана — конкатенация [A_1|...|A_d].
Градиентное обучение исключено (кроме явно помеченного пилота H-B).

Запуск:
    python3 experiments/scripts/run_e12_hetero.py
"""

from __future__ import annotations

import io
import json
import os
import sys
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
from torch import Tensor

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.abspath(os.path.join(_HERE, "..", "..", "src"))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from gate import run_gate                       # noqa: E402
from kan_layer import MinimalSplineKANLayer     # noqa: E402
from minimal_spline_basis import BasisConfig, MinimalSplineBasis  # noqa: E402

DT = torch.float64
A_LEFT, B_RIGHT = -1.0, 1.0

# Параметры формы целей. Фиксированы планом, под исход не подбирались.
GAMMA_STAR = 2.0        # gamma*(b-a) = 4 < 2pi -- внутри гипотезы ECT
KAPPA_STAR = 2.0

SEED_FIT, SEED_VAL, SEED_TEST = 20240101, 20240102, 20240103


# ==========================================================================
#  Компоненты целей: заданы прямо в рабочей координате u in [-1,1]
# ==========================================================================

def rho_T(u: Tensor) -> Tensor:
    """Лежит в V_{T,gamma*} = span{1, sin(g u), cos(g u)} ТОЧНО."""
    return 0.2 + 0.7 * torch.sin(GAMMA_STAR * u) + 0.3 * torch.cos(GAMMA_STAR * u)


def rho_T2(u: Tensor) -> Tensor:
    """Другая функция ТОГО ЖЕ пространства V_{T,gamma*} (для контроля same2)."""
    return 0.1 + 0.5 * torch.sin(GAMMA_STAR * u) - 0.6 * torch.cos(GAMMA_STAR * u)


def rho_H(u: Tensor) -> Tensor:
    """Лежит в V_{H,kappa*} = span{1, sh(k u), ch(k u)} ТОЧНО."""
    return 0.3 + 0.6 * torch.sinh(KAPPA_STAR * u) + 0.4 * torch.cosh(KAPPA_STAR * u)


def rho_B(u: Tensor) -> Tensor:
    """Лежит в V_B = span{1, u, u^2} ТОЧНО."""
    return 0.4 + 0.5 * u - 0.8 * u * u


def runge25(u: Tensor) -> Tensor:
    return 1.0 / (1.0 + 25.0 * u * u)


def runge16(u: Tensor) -> Tensor:
    return 1.0 / (1.0 + 16.0 * u * u)


@dataclass
class AdditiveTarget:
    """Аддитивная цель f(u) = A * sum_i comp_i(u_i), нормированная sup-нормой."""

    name: str
    comps: Sequence[Callable[[Tensor], Tensor]]
    oracle: Sequence[str]      # семейство, согласованное с каждой компонентой
    note: str = ""

    @property
    def d(self) -> int:
        return len(self.comps)

    def _scale(self) -> float:
        """Точная sup-норма: переменные независимы, поэтому max суммы = сумма max."""
        g = torch.linspace(A_LEFT, B_RIGHT, 200001, dtype=DT)
        lo = sum(float(c(g).min()) for c in self.comps)
        hi = sum(float(c(g).max()) for c in self.comps)
        return max(abs(lo), abs(hi))

    def __call__(self, u: Tensor) -> Tensor:
        s = self._scale()
        out = torch.zeros(u.shape[:-1], dtype=DT)
        for i, c in enumerate(self.comps):
            out = out + c(u[..., i])
        return out / s


TARGETS: Dict[str, AdditiveTarget] = {
    "mix2": AdditiveTarget("mix2", [rho_T, rho_H], ["T", "H"],
                           "компоненты из РАЗНЫХ пространств"),
    "mix3": AdditiveTarget("mix3", [rho_T, rho_H, rho_B], ["T", "H", "B"],
                           "три семейства в одном слое"),
    "same2": AdditiveTarget("same2", [rho_T, rho_T2], ["T", "T"],
                            "КОНТРОЛЬ: обе компоненты в одном пространстве"),
    "none2": AdditiveTarget("none2", [runge25, runge16], ["-", "-"],
                            "КОНТРОЛЬ: вне всех пространств"),
}


# ==========================================================================
#  Конфигурации базисов
# ==========================================================================

def make_cfg(family: str, n: int, shape: Optional[float] = None) -> BasisConfig:
    if family == "B":
        return BasisConfig(family="B", n=n, a=A_LEFT, b=B_RIGHT, dtype=DT)
    if family == "T":
        return BasisConfig(family="T", n=n, a=A_LEFT, b=B_RIGHT,
                           gamma=float(shape), dtype=DT)
    if family == "H":
        k = float(shape)
        return BasisConfig(family="H", n=n, a=A_LEFT, b=B_RIGHT,
                           p=k, q=k, dtype=DT)
    raise ValueError(family)


def oracle_shape(family: str) -> Optional[float]:
    return {"B": None, "T": GAMMA_STAR, "H": KAPPA_STAR}[family]


def edge_specs(tag: str, target: AdditiveTarget) -> List[Tuple[str, Optional[float]]]:
    """Порождающие по рёбрам для данной конфигурации."""
    d = target.d
    if tag == "hetero":
        # Согласовано покоординатно. Для компонент вне всех пространств
        # (none2) оракула нет -- берётся полиномиальная.
        return [((f, oracle_shape(f)) if f != "-" else ("B", None))
                for f in target.oracle]
    if tag == "hetero-wrong":
        # Та же гетерогенность, но переставленная относительно компонент.
        fams = [f if f != "-" else "B" for f in target.oracle]
        rolled = fams[1:] + fams[:1]
        return [(f, oracle_shape(f)) for f in rolled]
    if tag == "hetero-TH":
        # ПРИНУДИТЕЛЬНО разные порождающие, НЕЗАВИСИМО от структуры цели.
        # Уточнение плана, внесённое ДО основного прогона: для однородных
        # целей (same2, none2) конфигурация 'hetero' по построению совпадает
        # с 'uni-*', поэтому контроль вырождался в тождество.
        pattern = [("T", GAMMA_STAR), ("H", KAPPA_STAR), ("B", None)]
        return [pattern[i % len(pattern)] for i in range(d)]
    if tag in ("uni-B", "uni-T", "uni-H"):
        f = tag.split("-")[1]
        return [(f, oracle_shape(f))] * d
    raise ValueError(tag)


CONFIG_TAGS = ["hetero", "uni-T", "uni-H", "uni-B", "hetero-wrong", "hetero-TH"]


# ==========================================================================
#  Выборки и E_0 (прямая задача НК для однослойной сети)
# ==========================================================================

def sample(d: int, n_pts: int, seed: int) -> Tensor:
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(n_pts, d, generator=g, dtype=DT) * (B_RIGHT - A_LEFT)) + A_LEFT


def design(specs: Sequence[Tuple[str, Optional[float]]], n: int,
           u: Tensor) -> Tuple[Tensor, bool, int]:
    """Матрица плана [A_1|...|A_d] и отчёт gate.

    Возвращает (матрица, все ли конфигурации прошли gate, число столбцов).
    """
    blocks, ok = [], True
    for i, (fam, shp) in enumerate(specs):
        cfg = make_cfg(fam, n, shp)
        basis = MinimalSplineBasis(cfg)
        if not run_gate(cfg, basis=basis).ok:
            ok = False
        blocks.append(basis.basis(u[:, i]))
    M = torch.cat(blocks, dim=1)
    return M, ok, M.shape[1]


def e0_additive(specs: Sequence[Tuple[str, Optional[float]]], n: int,
                target: AdditiveTarget,
                n_fit: int = 6000, n_eval: int = 20000,
                seed_fit: int = SEED_FIT,
                seed_eval: int = SEED_TEST) -> Dict[str, float]:
    """Относительная L2-ошибка наилучшего приближения однослойной сетью.

    Задача вырождена по построению: константа лежит в пространстве каждого
    ребра ([phi]_0 == 1), поэтому ранг меньше числа столбцов на d-1.
    Берётся минимально-нормальное решение (gelsd); вырожденность одинакова
    для всех конфигураций.
    """
    with torch.no_grad():
        u_fit = sample(target.d, n_fit, seed_fit)
        M, gate_ok, ncol = design(specs, n, u_fit)
        y = target(u_fit)
        sol = torch.linalg.lstsq(M, y.unsqueeze(-1), driver="gelsd")
        c = sol.solution.squeeze(-1)

        u_ev = sample(target.d, n_eval, seed_eval)
        Mev, _, _ = design(specs, n, u_ev)
        yev = target(u_ev)
        resid = Mev @ c - yev
        rel = float(torch.linalg.vector_norm(resid) /
                    torch.linalg.vector_norm(yev))
        try:
            cond = float(torch.linalg.cond(M))
        except Exception:
            cond = float("inf")
    return {"rel_l2": rel, "cond": cond, "n_coef": int(ncol),
            "gate_ok": bool(gate_ok)}


# ==========================================================================
#  H-C: отбор порождающих из данных
# ==========================================================================

CANDIDATES: List[Tuple[str, Optional[float]]] = (
    [("B", None)]
    + [("T", g) for g in (1.0, 2.0, 3.0, 4.0)]
    + [("H", k) for k in (1.0, 2.0, 3.0, 4.0)]
)


def select_from_data(target: AdditiveTarget, n: int,
                     n_fit: int = 6000, n_val: int = 6000,
                     n_test: int = 20000) -> Dict[str, object]:
    """Полный перебор комбинаций по валидационной ошибке (d=2).

    Структура цели в отборе НЕ используется: только выборки.
    """
    assert target.d == 2, "полный перебор предусмотрен планом для d=2"
    u_fit = sample(2, n_fit, SEED_FIT)
    u_val = sample(2, n_val, SEED_VAL)
    y_fit, y_val = target(u_fit), target(u_val)

    best, best_val = None, float("inf")
    scanned = 0
    with torch.no_grad():
        for s0 in CANDIDATES:
            for s1 in CANDIDATES:
                specs = [s0, s1]
                M, ok, _ = design(specs, n, u_fit)
                if not ok:
                    continue
                sol = torch.linalg.lstsq(M, y_fit.unsqueeze(-1), driver="gelsd")
                c = sol.solution.squeeze(-1)
                Mv, _, _ = design(specs, n, u_val)
                err = float(torch.linalg.vector_norm(Mv @ c - y_val) /
                            torch.linalg.vector_norm(y_val))
                scanned += 1
                if err < best_val:
                    best_val, best = err, specs

    chosen = [(f, s) for f, s in best]
    test = e0_additive(chosen, n, target, n_fit=n_fit, n_eval=n_test)
    oracle_specs = edge_specs("hetero", target)
    orc = e0_additive(oracle_specs, n, target, n_fit=n_fit, n_eval=n_test)
    return {
        "chosen": [[f, s] for f, s in chosen],
        "oracle": [[f, s] for f, s in oracle_specs],
        "match": chosen == oracle_specs,
        "val_err": best_val,
        "test_rel_l2": test["rel_l2"],
        "oracle_rel_l2": orc["rel_l2"],
        "combinations_scanned": scanned,
    }


# ==========================================================================
#  H-B: ПИЛОТ. Послойная гетерогенность и глубина
# ==========================================================================

class HeteroDepthNet(torch.nn.Module):
    """Сеть с РАЗНЫМИ порождающими по слоям.

    Собирается из существующих `MinimalSplineKANLayer` (каждый принимает свою
    cfg), поэтому правка `src/` не требуется. Единая cfg зашита только в
    `MinimalSplineKANModel`, который здесь не используется.
    """

    def __init__(self, widths: Sequence[int], cfgs: Sequence[BasisConfig]):
        super().__init__()
        assert len(cfgs) == len(widths) - 1
        self.layers = torch.nn.ModuleList([
            MinimalSplineKANLayer(widths[i], widths[i + 1], cfgs[i],
                                  use_base=False)
            for i in range(len(widths) - 1)
        ])

    def forward(self, x: Tensor) -> Tensor:
        for lay in self.layers:
            x = lay(x)
        return x

    def reset_parameters(self, generator: Optional[torch.Generator] = None) -> None:
        for lay in self.layers:
            lay.reset_parameters(generator)


def depth_pilot(L: int, scheme: str, n: int = 10, epochs: int = 2000,
                seeds: Sequence[int] = (1, 2, 3)) -> Dict[str, float]:
    """ПИЛОТ: обучение глубокой сети на аддитивной гармонической цели.

    Композиция нелинейна по коэффициентам, поэтому E_0 не определена и
    величина неизбежно зависит от бюджета эпох. Результат помечен пилотным.

    scheme: 'uni-T'  -- T на всех слоях;
            'uni-B'  -- B на всех слоях (базлайн);
            'hetero' -- T на первом и последнем, B на внутренних.

    ЦЕЛЬ ПИЛОТА -- `add_harm` = rho_T(u1) + rho_T2(u2), где ОБЕ компоненты
    лежат в ОДНОМ пространстве V_{T,gamma*}. Это НЕ цель `mix2` из H-A:
    H-B проверяет цену тождественного проброса между слоями (rem:identity),
    а не смешанную структуру цели, и гетерогенность здесь ПОСЛОЙНАЯ, а не
    порёберная. Поэтому пилот на вопрос H-A не отвечает и как его
    продолжение читаться не должен (замечание M-4 валидатора).
    """
    widths = [2] + [2] * (L - 1) + [1]
    tgt = AdditiveTarget("add_harm", [rho_T, rho_T2], ["T", "T"],
                         "ОБЕ компоненты в V_{T}; НЕ mix2")

    def cfgs_for(scheme: str) -> List[BasisConfig]:
        out = []
        for li in range(L):
            if scheme == "uni-T":
                out.append(make_cfg("T", n, GAMMA_STAR))
            elif scheme == "uni-B":
                out.append(make_cfg("B", n))
            elif scheme == "hetero":
                inner = 0 < li < L - 1
                out.append(make_cfg("B", n) if inner
                           else make_cfg("T", n, GAMMA_STAR))
            else:
                raise ValueError(scheme)
        return out

    u_tr = sample(2, 2000, SEED_FIT)
    u_te = sample(2, 4000, SEED_TEST)
    y_tr, y_te = tgt(u_tr), tgt(u_te)

    errs = []
    for sd in seeds:
        torch.manual_seed(sd)
        net = HeteroDepthNet(widths, cfgs_for(scheme))
        net.reset_parameters(torch.Generator().manual_seed(sd))
        opt = torch.optim.Adam(net.parameters(), lr=1e-2)
        for _ in range(epochs):
            opt.zero_grad()
            loss = ((net(u_tr).squeeze(-1) - y_tr) ** 2).mean()
            loss.backward()
            opt.step()
        with torch.no_grad():
            r = net(u_te).squeeze(-1) - y_te
            errs.append(float(torch.linalg.vector_norm(r) /
                              torch.linalg.vector_norm(y_te)))
    errs.sort()
    return {"median": errs[len(errs) // 2], "min": errs[0], "max": errs[-1]}


# ==========================================================================
#  Прогон
# ==========================================================================

def main() -> None:
    out: Dict[str, object] = {"meta": {
        "torch": torch.__version__,
        "dtype": str(DT),
        "gamma_star": GAMMA_STAR,
        "kappa_star": KAPPA_STAR,
        "interval": [A_LEFT, B_RIGHT],
        "seeds": {"fit": SEED_FIT, "val": SEED_VAL, "test": SEED_TEST},
    }}
    log: List[str] = []

    def emit(s: str = "") -> None:
        print(s)
        log.append(s)

    emit("=" * 78)
    emit("E12: гетерогенные порождающие на рёбрах слоя")
    emit("=" * 78)

    # ---- H-A и контроли -------------------------------------------------
    ha: Dict[str, object] = {}
    for tname in ("mix2", "mix3", "same2", "none2"):
        tgt = TARGETS[tname]
        emit("")
        emit(f"--- цель {tname}  (d={tgt.d})  {tgt.note}")
        emit(f"{'конфигурация':>14} {'n':>4} {'коэф.':>6} "
             f"{'отн. L2':>12} {'cond':>10}")
        per_target: Dict[str, object] = {"note": tgt.note, "d": tgt.d,
                                         "oracle": list(tgt.oracle), "rows": {}}
        for tag in CONFIG_TAGS:
            specs = edge_specs(tag, tgt)
            rows = {}
            for n in (10, 20, 40):
                r = e0_additive(specs, n, tgt)
                rows[str(n)] = r
                emit(f"{tag:>14} {n:>4} {r['n_coef']:>6} "
                     f"{r['rel_l2']:>12.4e} {r['cond']:>10.2e}"
                     + ("" if r["gate_ok"] else "  GATE REJECT"))
            per_target["rows"][tag] = {
                "specs": [[f, s] for f, s in specs], "by_n": rows,
                # Именование исправлено по m-2: прежнее `degenerate_vs_uniform`
                # было тождественно истинно для всех `uni-*` и вводило в заблуждение.
                # Содержательный признак: гетерогенная по замыслу конфигурация,
                # выродившаяся в единую на данной цели.
                "all_edges_same": len(set(specs)) == 1,
                "intended_hetero_collapsed":
                    tag in ("hetero", "hetero-wrong", "hetero-TH")
                    and len(set(specs)) == 1}
        ha[tname] = per_target
    out["H_A"] = ha

    # ---- контроль устойчивости к вырожденности матрицы плана -------------
    emit("")
    emit("=" * 78)
    emit("Контроль устойчивости: другие выборки подгонки и другое число точек")
    emit("=" * 78)
    stab: Dict[str, object] = {}
    for tname in ("mix2", "same2"):
        tgt = TARGETS[tname]
        per: Dict[str, object] = {}
        for tag in ("hetero", "uni-T", "uni-B"):
            specs = edge_specs(tag, tgt)
            variants = {}
            for label, kw in (("base", {}),
                              ("seed+1", {"seed_fit": SEED_FIT + 1}),
                              ("seed+2", {"seed_fit": SEED_FIT + 2}),
                              ("n_fit=3000", {"n_fit": 3000}),
                              ("n_fit=12000", {"n_fit": 12000})):
                variants[label] = e0_additive(specs, 20, tgt, **kw)["rel_l2"]
            per[tag] = variants
            emit(f"{tname:>6} {tag:>10}: " +
                 "  ".join(f"{k}={v:.2e}" for k, v in variants.items()))
        stab[tname] = per
    out["stability"] = stab

    # ---- сводка по критериям плана --------------------------------------
    emit("")
    emit("=" * 78)
    emit("Сверка с критериями плана")
    emit("=" * 78)
    verdicts: Dict[str, object] = {}
    for tname in ("mix2", "mix3"):
        rows = ha[tname]["rows"]                      # type: ignore[index]
        het = rows["hetero"]["by_n"]                  # type: ignore[index]
        unis = ["uni-T", "uni-H", "uni-B"]
        best_uni = {n: min(rows[u]["by_n"][n]["rel_l2"] for u in unis)  # type: ignore[index]
                    for n in ("10", "20", "40")}
        ratio = {n: best_uni[n] / max(het[n]["rel_l2"], 1e-300)
                 for n in ("10", "20", "40")}
        uni_b = {n: rows["uni-B"]["by_n"][n]["rel_l2"] for n in ("10", "20", "40")}  # type: ignore[index]
        c1 = all(het[n]["rel_l2"] < 1e-12 for n in ("10", "20", "40"))
        c2 = best_uni["10"] > 1e-4
        c3 = uni_b["10"] <= 10.0 * best_uni["10"]
        verdicts[tname] = {
            "hetero": {n: het[n]["rel_l2"] for n in ("10", "20", "40")},
            "best_uniform": best_uni, "uni_B": uni_b, "ratio": ratio,
            "c1_hetero_below_1e-12": c1,
            "c2_best_uniform_above_1e-4": c2,
            "c3_uniB_within_10x_of_best_uniform": c3,
            "H_A_supported": bool(c1 and c2 and c3),
        }
        emit(f"{tname}: hetero={het['10']['rel_l2']:.3e} (n=10), "
             f"лучшая единая={best_uni['10']:.3e}, отношение={ratio['10']:.3e}")
        emit(f"       критерии: (1) {c1}  (2) {c2}  (3) {c3}  "
             f"=> H-A {'подтверждена' if c1 and c2 and c3 else 'НЕ подтверждена'}")

    # контроли. Для однородных целей содержателен именно hetero-TH:
    # 'hetero' там тождественна единой конфигурации (врезка в плане).
    for tname in ("same2", "none2"):
        rows = ha[tname]["rows"]                      # type: ignore[index]
        vals = {tag: rows[tag]["by_n"]["10"]["rel_l2"] for tag in CONFIG_TAGS}  # type: ignore[index]
        collapsed = [tag for tag in CONFIG_TAGS
                     if rows[tag]["intended_hetero_collapsed"]]   # type: ignore[index]
        best_uni = min(vals[u] for u in ("uni-T", "uni-H", "uni-B"))
        # m-1: отношение не вычисляется, если знаменатель на уровне
        # машинного пола (порог 1e-13, правило проекта).
        ratio = (vals["hetero-TH"] / best_uni) if best_uni > 1e-13 else None
        verdicts[tname] = {
            "values_n10": vals,
            "intended_hetero_collapsed": collapsed,
            "heteroTH_over_best_uniform": ratio,
            "ratio_suppressed_machine_floor": ratio is None,
            "control_passed": vals["hetero-TH"] >= best_uni,
        }
        emit(f"{tname} (n=10): " + "  ".join(f"{k}={v:.3e}" for k, v in vals.items()))
        shown = f"{ratio:.3e}" if ratio is not None else "не вычисляется (машинный пол)"
        emit(f"{'':>8}hetero-TH / лучшая единая = {shown}  "
             f"=> контроль {'пройден' if vals['hetero-TH'] >= best_uni else 'НЕ ПРОЙДЕН'}")
        if collapsed:
            emit(f"{'':>8}гетерогенные по замыслу, но выродившиеся в единую: {collapsed}")
    out["verdicts"] = verdicts

    # ---- H-C -------------------------------------------------------------
    emit("")
    emit("=" * 78)
    emit("H-C: отбор порождающих из данных (d=2, полный перебор)")
    emit("=" * 78)
    hc: Dict[str, object] = {}
    for tname in ("mix2", "same2", "none2"):
        r = select_from_data(TARGETS[tname], n=20)
        hc[tname] = r
        emit(f"{tname}: отобрано {r['chosen']}, оракул {r['oracle']}, "
             f"совпало={r['match']}")
        emit(f"       тест={r['test_rel_l2']:.4e}  оракул={r['oracle_rel_l2']:.4e}  "
             f"комбинаций={r['combinations_scanned']}")
    out["H_C"] = hc

    # ---- H-B пилот -------------------------------------------------------
    emit("")
    emit("=" * 78)
    emit("H-B ПИЛОТ (обучение, зависит от бюджета эпох; не основной результат)")
    emit("=" * 78)
    hb: Dict[str, object] = {}
    for L in (1, 2, 3, 4):
        row: Dict[str, object] = {}
        for scheme in ("uni-T", "uni-B", "hetero"):
            if L == 1 and scheme == "hetero":
                row[scheme] = row.get("uni-T")   # при L=1 схема совпадает с uni-T
                continue
            row[scheme] = depth_pilot(L, scheme)
        gain_uni = (row["uni-B"]["median"] / row["uni-T"]["median"]) \
            if row["uni-T"]["median"] > 0 else float("inf")            # type: ignore[index]
        gain_het = (row["uni-B"]["median"] / row["hetero"]["median"]) \
            if row["hetero"]["median"] > 0 else float("inf")           # type: ignore[index]
        row["gain_uniT_over_uniB"] = gain_uni
        row["gain_hetero_over_uniB"] = gain_het
        hb[f"L{L}"] = row
        emit(f"L={L}: uni-T={row['uni-T']['median']:.3e}  "        # type: ignore[index]
             f"uni-B={row['uni-B']['median']:.3e}  "               # type: ignore[index]
             f"hetero={row['hetero']['median']:.3e}  | "           # type: ignore[index]
             f"выигрыш uni-T={gain_uni:.2f}x  hetero={gain_het:.2f}x")
    out["H_B_pilot"] = hb

    raw = os.path.abspath(os.path.join(_HERE, "..", "raw"))
    os.makedirs(raw, exist_ok=True)
    with io.open(os.path.join(raw, "E12-hetero.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    with io.open(os.path.join(raw, "E12-hetero.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(log) + "\n")
    emit("")
    emit("сохранено: experiments/raw/E12-hetero.{json,txt}")


if __name__ == "__main__":
    main()
