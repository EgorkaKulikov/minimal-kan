#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Общая инфраструктура блока E5/E5b/E6.

Блоки E0-E2 и E3-E4-E7 выполнены другими исполнителями; их модули
(`common.py`, `common_e347.py`) НЕ импортируются, чтобы прогоны блоков были
независимы, но протокол намеренно повторяется: нормировка проектное решение, порог
машинной точности A10, единый набор вариантов базиса, внешний кубический
ориентир при уравненном бюджете (проектное решение/проектное решение).

------------------------------------------------------------------------------
КЛЮЧЕВОЕ ТЕХНИЧЕСКОЕ НАБЛЮДЕНИЕ: E0 РАСШИРЯЕТСЯ НА ЛЮБУЮ РАЗМЕРНОСТЬ ПРИ L = 1
------------------------------------------------------------------------------
Коллеги (блок E0-E2) отметили ограничение: `src/lsq_fit.py` реализует потолок
без обучения только для d = 1, поэтому разделение «базис vs оптимизация»
 для многомерных задач не обеспечено.

Ограничение снимается для L = 1. Выход однослойной KAN с профилем [d, 1] есть

    Phi(x) = sum_{p=1..d} g_p(x_p) = sum_p sum_j c_{p,j} omega_j(x_p),

то есть функция, ЛИНЕЙНАЯ по всему набору коэффициентов {c_{p,j}}. Значит
задача min_c ||f - Phi||_2 остаётся линейной задачей наименьших квадратов —
её решает `joint_lsq_L1` с блочной матрицей плана размера (N, d*(n+2)).
Оптимизация исключена по построению, как и в одномерном E0.

Область действия и честная граница:
  * АДДИТИВНЫЕ цели: L = 1 представляет структуру точно, поэтому получаемое
    значение есть настоящий потолок задачи;
  * СЕПАРАБЕЛЬНЫЕ и КОМПОЗИЦИОННЫЕ цели: L = 1 структуру не представляет,
    поэтому величина есть потолок ИМЕННО ОДНОСЛОЙНОЙ архитектуры (нижняя
    граница ошибки для L = 1), а не потолок задачи;
  * L >= 2: сеть нелинейна по коэффициентам, точного потолка нет.
    Для L >= 2 используется `partial_ceiling_last_layer` (НК только по
    последнему слою при фиксированных внутренних) — это ВЕРХНЯЯ оценка
    достижимого и лишь частичная замена. Ограничение фиксируется в отчёте,
    результаты L >= 2 НЕ выдаются за характеристику базиса.
"""
from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
from torch import Tensor

_SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "src"))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from minimal_spline_basis import BasisConfig, MinimalSplineBasis   # noqa: E402
from targets import TARGETS, GAMMA_BASIS, KAPPA_BASIS              # noqa: E402
from baseline_kan import BSplineBasis, BSplineKAN                  # noqa: E402
from kan_model import MinimalSplineKAN                             # noqa: E402
from init_schemes import InitConfig                                # noqa: E402
from training import TrainConfig, make_dataset, train_model        # noqa: E402
from gate import run_gate                                          # noqa: E402

__all__ = [
    "EPS_FLOOR", "GAMMA0", "KAPPA0", "safe_ratio", "fmt",
    "NormalizedTarget", "normalized",
    "BASIS_GRID_MD", "basis_configs_md", "cubic_basis_for",
    "joint_lsq_L1", "partial_ceiling_last_layer", "identity_cost",
    "TARGETS_MD", "affine_match", "make_model", "run_training",
    "DEFAULT_TRAIN", "TrainConfig", "grid_points",
]

torch.set_default_dtype(torch.float64)

# Порог машинной точности при отношениях ошибок (A10, урок родственной работы).
EPS_FLOOR: float = 1e-13

GAMMA0: float = GAMMA_BASIS      # согласованная частота  (= 4.0)
KAPPA0: float = KAPPA_BASIS      # согласованный показатель (= 3.0)

# Многомерные цели блока E5, в порядке предъявления в таблицах.
TARGETS_MD: List[str] = [
    "add2d_harm", "add2d_poly", "add2d_mixed", "add4d_harm",
    "sep2d_harm", "sep2d_exp",
    "comp2d_harm", "comp2d_exp",
]


# ==========================================================================
#  проектное решение: нормировка целей на единую амплитуду
# ==========================================================================

class NormalizedTarget:
    """Целевая функция, нормированная на ||f||_inf = 1.

    Без нормировки измеряется амплитуда цели, а не базис: разделяющий
    эксперимент библиотечный код (src/) дал разрыв 5.15e+12 при усилении цели в 10 раз.
    Для многомерных целей это критично: в `targets.py` амплитуды
    систематически связаны со структурой (`sep2d_exp` ~ 100 против ~1 у
    гармонических), поэтому эффект структуры был бы неотделим от эффекта
    амплитуды.

    Законность: V_phi линейно, поэтому f in V_phi <=> c*f in V_phi, и уровень
    структурного согласования (D11) при нормировке НЕ МЕНЯЕТСЯ. Преобразование
    одинаково для всех семейств, однофакторность сохраняется.

    Амплитуда оценивается на равномерной решётке (d <= 2) либо на достаточно
    плотной случайной выборке (d > 2, чтобы избежать экспоненциального роста).
    """

    def __init__(self, target, n_probe: int = 20001, seed: int = 991):
        d = target.d
        if d == 1:
            x = torch.linspace(0.0, 1.0, n_probe).unsqueeze(-1)
        elif d == 2:
            m = 601
            g = torch.linspace(0.0, 1.0, m)
            X, Y = torch.meshgrid(g, g, indexing="ij")
            x = torch.stack([X.reshape(-1), Y.reshape(-1)], dim=-1)
        else:
            gen = torch.Generator().manual_seed(seed)
            x = torch.rand(400_000, d, generator=gen)
            # плюс углы куба -- экстремумы часто достигаются там
            corners = torch.tensor(
                [[float(b) for b in f"{i:0{d}b}"] for i in range(2 ** d)])
            x = torch.cat([x, corners], dim=0)
        v = target(x)
        self.scale: float = float(v.abs().max())
        if not (self.scale > 0):
            raise ValueError(f"{target.name}: нулевая амплитуда")

        self._t = target
        self.d = d
        self.name = target.name
        self.structure = target.structure
        self.matched = target.matched
        self.shape_hint = target.shape_hint
        self.formula = target.formula
        self.note = target.note

    def __call__(self, x: Tensor) -> Tensor:
        return self._t(x) / self.scale

    def match_level(self, family: str) -> str:
        return self._t.match_level(family)

    def describe(self) -> str:
        return f"{self.name}[norm /{self.scale:.4g}] {self.formula}"


def normalized(name: str) -> NormalizedTarget:
    """Нормированная цель по имени (единственная точка входа блока E5/E6)."""
    return NormalizedTarget(TARGETS[name])


# ==========================================================================
#  Единый набор вариантов базиса
# ==========================================================================

# Компактнее, чем в блоке E0-E2: многомерные прогоны дороже, поэтому
# оставлены согласованные варианты, по одному рассогласованию на семейство
# и базлайн. Звёздочкой помечены согласованные с целями конфигурации.
BASIS_GRID_MD: List[Tuple[str, str, dict]] = [
    ("B",         "B", {}),
    ("T(g=4)*",   "T", {"gamma": GAMMA0}),
    ("T(g=8)",    "T", {"gamma": 8.0}),
    ("H(k=3)*",   "H", {"p": KAPPA0, "q": KAPPA0}),
    ("H(k=1.5)",  "H", {"p": 1.5, "q": 1.5}),
]


def basis_configs_md(n: int, labels: Optional[Sequence[str]] = None
                     ) -> List[Tuple[str, BasisConfig]]:
    """Конфигурации базиса для данного n, прошедшие gate (A3, проектное решение).

    Gate применяется ОДИНАКОВО ко всем семействам, включая 'B', где он всегда
    проходит, и результат логируется -- иначе отбор был бы асимметричен
    (замечание D07-5 доменного эксперта).
    """
    out: List[Tuple[str, BasisConfig]] = []
    for lab, fam, kw in BASIS_GRID_MD:
        if labels is not None and lab not in labels:
            continue
        try:
            cfg = BasisConfig(fam, n, **kw)
        except ValueError:
            continue
        rep = run_gate(cfg)
        if rep.ok:
            out.append((lab, cfg))
    return out


def cubic_basis_for(n: int, a: float = -1.0, b: float = 1.0) -> BSplineBasis:
    """Внешний кубический ориентир с УРАВНЕННЫМ бюджетом (проектное решение, уровень 2).

    G + k = n + 2 при k = 3  =>  G = n - 1: число коэффициентов на ребро
    совпадает с минимально-сплайновым (n + 2).
    """
    return BSplineBasis(grid_size=n - 1, order=3, a=a, b=b)


# ==========================================================================
#  Потолок без обучения для многомерных задач при L = 1
# ==========================================================================

@dataclass
class CeilingOut:
    """Потолок (нижняя граница ошибки) архитектуры при исключённой оптимизации."""
    label: str
    n: int
    n_params: int
    rmse: float
    linf: float
    cond: float
    kind: str          # 'exact-L1' | 'arch-L1' | 'partial-L2'
    note: str = ""


def grid_points(d: int, n_pts: int, seed: int) -> Tensor:
    """Точки выборки в [-1,1]^d (рабочий отрезок edge-function, A6)."""
    gen = torch.Generator().manual_seed(seed)
    return 2.0 * torch.rand(n_pts, d, generator=gen) - 1.0


def _design_L1(design_1d: Callable[[Tensor], Tensor], x: Tensor) -> Tensor:
    """Блочная матрица плана однослойной KAN: [W(x_1) | W(x_2) | ... | W(x_d)].

    Вход : x -- (N, d) точки из [-1,1]^d.
    Выход: (N, d*n_basis).
    """
    blocks = [design_1d(x[:, p]) for p in range(x.shape[1])]
    return torch.cat(blocks, dim=-1)


def joint_lsq_L1(design_1d: Callable[[Tensor], Tensor],
                 target,
                 label: str,
                 n: int,
                 n_fit: int = 20000,
                 n_eval: int = 40000,
                 seed_fit: int = 4041,
                 seed_eval: int = 9091) -> CeilingOut:
    """Потолок однослойной KAN [d, 1] БЕЗ обучения (расширение E0 на d > 1).

    Решается ЛИНЕЙНАЯ задача
        min_c || f(x) - sum_p sum_j c_{p,j} omega_j(x_p) ||_2 ,
    поскольку выход однослойной сети линеен по всем коэффициентам сразу.
    Оптимизация исключена по построению, поэтому результат характеризует
    именно БАЗИС, а не процедуру обучения.

    Ошибка считается на НЕЗАВИСИМОЙ выборке (другой seed), иначе измерялась
    бы невязка подгонки.

    kind:
      'exact-L1' -- цель аддитивна: L = 1 представляет структуру, значение
                    есть потолок ЗАДАЧИ;
      'arch-L1'  -- цель не аддитивна: значение есть потолок ОДНОСЛОЙНОЙ
                    архитектуры (нижняя граница для L = 1), но не задачи.
    """
    d = target.d
    with torch.no_grad():
        x_fit = grid_points(d, n_fit, seed_fit)
        A = _design_L1(design_1d, x_fit)
        y = target((x_fit + 1.0) / 2.0)
        sol = torch.linalg.lstsq(A, y.unsqueeze(-1), driver="gelsd")
        c = sol.solution.squeeze(-1)
        try:
            cond = float(torch.linalg.cond(A))
        except Exception:
            cond = float("inf")

        x_ev = grid_points(d, n_eval, seed_eval)
        resid = (_design_L1(design_1d, x_ev) @ c) - target((x_ev + 1.0) / 2.0)
        rmse = float(torch.sqrt((resid ** 2).mean()))
        linf = float(resid.abs().max())

    kind = "exact-L1" if target.structure == "additive" else "arch-L1"
    return CeilingOut(label, n, A.shape[-1], rmse, linf, cond, kind)


def partial_ceiling_last_layer(model, target, n_pts: int = 20000,
                               seed: int = 5051) -> float:
    """ЧАСТИЧНЫЙ потолок для L >= 2: НК по последнему слою при фиксированных
    внутренних слоях (обученных или инициализированных).

    ЭТО НЕ ПОТОЛОК ЗАДАЧИ. При L >= 2 сеть нелинейна по коэффициентам, и
    точного потолка не существует; величина является лишь верхней оценкой
    достижимого при данных внутренних слоях. Используется только как
    диагностика «добрало ли обучение последний слой», а НЕ как характеристика
    базиса. Ограничение зафиксировано в отчёте.
    """
    d = target.d
    with torch.no_grad():
        x = grid_points(d, n_pts, seed)
        z = x
        for lay in list(model.layers)[:-1]:
            z = lay(z)
        last = list(model.layers)[-1]
        # Признаки последнего слоя: значения базиса на входах z.
        W = last.basis.basis(z.reshape(-1)) if hasattr(last, "basis") else None
        if W is None:
            return float("nan")
        n_in = z.shape[-1]
        W = W.reshape(z.shape[0], n_in, -1).reshape(z.shape[0], -1)
        y = target((x + 1.0) / 2.0)
        sol = torch.linalg.lstsq(W, y.unsqueeze(-1), driver="gelsd")
        resid = (W @ sol.solution.squeeze(-1)) - y
        return float(torch.sqrt((resid ** 2).mean()))


def identity_cost(design_1d: Callable[[Tensor], Tensor],
                  a: float = -1.0, b: float = 1.0,
                  n_fit: int = 8001, n_eval: int = 20011) -> float:
    """Ошибка наилучшего приближения ТОЖДЕСТВА g(t) = t в данном базисе.

    Прямое измерение «штрафа непредставимости тождества» (L5b, решение):
    для phi^B величина равна машинному нулю, для T/H строго положительна.
    Измеряется линейным НК, то есть без какого-либо обучения.

    Нормируется на ||t||_2 на [a,b], чтобы величина была относительной и
    сопоставимой между отрезками.
    """
    with torch.no_grad():
        t = torch.linspace(a, b, n_fit)
        A = design_1d(t)
        sol = torch.linalg.lstsq(A, t.unsqueeze(-1), driver="gelsd")
        c = sol.solution.squeeze(-1)
        te = torch.linspace(a, b, n_eval)
        resid = (design_1d(te) @ c) - te
        return float(torch.sqrt((resid ** 2).mean())
                     / torch.sqrt((te ** 2).mean()))


# ==========================================================================
#  Сопоставление обученных edge-functions с известными компонентами (E6)
# ==========================================================================

def affine_match(g: Tensor, f: Tensor) -> Tuple[float, float, float, float]:
    """Согласие g с f С ТОЧНОСТЬЮ ДО АФФИННОГО ПРЕОБРАЗОВАНИЯ.

    ЗАЧЕМ аффинная свобода. KAN определена с точностью до перераспределения
    масштабов между слоями: если внутреннее ребро умножить на alpha, а внешнее
    разделить на alpha, сеть не изменится. Прямое сравнение g с f поэтому дало
    бы ЛОЖНО ОТРИЦАТЕЛЬНЫЙ результат даже при идеально восстановленной
    структуре. Сдвиг также свободен: постоянную можно перенести между рёбрами
    одного слоя.

    Решается min_{alpha,beta} ||g - alpha f - beta||_2.

    Возвращает (r2, resid_rel, alpha, beta), где
      r2        -- доля дисперсии g, объяснённая аффинным образом f;
      resid_rel -- норма остатка, нормированная на СКО g (0 = точное совпадение,
                   1 = f не объясняет g вовсе).
    """
    g = g.reshape(-1).double()
    f = f.reshape(-1).double()
    A = torch.stack([f, torch.ones_like(f)], dim=-1)
    sol = torch.linalg.lstsq(A, g.unsqueeze(-1), driver="gelsd")
    coef = sol.solution.squeeze(-1)
    pred = A @ coef
    resid = g - pred
    var_g = float(((g - g.mean()) ** 2).sum())
    ss_res = float((resid ** 2).sum())
    r2 = 1.0 - ss_res / var_g if var_g > 0 else float("nan")
    sd_g = math.sqrt(var_g / max(1, g.numel() - 1))
    resid_rel = (math.sqrt(ss_res / max(1, g.numel() - 1)) / sd_g
                 if sd_g > 0 else float("nan"))
    return r2, resid_rel, float(coef[0]), float(coef[1])


# ==========================================================================
#  Обучение: единый протокол для всех вариантов (A7)
# ==========================================================================

# Единый протокол блока. lr = 1e-2 (дефолт `TrainConfig`), НЕ подбирается
# под клетки: подбор разрушил бы однофакторность (A7). Коллеги (блок E0-E2)
# зафиксировали, что при n >= 40 и длительном обучении Adam уходит от
# оптимума, поэтому здесь используются умеренные n и УСТОЙЧИВАЯ метрика --
# лучшая достигнутая ошибка (см. `run_training`).
DEFAULT_TRAIN = TrainConfig(epochs=3000, optimizer="adam", lr=1e-2,
                            n_train=3000, n_test=6000, log_every=0)


def make_model(label: str, cfg, widths: Sequence[int], use_base: bool,
               n: int, init: Optional[InitConfig] = None):
    """Модель по метке варианта: минимально-сплайновая либо внешний ориентир.

    Профиль ширин, флаг use_base и бюджет параметров одинаковы у всех
    вариантов (A7, проектное решение).
    """
    if label == "cubic":
        return BSplineKAN(widths, grid_size=n - 1, order=3,
                          use_base=use_base, sigma_c=0.1)
    return MinimalSplineKAN(widths, cfg, use_base=use_base, sigma_c=0.1,
                            init=init)


def run_training(model, target, train_cfg: TrainConfig, seed: int,
                 track_best: bool = True) -> Dict[str, float]:
    """Один запуск обучения с УСТОЙЧИВОЙ метрикой (лучшая достигнутая ошибка).

    ЗАЧЕМ лучшая, а не конечная. Коллеги (блок E0-E2, часть 5) установили:
    при приближении к оптимуму Adam может уходить от него, и ошибка РАСТЁТ с
    числом эпох (на harm1d x T_4 при n = 40: 1.6e-14 при 2000 эпох против
    2.7e-4 при 32000). Это ограничение протокола, а не свойство базиса: оно
    затрагивает все семейства симметрично. Конечная ошибка в таком режиме
    измеряет момент остановки, а не качество базиса.

    Метрика вычисляется на НЕЗАВИСИМОЙ тестовой выборке. Отслеживание
    применяется ОДИНАКОВО ко всем вариантам, поэтому однофакторность
    сохраняется.
    """
    data = make_dataset(target, train_cfg)
    x_tr, y_tr, x_te, y_te = data

    if not track_best:
        res = train_model(model, data, train_cfg, init_seed=seed)
        return {"rmse": res.rmse_test, "linf": res.linf_test,
                "seconds": res.seconds, "n_params": res.n_params}

    import time
    gen = torch.Generator().manual_seed(seed)
    model.reset_parameters(gen)
    if hasattr(model, "reset_clip_stats"):
        model.reset_clip_stats()
    opt = torch.optim.Adam(model.parameters(), lr=train_cfg.lr)

    best_rmse, best_linf = float("inf"), float("inf")
    t0 = time.perf_counter()
    check_every = 25
    for ep in range(train_cfg.epochs):
        opt.zero_grad(set_to_none=True)
        loss = ((model(x_tr).squeeze(-1) - y_tr) ** 2).mean()
        loss.backward()
        opt.step()
        if ep % check_every == 0 or ep == train_cfg.epochs - 1:
            with torch.no_grad():
                r = model(x_te).squeeze(-1) - y_te
                rm = float(torch.sqrt((r ** 2).mean()))
                if rm < best_rmse:
                    best_rmse = rm
                    best_linf = float(r.abs().max())
    seconds = time.perf_counter() - t0
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"rmse": best_rmse, "linf": best_linf,
            "seconds": seconds, "n_params": n_params}


# ==========================================================================
#  Утилиты отчёта
# ==========================================================================

def safe_ratio(num: float, den: float, floor: float = EPS_FLOOR) -> float:
    """Отношение ошибок с порогом машинной точности (A10).

    Без порога отношение считается по шумовому знаменателю: в родственной работы
    это давало «выигрыш» в несколько порядков там, где обе величины были на
    уровне 1e-14 и различие смысла не имело.
    """
    if math.isnan(num) or math.isnan(den):
        return float("nan")
    return max(num, floor) / max(den, floor)


def fmt(x: Optional[float], width: int = 9) -> str:
    """Единое форматирование чисел в таблицах."""
    if x is None:
        return "—".rjust(width)
    if isinstance(x, float) and math.isnan(x):
        return "nan".rjust(width)
    return f"{x:.2e}".rjust(width)
