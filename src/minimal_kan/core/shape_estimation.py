#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Оценка параметра формы из данных: обучаемый γ/κ и двухэтапная оценка.

Библиотечный код. Реализует проектное решение
в ответ на замечание внешнего рецензента.

------------------------------------------------------------------------------
ЗАМЕЧАНИЕ РЕЦЕНЗЕНТА (дословно, ради точности адресации)
------------------------------------------------------------------------------
> «откуда пользователь знает γ или κ? ... самый мощный режим метода требует
> заранее практически знать функциональную форму искомой зависимости. Если я
> уже знаю, что цель — sin(8x), выигрыш от выбора пространства, содержащего
> sin(8x), довольно ожидаем. Поэтому эксперимент с ОБУЧАЕМЫМ параметром формы
> для меня был бы не "future work", а почти обязательной частью сильной версии
> paper. Он отвечает на вопрос, является ли это реально применимым inductive
> bias или просто oracle experiment.»

Замечание разделяется на ДВА РАЗНЫХ вопроса, которые смешивать нельзя:

  (Q1) «можно ли ИЗВЛЕЧЬ параметр формы из данных?» — вопрос о том, содержит
       ли обучающая выборка информацию о γ. Отвечает `two_stage_estimate`
       (скан/уточнение по ВАЛИДАЦИОННОЙ выборке, ответ не используется).
  (Q2) «сходится ли СОВМЕСТНАЯ оптимизация (γ и коэффициенты вместе)?» —
       вопрос об оптимизационном ландшафте. Отвечает `TrainableShapeKAN`.

Ответ на (Q1) может быть положительным при отрицательном (Q2) и наоборот;
поэтому реализованы оба режима, а не один «обучаемый γ».

------------------------------------------------------------------------------
ПРОБЛЕМА 1: КЭШ ДОЛЖЕН БЫТЬ ЧАСТЬЮ ГРАФА
------------------------------------------------------------------------------
Предвычисленные d_j, a_j^N и знаменатели зависят от параметров формы. При
обучаемом γ кэш обязан перестраиваться на каждом шаге ВНУТРИ графа
автодифференцирования.

Механизм в реализации: `BasisConfig.trainable_shape=True` включает
`MinimalSplineBasis.recompute_cache`, и `_cache()` вызывает `_build_cache()`
заново вместо чтения буферов (требование D-3 контракта §7). В цепочке
s → d_j → a_j^N → ω_j нет `.detach()`/`.item()`/округлений. Единственный
`no_grad` — вычисление ЦЕЛОЧИСЛЕННОГО индекса интервала и счётчики клиппинга,
что градиент по s не затрагивает.

Проверка целостности пути — `verify_gradient_path` ниже: сверка autograd с
центральной разностью на функционале Σ_{j,t} ω_j² (проверка D-4′).
ЛИНЕЙНЫЕ функционалы с равными весами для этого НЕПРИГОДНЫ: Σ_j ω_j ≡ 1 и
Σ_t ω_j ≡ const не зависят от γ, поэтому их градиент точно нулевой ПРИ
КОРРЕКТНОЙ реализации (дефект D-12-6).

------------------------------------------------------------------------------
ПРОБЛЕМА 2: ОБЛАСТЬ ВЫРОЖДЕНИЯ И ВЫБОР РЕПАРАМЕТРИЗАЦИИ
------------------------------------------------------------------------------
Свободное обучение γ может увести конфигурацию в область, где базис не
существует численно:
  * γh ∈ πZ — вырождение знаменателей (T): при γh = π разрушается
    воспроизведение порождающей и C¹-склейка, при γh = 2π получается nan;
  * γh → 0 — вычислительное вырождение (катастрофическое сокращение);
  * κh ≳ 3 — потеря значности у H даже со сдвигом начала координат.

РАССМОТРЕННЫЕ ВАРИАНТЫ:
  (а) свободный γ + штраф за выход из диапазона — область всё равно
      достижима на промежуточных шагах, а внутри неё градиент бессмыслен
      (nan), то есть штраф не защищает;
  (б) проекция (clamp) после каждого шага — недифференцируема на границе,
      градиент на границе нулевой, оптимизатор «залипает»;
  (в) ОГРАНИЧЕННАЯ РЕПАРАМЕТРИЗАЦИЯ (принято): обучается неограниченный
      θ ∈ R, а безразмерный параметр получается как
          γh = m + (M − m)·sigmoid(θ),   0 < m < M < π,
      где [m, M] — рабочий диапазон из [внутр. документ] §6.

ОБОСНОВАНИЕ ВЫБОРА (в): область вырождения становится НЕДОСТИЖИМОЙ
ПО ПОСТРОЕНИЮ, а не контролируемой проверками. Отображение гладкое и
строго монотонное, поэтому (1) градиент по θ существует всюду и нигде не
обнуляется искусственно, (2) gate не может быть нарушен в ходе обучения,
(3) сохраняется требование D-1 контракта — нет ветвлений по значению s.

Цена, которую надо назвать честно: у sigmoid градиент затухает при |θ| ≫ 1,
поэтому вблизи границ диапазона обучение замедляется. Это НЕ маскируется —
`ShapeTrajectory` логирует близость к границе (`edge_fraction`), и если
оптимум лежит на границе, отчёт это покажет.

ВАЖНО: репараметризация задаётся через БЕЗРАЗМЕРНУЮ величину γh, а не через
γ. Причина — численное наблюдение §2.1 [внутр. документ]: величины
базиса зависят от γ и n только через произведение γh. Поэтому рабочий
диапазон в терминах γh не зависит от разрешения сетки, и одна и та же
репараметризация корректна при любом n.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from minimal_kan.core.gate import run_gate
from minimal_kan.core.init_schemes import InitConfig
from minimal_kan.core.kan_model import MinimalSplineKAN
from minimal_kan.core.minimal_spline_basis import (BasisConfig, GeneratingFunction,
                                  MinimalSplineBasis)

__all__ = ["ShapeRange", "BoundedShape", "ReparamTrigGenerating",
           "ReparamHyperbolicGenerating", "make_reparam_generating",
           "TrainableShapeKAN", "ShapeTrajectory", "verify_gradient_path",
           "two_stage_estimate", "TwoStageResult"]


# ==========================================================================
#  Рабочий диапазон и ограниченная репараметризация
# ==========================================================================

@dataclass(frozen=True)
class ShapeRange:
    """Рабочий диапазон БЕЗРАЗМЕРНОГО параметра формы (γh либо κh).

    Значения по умолчанию — из [внутр. документ] §6 (эмпирические,
    статус: численное наблюдение; float64, равномерная сетка, [-1,1]):
        T_γ  : γh ∈ [1e-2, 3.0];  вырождение при γh = πm
        H_κκ : κh ∈ [1e-2, 3.0];  отказ при κh ≈ 3.8

    Верхняя граница 3.0 строго внутри (0, π), поэтому область вырождения
    недостижима. Это консервативно и совпадает с решением контракта по
    неразрешённому конфликту о положении первого вырождения.
    """

    lo: float = 1e-2
    hi: float = 3.0

    def __post_init__(self):
        if not (0.0 < self.lo < self.hi):
            raise ValueError(f"требуется 0 < lo < hi, получено {self.lo}, {self.hi}")
        if self.hi >= torch.pi:
            raise ValueError(
                f"hi={self.hi} >= pi: диапазон включает вырождение γh = π. "
                "Расширение допустимо только после закрытия конфликта D-S6.")


class BoundedShape(nn.Module):
    """Неограниченный θ ∈ R  ->  безразмерный параметр в (lo, hi).

        value = lo + (hi - lo) * sigmoid(theta)

    Гладко, строго монотонно, значение НИКОГДА не покидает (lo, hi).
    Инициализация: θ подбирается так, чтобы value(θ₀) = `init_value`.
    """

    def __init__(self, init_value: float, rng: ShapeRange,
                 dtype: torch.dtype = torch.float64, trainable: bool = True):
        super().__init__()
        self.rng = rng
        if not (rng.lo < init_value < rng.hi):
            raise ValueError(
                f"начальное значение {init_value} вне рабочего диапазона "
                f"({rng.lo}, {rng.hi})")
        frac = (init_value - rng.lo) / (rng.hi - rng.lo)
        theta0 = torch.log(torch.tensor(frac / (1.0 - frac), dtype=dtype))
        if trainable:
            self.theta = nn.Parameter(theta0)
        else:
            self.register_buffer("theta", theta0)

    def forward(self) -> Tensor:
        """Текущее значение безразмерного параметра (дифференцируемо по θ)."""
        return self.rng.lo + (self.rng.hi - self.rng.lo) * torch.sigmoid(self.theta)

    def edge_proximity(self) -> float:
        """Близость к границе диапазона: 0 в центре, ->1 у любой из границ.

        Служит диагностикой затухания градиента sigmoid (цена варианта (в)).
        """
        v = float(self())
        mid = 0.5 * (self.rng.lo + self.rng.hi)
        half = 0.5 * (self.rng.hi - self.rng.lo)
        return abs(v - mid) / half


class ReparamTrigGenerating(GeneratingFunction):
    """phi^T(t) = (1, sin(γt), cos(γt))^T с ОГРАНИЧЕННЫМ обучаемым γ.

    Обучается θ; γ = value(θ) / h, где value ∈ (lo, hi) — безразмерное γh.
    Поэтому рабочий диапазон не зависит от разрешения сетки.
    """

    family = "T"
    shift_invariant = True

    def __init__(self, gamma_h_init: float, h: float, rng: ShapeRange,
                 dtype: torch.dtype = torch.float64, trainable: bool = True):
        super().__init__()
        self.h = float(h)
        self.bounded = BoundedShape(gamma_h_init, rng, dtype, trainable)

    @property
    def gamma(self) -> Tensor:
        """Текущая частота γ = (γh)/h — часть графа автодифференцирования."""
        return self.bounded() / self.h

    def phi(self, t: Tensor, deriv: int = 0) -> Tensor:
        g = self.gamma.to(dtype=t.dtype, device=t.device)
        gt = g * t
        s, c = torch.sin(gt), torch.cos(gt)
        zero = torch.zeros_like(t)
        if deriv == 0:
            return torch.stack([torch.ones_like(t), s, c], dim=-1)
        if deriv == 1:
            return torch.stack([zero, g * c, -g * s], dim=-1)
        if deriv == 2:
            return torch.stack([zero, -(g ** 2) * s, -(g ** 2) * c], dim=-1)
        raise ValueError(f"deriv must be 0, 1 or 2, got {deriv}")

    def shape_params(self) -> Dict[str, Tensor]:
        return {"gamma": self.gamma}


class ReparamHyperbolicGenerating(GeneratingFunction):
    """phi^H(t) = (1, sh(κt), ch(κt))^T с ОГРАНИЧЕННЫМ обучаемым κ.

    Реализован случай p = q = κ (экспоненциальное порождающее пространство,
    D5 замечание 2): только он инвариантен к сдвигу, а сдвиг ОБЯЗАТЕЛЕН для
    численной пригодности H (предупреждение W-2 контракта).

    Случай p != q как обучаемый НЕ реализован намеренно: там сдвиг запрещён
    (W-3), а без сдвига рабочий диапазон ограничен абсолютным κ|b| ≲ 5 и
    пространство не инвариантно к сдвигу, поэтому безразмерная
    репараметризация через κh некорректна. См. L-18.
    """

    family = "H"
    shift_invariant = True

    def __init__(self, kappa_h_init: float, h: float, rng: ShapeRange,
                 dtype: torch.dtype = torch.float64, trainable: bool = True):
        super().__init__()
        self.h = float(h)
        self.bounded = BoundedShape(kappa_h_init, rng, dtype, trainable)

    @property
    def kappa(self) -> Tensor:
        return self.bounded() / self.h

    def phi(self, t: Tensor, deriv: int = 0) -> Tensor:
        k = self.kappa.to(dtype=t.dtype, device=t.device)
        kt = k * t
        sh, ch = torch.sinh(kt), torch.cosh(kt)
        zero = torch.zeros_like(t)
        if deriv == 0:
            return torch.stack([torch.ones_like(t), sh, ch], dim=-1)
        if deriv == 1:
            return torch.stack([zero, k * ch, k * sh], dim=-1)
        if deriv == 2:
            return torch.stack([zero, (k ** 2) * sh, (k ** 2) * ch], dim=-1)
        raise ValueError(f"deriv must be 0, 1 or 2, got {deriv}")

    def shape_params(self) -> Dict[str, Tensor]:
        return {"p": self.kappa, "q": self.kappa}


def make_reparam_generating(cfg: BasisConfig, rng: Optional[ShapeRange] = None,
                            trainable: bool = True) -> GeneratingFunction:
    """Построить порождающую с ограниченным обучаемым параметром формы.

    Начальное значение берётся из `cfg` (γ либо p=q) и переводится в
    безразмерную величину умножением на h.
    """
    rng = rng or ShapeRange()
    h = cfg.h
    if cfg.family == "T":
        return ReparamTrigGenerating(cfg.gamma * h, h, rng, cfg.dtype, trainable)
    if cfg.family == "H":
        if cfg.p != cfg.q:
            raise ValueError(
                "обучаемый параметр формы реализован только для H_{κ,κ} (p == q): "
                "при p != q сдвиг запрещён (W-3), а без сдвига безразмерная "
                "репараметризация через κh некорректна (см. L-18)")
        return ReparamHyperbolicGenerating(cfg.p * h, h, rng, cfg.dtype, trainable)
    raise ValueError(f"family={cfg.family!r} не имеет параметров формы")


# ==========================================================================
#  Проверка целостности пути градиента
# ==========================================================================

def verify_gradient_path(cfg: BasisConfig,
                         rng: Optional[ShapeRange] = None,
                         eps: float = 1e-6) -> Dict[str, float]:
    """Проверить, что путь градиента по параметру формы НЕ РАЗОРВАН.

    Функционал F = Σ_{j,t} ω_j(t)² — проверка D-4′. Линейные функционалы с
    равными весами непригодны (вырождены, дефект D-12-6).

    Проверяется сквозной путь θ → γ → d_j → a_j^N → ω_j → F, включая
    ПЕРЕСБОРКУ КЭША внутри графа: сверка autograd с центральной разностью
    по θ (а не по γ), то есть через ту же репараметризацию, что при обучении.

    Выход: {'grad', 'fd', 'rel_err', 'cache_in_graph', 'passes'}.
    """
    rng = rng or ShapeRange()
    tcfg = cfg.with_(trainable_shape=True)

    def build(theta_delta: float = 0.0):
        gen = make_reparam_generating(cfg, rng, trainable=True)
        if theta_delta:
            with torch.no_grad():
                gen.bounded.theta += theta_delta
        return MinimalSplineBasis(tcfg, gen), gen

    b, gen = build()
    h = cfg.h
    t = torch.tensor([cfg.a + h * (k + f) for k in range(cfg.n)
                      for f in (0.17, 0.51, 0.83)], dtype=cfg.dtype)

    cache_in_graph = bool(b.recompute_cache and b._cache()["inv_L"].requires_grad)

    F = (b.basis(t) ** 2).sum()
    grad = float(torch.autograd.grad(F, gen.bounded.theta)[0])

    def val(d):
        bb, _ = build(d)
        with torch.no_grad():
            return float((bb.basis(t) ** 2).sum())

    fd = (val(eps) - val(-eps)) / (2 * eps)
    rel = abs(fd - grad) / max(1.0, abs(fd))
    return {"grad": grad, "fd": fd, "rel_err": rel,
            "cache_in_graph": float(cache_in_graph),
            "passes": float(bool(cache_in_graph and abs(grad) > 1e-9
                                 and rel < 1e-5))}


# ==========================================================================
#  Совместная оптимизация: сеть с обучаемым параметром формы
# ==========================================================================

@dataclass
class ShapeTrajectory:
    """Траектория параметра формы в ходе обучения (обязательна к логированию).

    Поля:
      steps         : номера шагов;
      values        : значение БЕЗРАЗМЕРНОГО параметра (γh или κh);
      physical      : физическое значение (γ или κ);
      edge          : близость к границе диапазона (0 центр .. 1 граница);
      loss          : значение функции потерь.
    """

    steps: List[int] = field(default_factory=list)
    values: List[float] = field(default_factory=list)
    physical: List[float] = field(default_factory=list)
    edge: List[float] = field(default_factory=list)
    loss: List[float] = field(default_factory=list)

    def record(self, step: int, value: float, physical: float,
               edge: float, loss: float) -> None:
        self.steps.append(step)
        self.values.append(value)
        self.physical.append(physical)
        self.edge.append(edge)
        self.loss.append(loss)

    def edge_fraction(self, thr: float = 0.95) -> float:
        """Доля шагов, на которых параметр был у границы диапазона.

        Большое значение означает, что оптимум, вероятно, лежит ВНЕ рабочего
        диапазона, и результат ограничен репараметризацией, а не данными.
        Обязательно к отчёту (иначе ограничение выглядело бы как результат).
        """
        if not self.edge:
            return 0.0
        return sum(1 for e in self.edge if e >= thr) / len(self.edge)

    def final(self) -> Tuple[float, float]:
        """(безразмерное значение, физическое значение) на последнем шаге."""
        return (self.values[-1], self.physical[-1]) if self.values else (float("nan"),) * 2


class TrainableShapeKAN(nn.Module):
    """KAN с ОБУЧАЕМЫМ параметром формы, общим для всей сети.

    Отвечает на вопрос (Q2): сходится ли совместная оптимизация γ и
    коэффициентов. Параметр формы ОДИН на всю сеть (не по ребру): именно так
    он трактуется в постановке как гиперпараметр порождающего пространства,
    и это сохраняет сопоставимость бюджета с фиксированным вариантом
    (различие ровно в ОДНОМ дополнительном скаляре).

    Бюджет: n_out·n_in·(n+2) коэффициентов + 1 параметр формы (θ).
    """

    def __init__(self, widths: Sequence[int], cfg: BasisConfig,
                 rng: Optional[ShapeRange] = None,
                 use_base: bool = False, sigma_c: float = 0.1,
                 init: Optional[InitConfig] = None):
        super().__init__()
        self.rng = rng or ShapeRange()
        self.gen = make_reparam_generating(cfg, self.rng, trainable=True)
        self.cfg = cfg.with_(trainable_shape=True)
        # Один общий базис на все слои: сетка, отрезок и порождающая общие
        # (решение D-1 [внутр. документ]), кэш пересобирается в графе.
        self.basis = MinimalSplineBasis(self.cfg, self.gen)
        self.net = MinimalSplineKAN(widths, self.cfg, use_base=use_base,
                                    sigma_c=sigma_c, share_basis=False,
                                    init=init)
        for lay in self.net.layers:
            lay.basis = self.basis
        self.widths = list(widths)

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)

    def reset_parameters(self, generator: Optional[torch.Generator] = None) -> None:
        self.net.reset_parameters(generator)

    def shape_value(self) -> Tuple[float, float]:
        """(безразмерный параметр γh/κh, физический γ/κ)."""
        return float(self.gen.bounded()), float(
            self.gen.gamma if self.cfg.family == "T" else self.gen.kappa)

    def n_trainable(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def clip_fractions(self) -> Dict[str, float]:
        return {"shared": self.basis.clip_fraction()}

    def reset_clip_stats(self) -> None:
        self.basis.reset_clip_stats()


# ==========================================================================
#  Двухэтапная оценка: извлечь параметр из данных, НЕ зная ответа
# ==========================================================================

@dataclass
class TwoStageResult:
    """Результат двухэтапной оценки параметра формы.

    Поля:
      best_value   : выбранное безразмерное значение (γh либо κh);
      best_physical: выбранное физическое значение (γ либо κ);
      scan         : [(значение, ошибка на ВАЛИДАЦИИ)] — полная кривая;
      val_error    : ошибка на валидации при выбранном значении;
      rejected     : значения, отсеянные gate'ом (A3);
      n_evals      : число обученных/решённых задач (стоимость оценки).
    """

    best_value: float
    best_physical: float
    scan: List[Tuple[float, float]]
    val_error: float
    rejected: List[float] = field(default_factory=list)
    n_evals: int = 0

    def __str__(self) -> str:
        return (f"[2-stage] выбрано γh/κh={self.best_value:.4f} "
                f"(физ. {self.best_physical:.4f}), ошибка на валидации "
                f"{self.val_error:.4e}, оценок {self.n_evals}, "
                f"отсеяно gate'ом {len(self.rejected)}")


def two_stage_estimate(family: str,
                       n: int,
                       fit_fn: Callable[[BasisConfig], float],
                       a: float = -1.0,
                       b: float = 1.0,
                       rng: Optional[ShapeRange] = None,
                       n_scan: int = 40,
                       refine_rounds: int = 2) -> TwoStageResult:
    """ЭТАП 1: оценить параметр формы по данным, НЕ используя ответ.

    Отвечает на вопрос (Q1): содержит ли обучающая выборка информацию о γ.
    Это СЛАБЫЙ и ЧЕСТНЫЙ режим: никакого знания аналитической формы цели не
    требуется, перебираются только допустимые значения γh.

    Вход :
      family  -- 'T' | 'H';
      n       -- разрешение сетки;
      fit_fn  -- функция, которая по BasisConfig обучает/решает задачу и
                 возвращает ошибку на ВАЛИДАЦИОННОЙ выборке. Вызывающий код
                 ОБЯЗАН передавать валидационную, а НЕ тестовую ошибку:
                 иначе выбор γ использует тестовые данные и все последующие
                 тестовые числа теряют смысл. Разделение выборок — за
                 вызывающим кодом;
      n_scan  -- число точек грубого скана по логарифмической шкале γh;
      refine_rounds -- число раундов локального уточнения вокруг минимума.
    Выход: TwoStageResult.

    Логарифмическая шкала для грубого скана выбрана потому, что рабочий
    диапазон занимает больше двух порядков (1e-2 .. 3.0), и равномерный скан
    почти не разрешал бы малые значения.

    ЭТАП 2 (за вызывающим кодом): зафиксировать найденное значение и обучить
    коэффициенты обычным протоколом. Здесь не выполняется, чтобы этап 2
    подчинялся тому же харнессу, что и все остальные конфигурации (A7).
    """
    rng = rng or ShapeRange()
    h = (b - a) / n

    def make(v: float) -> BasisConfig:
        phys = v / h
        if family == "T":
            return BasisConfig("T", n=n, a=a, b=b, gamma=phys)
        if family == "H":
            return BasisConfig("H", n=n, a=a, b=b, p=phys, q=phys)
        raise ValueError(f"family={family!r} не имеет параметров формы")

    scan: List[Tuple[float, float]] = []
    rejected: List[float] = []
    n_evals = 0

    def evaluate(vals: Sequence[float]) -> None:
        nonlocal n_evals
        for v in vals:
            if not (rng.lo <= v <= rng.hi):
                continue
            cfg = make(v)
            if not run_gate(cfg).ok:          # A3: отсев с фиксацией
                rejected.append(v)
                continue
            scan.append((v, float(fit_fn(cfg))))
            n_evals += 1

    grid = torch.logspace(torch.log10(torch.tensor(rng.lo)),
                          torch.log10(torch.tensor(rng.hi)), n_scan,
                          dtype=torch.float64).tolist()
    evaluate(grid)
    if not scan:
        raise RuntimeError("ни одна конфигурация не прошла gate: оценка невозможна")

    for _ in range(refine_rounds):
        scan.sort(key=lambda p: p[1])
        v0 = scan[0][0]
        span = max(v0 * 0.25, 1e-3)
        evaluate(torch.linspace(max(rng.lo, v0 - span),
                                min(rng.hi, v0 + span), 9,
                                dtype=torch.float64).tolist())

    scan.sort(key=lambda p: p[1])
    best_v, best_e = scan[0]
    return TwoStageResult(best_value=best_v, best_physical=best_v / h,
                          scan=sorted(scan, key=lambda p: p[0]),
                          val_error=best_e, rejected=rejected, n_evals=n_evals)
