#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Общий тренировочный харнесс: гарантия идентичности условий сравнения.

Библиотечный код. Реализует §3 docs/implementation-notes.md
(вычислительная формулировка) и предположение A7.

------------------------------------------------------------------------------
A7 -- ЦЕНТРАЛЬНОЕ ТРЕБОВАНИЕ ЭТОГО МОДУЛЯ
------------------------------------------------------------------------------
При сравнении вариантов порождающей G обязаны совпадать: топология (L,(N_l));
разрешение n и сетка X; отрезок [a,b]; схема инициализации; оптимизатор и его
гиперпараметры; число эпох и критерий остановки; обучающая и тестовая выборки;
число независимых запусков и множество seed'ов.

Последствие нарушения A7 (docs/implementation-notes.md): ПОЛНАЯ УТРАТА ВАЛИДНОСТИ
основного вывода работы. Поэтому здесь идентичность обеспечивается не
дисциплиной вызывающего кода, а СТРУКТУРНО:

  * данные генерируются из `data_seed`, НЕ зависящего от варианта G:
    одна и та же выборка подаётся всем вариантам;
  * инициализация ведётся из отдельного `init_seed` через выделенный
    `torch.Generator`, поэтому последовательность случайных чисел не зависит
    от того, сколько операций выполнил тот или иной вариант;
  * `TrainConfig` -- единый объект, разделяемый всеми вариантами; функция
    `compare_families` принимает ОДИН экземпляр и не позволяет задать разные
    настройки разным семействам.

------------------------------------------------------------------------------
ЗАФИКСИРОВАННЫЕ РАБОЧИЕ ДОПУЩЕНИЯ (открытые вопросы постановки)
------------------------------------------------------------------------------
  A-4  критерий остановки: ФИКСИРОВАННОЕ число эпох, одинаковое для всех G,
       с логированием полной кривой обучения. Early stopping ввёл бы
       зависимость от валидационной выборки и усложнил сопоставимость.
  P-5  размер выборки и режим батча: полный батч по умолчанию (детерминизм,
       отсутствие шума мини-батчей как дополнительного фактора).
  A10  порог машинной точности при вычислении отношений ошибок -- НЕ
       применяется здесь; это обязанность анализирующего кода (эксперименты),
       т.к. зависит от способа агрегирования.

Все три подлежат подтверждению скрипты экспериментов (планирование экспериментов).
Реализация НЕ подтверждает собственную корректность (независимая валидация).
"""

from __future__ import annotations

import platform
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
from torch import Tensor

from minimal_kan.core.gate import GateReport, run_gate
from minimal_kan.core.kan_model import MinimalSplineKAN
from minimal_kan.core.minimal_spline_basis import BasisConfig, runtime_checks
from minimal_kan.core.targets import TargetFunction

__all__ = ["TrainConfig", "TrainResult", "count_parameters", "make_dataset",
           "train_model", "compare_families", "environment_info", "set_determinism"]


# ==========================================================================
#  Детерминизм и окружение
# ==========================================================================

def set_determinism(seed: int) -> None:
    """Зафиксировать источники недетерминизма (docs/implementation-notes.md, TP-11).

    `use_deterministic_algorithms` включается в режиме warn_only: часть
    операций PyTorch не имеет детерминированной реализации, и жёсткий режим
    приводил бы к отказу вместо предупреждения. Фактическая воспроизводимость
    проверяется тестом TP-11 (два запуска с одним seed дают идентичный
    результат), а не самим фактом вызова этой функции.
    """
    torch.manual_seed(seed)
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


def environment_info() -> Dict[str, str]:
    """Сведения об окружении для лога запуска (docs/implementation-notes.md)."""
    return {
        "torch": torch.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "threads": str(torch.get_num_threads()),
    }


def count_parameters(model: torch.nn.Module) -> int:
    """Число обучаемых параметров модели (TP-10).

    Бюджет параметров ОБЯЗАН совпадать между вариантами порождающей при
    одинаковых топологии и разрешении — структурное следствие D10/Q7.
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ==========================================================================
#  Конфигурация обучения
# ==========================================================================

@dataclass(frozen=True)
class TrainConfig:
    """Протокол обучения, ЕДИНЫЙ для всех сравниваемых вариантов (A7).

    Поля:
      epochs        : число шагов оптимизации (критерий остановки, A-4);
      optimizer     : 'adam' | 'lbfgs';
      lr            : шаг обучения;
      batch_size    : None => полный батч (P-5);
      n_train/n_test: размеры выборок;
      data_seed     : seed генерации данных (общий для всех вариантов);
      init_seed     : seed инициализации параметров;
      dtype         : torch.float64 (согласовано с W-4);
      log_every     : шаг логирования кривой обучения (0 => не логировать);
      grad_clip     : порог обрезки нормы градиента (None => не применять).

    Замечание об lr: одинаковый lr для всех G — это и есть содержание A7,
    но одновременно источник конкурирующего объяснения R-A3 (одинаковый lr
    может быть неодинаково удачен). Именно поэтому обязателен эксперимент E0
    (`lsq_fit.py`), измеряющий базис БЕЗ оптимизации.
    """

    epochs: int = 2000
    optimizer: str = "adam"
    lr: float = 1e-2
    batch_size: Optional[int] = None
    n_train: int = 1000
    n_test: int = 2000
    data_seed: int = 20240101
    init_seed: int = 1
    dtype: torch.dtype = torch.float64
    log_every: int = 100
    grad_clip: Optional[float] = None

    def describe(self) -> str:
        return (f"epochs={self.epochs} opt={self.optimizer} lr={self.lr:g} "
                f"batch={'full' if self.batch_size is None else self.batch_size} "
                f"n_train={self.n_train} n_test={self.n_test} "
                f"data_seed={self.data_seed} init_seed={self.init_seed}")


@dataclass
class TrainResult:
    """Результат одного запуска обучения.

    Поля:
      family/basis_config : какой вариант порождающей и с какими параметрами;
      n_params            : число обучаемых параметров (TP-10);
      rmse_test           : ОСНОВНАЯ метрика (A9);
      linf_test           : контрольная равномерная ошибка (A9);
      rmse_train          : ошибка на обучающей выборке (диагностика);
      history             : кривая обучения [(эпоха, train loss)];
      seconds             : время обучения (RQ6, вход в E3);
      clip_fractions      : доли клиппинга по слоям (A6/TP-12);
      gate                : отчёт gate (A3);
      init_seed           : seed запуска (для отчёта о разбросе).
    """

    family: str
    basis_config: str
    n_params: int
    rmse_test: float
    linf_test: float
    rmse_train: float
    history: List[Tuple[int, float]]
    seconds: float
    clip_fractions: Dict[str, float]
    gate_ok: bool
    init_seed: int
    note: str = ""

    def __str__(self) -> str:
        return (f"[{self.family}] {self.basis_config} | params={self.n_params} "
                f"rmse={self.rmse_test:.4e} linf={self.linf_test:.4e} "
                f"t={self.seconds:.2f}s seed={self.init_seed}"
                + ("" if self.gate_ok else "  (GATE REJECT)")
                + (f"  {self.note}" if self.note else ""))


# ==========================================================================
#  Данные
# ==========================================================================

def make_dataset(target: TargetFunction, cfg: TrainConfig
                 ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Сгенерировать обучающую и тестовую выборки.

    Вход : target -- модельная целевая функция (`targets.py`);
           cfg    -- протокол обучения.
    Выход: (x_train, y_train, x_test, y_test); входы масштабированы в [-1,1].

    A7/A9: выборки зависят ТОЛЬКО от `data_seed` и НЕ зависят от варианта
    порождающей — один и тот же набор подаётся всем вариантам. Тестовая
    выборка независима от обучающей.

    Масштабирование: цель определена на [0,1]^d, рабочий отрезок
    edge-function [-1,1] (A6), поэтому вход подаётся как u = 2x - 1.
    """
    g = torch.Generator().manual_seed(cfg.data_seed)
    x_tr = torch.rand(cfg.n_train, target.d, generator=g, dtype=cfg.dtype)
    x_te = torch.rand(cfg.n_test, target.d, generator=g, dtype=cfg.dtype)
    y_tr = target(x_tr)
    y_te = target(x_te)
    return 2.0 * x_tr - 1.0, y_tr, 2.0 * x_te - 1.0, y_te


# ==========================================================================
#  Обучение
# ==========================================================================

def train_model(model: MinimalSplineKAN,
                data: Tuple[Tensor, Tensor, Tensor, Tensor],
                cfg: TrainConfig,
                init_seed: Optional[int] = None,
                gate_report: Optional[GateReport] = None) -> TrainResult:
    """Обучить модель по единому протоколу (A7).

    Вход : model -- минимально-сплайновая KAN-сеть;
           data  -- (x_train, y_train, x_test, y_test) из `make_dataset`;
           cfg   -- протокол обучения (ОДИН и тот же для всех вариантов);
           init_seed -- seed инициализации (по умолчанию cfg.init_seed);
           gate_report -- результат gate (если уже вычислен).
    Выход: TrainResult.

    Инициализация выполняется здесь через ВЫДЕЛЕННЫЙ генератор, поэтому она
    зависит только от init_seed и не зависит от истории вызовов RNG. Это
    существенно: иначе порядок перебора вариантов влиял бы на инициализацию
    и A7 нарушалось бы незаметно.
    """
    x_tr, y_tr, x_te, y_te = data
    seed = cfg.init_seed if init_seed is None else init_seed

    gen = torch.Generator().manual_seed(seed)
    model.reset_parameters(gen)
    model.reset_clip_stats()

    if cfg.optimizer == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    elif cfg.optimizer == "lbfgs":
        opt = torch.optim.LBFGS(model.parameters(), lr=cfg.lr,
                                max_iter=20, history_size=50,
                                line_search_fn="strong_wolfe")
    else:
        raise ValueError(f"unknown optimizer {cfg.optimizer!r}")

    history: List[Tuple[int, float]] = []
    n = x_tr.shape[0]
    batch_gen = torch.Generator().manual_seed(seed + 977)

    t0 = time.perf_counter()
    model.train()
    for ep in range(cfg.epochs):
        if cfg.batch_size is None or cfg.batch_size >= n:
            xb, yb = x_tr, y_tr
        else:
            idx = torch.randint(0, n, (cfg.batch_size,), generator=batch_gen)
            xb, yb = x_tr[idx], y_tr[idx]

        def closure():
            opt.zero_grad(set_to_none=True)
            loss = ((model(xb).squeeze(-1) - yb) ** 2).mean()
            loss.backward()
            if cfg.grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            return loss

        if cfg.optimizer == "lbfgs":
            loss = opt.step(closure)
        else:
            loss = closure()
            opt.step()

        if cfg.log_every and (ep % cfg.log_every == 0 or ep == cfg.epochs - 1):
            history.append((ep, float(loss)))
    seconds = time.perf_counter() - t0

    model.eval()
    with torch.no_grad():
        r_tr = model(x_tr).squeeze(-1) - y_tr
        r_te = model(x_te).squeeze(-1) - y_te
        rmse_tr = float(torch.sqrt((r_tr ** 2).mean()))
        rmse_te = float(torch.sqrt((r_te ** 2).mean()))
        linf_te = float(r_te.abs().max())

    return TrainResult(
        family=model.cfg.family,
        basis_config=model.cfg.describe(),
        n_params=count_parameters(model),
        rmse_test=rmse_te,
        linf_test=linf_te,
        rmse_train=rmse_tr,
        history=history,
        seconds=seconds,
        clip_fractions=model.clip_fractions(),
        gate_ok=True if gate_report is None else gate_report.ok,
        init_seed=seed,
    )


# ==========================================================================
#  Контролируемое сравнение вариантов порождающей
# ==========================================================================

def compare_families(target: TargetFunction,
                     basis_cfgs: Sequence[BasisConfig],
                     widths: Sequence[int],
                     train_cfg: TrainConfig,
                     seeds: Sequence[int] = (1, 2, 3),
                     use_base: bool = False,
                     sigma_c: float = 0.1,
                     skip_rejected: bool = True) -> List[TrainResult]:
    """Сравнить варианты порождающей на одной цели при ИДЕНТИЧНЫХ условиях.

    Вход :
      target     -- модельная целевая функция;
      basis_cfgs -- список конфигураций базиса (варианты G);
      widths     -- профиль ширин сети, ОДИН для всех вариантов (A7);
      train_cfg  -- протокол обучения, ОДИН для всех вариантов (A7);
      seeds      -- множество seed'ов инициализации, ОДНО для всех (A7);
      use_base   -- остаточный член silu, симметрично;
      skip_rejected -- не обучать конфигурации, не прошедшие gate (A3).
    Выход: список TrainResult (по одному на пару (конфигурация, seed)).

    Структурные гарантии A7, обеспечиваемые этой функцией:
      * `make_dataset` вызывается ОДИН раз -> одинаковые выборки;
      * `widths`, `train_cfg`, `seeds` -- единственные экземпляры, разделяемые
        всеми вариантами (нет возможности задать их по-разному);
      * gate применяется ко ВСЕМ семействам одинаково и его результат
        сохраняется в отчёте, даже если для 'B' он всегда проходит.

    ВАЖНО (предупреждение о смещении, D07-5): если для какого-то семейства
    часть конфигураций отсеяна gate'ом, сравнение ведётся на суженном
    множестве, и это ОБЯЗАНО быть отражено в отчёте — сама асимметрия отсева
    есть источник систематического смещения.
    """
    data = make_dataset(target, train_cfg)
    results: List[TrainResult] = []

    for bcfg in basis_cfgs:
        rep = run_gate(bcfg)
        if not rep.ok:
            results.append(TrainResult(
                family=bcfg.family, basis_config=bcfg.describe(), n_params=0,
                rmse_test=float("nan"), linf_test=float("nan"),
                rmse_train=float("nan"), history=[], seconds=0.0,
                clip_fractions={}, gate_ok=False, init_seed=-1,
                note="исключена gate'ом (A3): " + "; ".join(rep.reasons)))
            if skip_rejected:
                continue

        for sd in seeds:
            model = MinimalSplineKAN(list(widths), bcfg,
                                     use_base=use_base, sigma_c=sigma_c)
            res = train_model(model, data, train_cfg, init_seed=sd,
                              gate_report=rep)
            res.note = f"match={target.match_level(bcfg.family)}"
            results.append(res)

    return results
