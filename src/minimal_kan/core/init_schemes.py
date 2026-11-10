#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Схемы инициализации edge-functions: в пространстве коэффициентов и в пространстве функций.

Библиотечный код. Реализует проектное решение
 в ответ на дефект **D-12-5** (`blocker`,
docs/implementation-notes.md).

------------------------------------------------------------------------------
ПОЧЕМУ ЕДИНОЙ sigma_c НЕДОСТАТОЧНО (существо дефекта D-12-5)
------------------------------------------------------------------------------
Схема `'coef'` (c_j ~ N(0, sigma_c^2), одинаковая для всех вариантов
порождающей) буквально однофакторна: код, сетка, бюджет, оптимизатор и seed
совпадают, коэффициенты инициализируются побитово одинаково. Обоснование
контракта §5 («при c_j == C имеем g == C благодаря разбиению единицы») тоже
верно и подтверждено численно.

Но оно говорит об **априорной дисперсии edge-function**, а не о **расстоянии
до оптимума**. Валидатор измерил масштаб ОПТИМАЛЬНЫХ коэффициентов:

    |c*|max ~ 1.09 (B),  1.05 (T),  12.95 (H)      -- разрыв 12x

При единой sigma_c = 0.1 путь до оптимума для H примерно в 13 раз длиннее, и
2000 шагов Adam при lr = 2e-2 его не покрывают: на СОГЛАСОВАННОЙ паре
(exp1d x H) обучение даёт 7.7e-2 при потолке E0 в 3.9e-15 — разрыв 13
порядков, тогда как для B и T потолок достигается.

Ключевая асимметрия: **одни и те же коэффициенты дают РАЗНЫЕ начальные
функции у разных базисов**. Уравнивается служебное представление, а не
наблюдаемое начальное состояние.

------------------------------------------------------------------------------
СХЕМА 'function': УРАВНИВАЕТСЯ НАЧАЛЬНАЯ ФУНКЦИЯ
------------------------------------------------------------------------------
Все параметризации стартуют с ОДНОЙ И ТОЙ ЖЕ начальной функции g_0 (один и тот
же случайный гладкий сэмпл при одном seed); коэффициенты получаются
проецированием g_0 на соответствующий базис методом наименьших квадратов:

    c = argmin_c || g_0 - sum_j c_j omega_j ||_{L2(fit-сетка)}

Это **строго более однофакторно**, чем единая sigma_c: уравнивается
наблюдаемое начальное состояние (функция на ребре), а не её представление в
базисе. Масштаб коэффициентов при этом автоматически подстраивается под
базис — именно то, чего не хватало H.

g_0 порождается НЕЗАВИСИМО ОТ БАЗИСА (случайные гармоники со случайными
амплитудами и фазами), поэтому ни одно семейство не получает преимущества по
построению. Замечание о нейтральности выбора g_0 — см. §«Ограничения» ниже.

------------------------------------------------------------------------------
ОБЕ СХЕМЫ ОСТАЮТСЯ ДОСТУПНЫМИ (требование директивы)
------------------------------------------------------------------------------
Схема `'coef'` сохранена как опция: эксперимент **E4b** прогоняет E1 при обеих
и показывает, зависят ли выводы от инициализации.

**ЗАПРЕЩЕНО** выбирать схему по тому, какая выгоднее гипотезе. Обе схемы
применяются ОДИНАКОВО ко всем семействам; отчёт обязан приводить результаты
при обеих.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
from torch import Tensor

__all__ = ["InitConfig", "reference_functions", "project_to_basis",
           "INIT_SCHEMES", "check_shape_differentiability"]

INIT_SCHEMES = ("coef", "function")


@dataclass(frozen=True)
class InitConfig:
    """Параметры инициализации, ЕДИНЫЕ для всех сравниваемых вариантов (A7).

    Поля:
      scheme    : 'coef'     -- c_j ~ N(0, sigma^2)  (исходная схема, docs/implementation-notes.md);
                  'function' -- проекция общей начальной функции g_0.
      sigma     : масштаб. В схеме 'coef' — СКО коэффициентов; в схеме
                  'function' — целевое СКО самой начальной функции g_0.
                  Значения согласованы: при разбиении единицы (A4) обе схемы
                  дают edge-function сопоставимой амплитуды.
      n_harmonics : число гармоник в сэмпле g_0. None => выбирается по
                  разрешению сетки (см. `reference_functions`), чтобы g_0
                  был разрешим на данной сетке и проекция не упиралась в
                  недостаточность базиса.
      n_fit     : число точек, по которым решается задача проекции.

    Замечание: `sigma` НЕ подбирается по семействам — это разрушило бы
    однофакторность. Именно уход от подбора масштаба и есть смысл проектное решение.
    """

    scheme: str = "function"
    sigma: float = 0.1
    n_harmonics: Optional[int] = None
    n_fit: int = 2001

    def __post_init__(self):
        if self.scheme not in INIT_SCHEMES:
            raise ValueError(f"scheme must be one of {INIT_SCHEMES}, got {self.scheme!r}")
        if not (self.sigma > 0):
            raise ValueError(f"sigma must be > 0, got {self.sigma}")

    def describe(self) -> str:
        s = f"init={self.scheme} sigma={self.sigma:g}"
        if self.scheme == "function":
            s += f" n_harm={'auto' if self.n_harmonics is None else self.n_harmonics}"
        return s


def _default_n_harmonics(n: int) -> int:
    """Число гармоник g_0, разрешимое на сетке из n интервалов.

    Ограничение сверху нужно, чтобы начальная функция была ПРЕДСТАВИМА всеми
    базисами при данном n. Иначе ошибка проекции была бы велика и различалась
    между семействами, то есть асимметрия вернулась бы через чёрный ход.

    Правило: не более одной гармоники на каждые ~4 сеточных интервала,
    в пределах [2, 6].
    """
    return int(max(2, min(6, n // 4)))


def reference_functions(t: Tensor,
                        n_out: int,
                        n_in: int,
                        a: float,
                        b: float,
                        cfg: InitConfig,
                        n_grid: int,
                        generator: Optional[torch.Generator] = None) -> Tensor:
    """Сэмпл начальных функций g_0 для всех рёбер слоя — НЕЗАВИСИМО ОТ БАЗИСА.

    Вход :
      t       -- точки вычисления, тензор (T,);
      n_out, n_in -- размеры слоя (нужна своя функция на каждое ребро);
      a, b    -- рабочий отрезок;
      cfg     -- параметры инициализации;
      n_grid  -- разрешение сплайновой сетки n (для выбора числа гармоник);
      generator -- ГПСЧ (обеспечивает воспроизводимость по seed).
    Выход: тензор (T, n_out, n_in) значений g_0 на ребре (q,p).

    Построение:
        g_0(t) = A * sum_{m=1}^{M} [ alpha_m sin(nu_m s) + beta_m cos(nu_m s) ],
        s = (t - a)/(b - a) * 2*pi,   nu_m = m,
    где alpha_m, beta_m ~ N(0,1), а A выбрано так, чтобы эмпирическое СКО g_0
    равнялось `cfg.sigma`.

    КРИТИЧЕСКОЕ СВОЙСТВО: построение не содержит ни omega_j, ни порождающей
    вектор-функции — только тригонометрический ряд в НОРМИРОВАННОЙ переменной
    s, общей для всех конфигураций. Поэтому при одном seed все варианты G
    получают ПОБИТОВО одну и ту же функцию g_0.

    Замечание о выборе именно тригонометрического ряда — см. §«Ограничения»
    в шапке модуля и L-15 в `implementation-notes.md`.
    """
    M = cfg.n_harmonics if cfg.n_harmonics is not None else _default_n_harmonics(n_grid)
    dtype = t.dtype

    # (M, n_out, n_in) — своя случайная функция на каждое ребро.
    alpha = torch.empty(M, n_out, n_in, dtype=dtype).normal_(0.0, 1.0, generator=generator)
    beta = torch.empty(M, n_out, n_in, dtype=dtype).normal_(0.0, 1.0, generator=generator)

    s = (t - a) / (b - a) * (2.0 * torch.pi)          # (T,)
    m = torch.arange(1, M + 1, dtype=dtype).unsqueeze(-1)   # (M,1)
    S = torch.sin(m * s)                                     # (M,T)
    Cc = torch.cos(m * s)                                    # (M,T)

    g = (torch.einsum("mt,mqp->tqp", S, alpha)
         + torch.einsum("mt,mqp->tqp", Cc, beta))            # (T,n_out,n_in)

    # Нормировка на целевое СКО: делает амплитуду сопоставимой со схемой 'coef'
    # и НЕ зависящей от M. Считается по каждому ребру отдельно, поэтому все
    # рёбра стартуют в одном масштабе.
    std = g.std(dim=0, keepdim=True).clamp_min(1e-300)
    return g * (cfg.sigma / std)


def project_to_basis(basis, g_vals: Tensor, t_fit: Tensor) -> Tuple[Tensor, float]:
    """Спроецировать начальные функции на базис методом наименьших квадратов.

    Вход :
      basis  -- объект с методом `basis(t) -> (T, n_basis)`
                (`MinimalSplineBasis` либо `BSplineBasis`-обёртка);
      g_vals -- значения g_0, тензор (T, n_out, n_in);
      t_fit  -- точки, в которых заданы значения, тензор (T,).
    Выход: (coef, resid), где coef имеет форму (n_out, n_in, n_basis),
           resid -- максимальная относительная невязка проекции (диагностика).

    Невязка возвращается ОБЯЗАТЕЛЬНО: она показывает, насколько точно данный
    базис способен представить общую начальную функцию. Если невязка сильно
    различается между семействами, начальные функции фактически различаются,
    и это должно быть видно в отчёте, а не скрыто.
    """
    A = basis(t_fit) if not hasattr(basis, "basis") else basis.basis(t_fit)  # (T, n_basis)
    T, n_out, n_in = g_vals.shape
    Y = g_vals.reshape(T, n_out * n_in)

    sol = torch.linalg.lstsq(A, Y, driver="gelsd")
    C = sol.solution                                    # (n_basis, n_out*n_in)

    with torch.no_grad():
        resid = (A @ C - Y).abs().max()
        scale = Y.abs().max().clamp_min(1e-300)
        rel = float(resid / scale)

    coef = C.T.reshape(n_out, n_in, A.shape[-1]).contiguous()
    return coef, rel


# ==========================================================================
#  D-4' : проверка дифференцируемости по параметрам формы
# ==========================================================================

def check_shape_differentiability(cfg, param: str = "gamma",
                                  eps: float = 1e-6) -> dict:
    """Проверка **D-4'** (замена дефектного пункта контракта D-4).

    Дефект **D-12-6**: docs/implementation-notes.md требовал НЕНУЛЕВОГО
    `grad(sum_j omega_j, gamma)`. Но из разбиения единицы (A4)
    sum_j omega_j == 1 при ЛЮБОМ gamma, поэтому этот градиент равен нулю
    ТОЧНО, и проверка могла бы пройти только при НАРУШЕНИИ A4.

    Валидатор нашёл ВТОРОЙ ложноположительный индикатор того же класса:
    sum_t omega_j(t) на равномерной сетке тождественно равно 4.0 для всех
    внутренних j и не зависит от gamma. Следствие: **любой** линейный
    функционал от omega с равными весами вырожден. Поэтому здесь
    используется КВАДРАТИЧНЫЙ функционал F(s) = sum_{j,t} omega_j(t;s)^2.

    Проверяется: (i) градиент конечен; (ii) |grad| > 1e-6; (iii) согласуется
    с центральной разностью по s с отн. погрешностью < 1e-5 (усиление
    валидатора: без (iii) проверяется лишь проходимость графа,
    но не ПРАВИЛЬНОСТЬ градиента).

    Вход : cfg -- BasisConfig; param -- 'gamma' | 'p' | 'q'; eps -- шаг ФР.
    Выход: словарь {'grad', 'fd', 'rel_err', 'passes'}.

    Замечание: для H_{k,k} (p == q) варьируются ОБА параметра синхронно,
    иначе конфигурация нарушила бы предусловие P3 (легальность сдвига).
    """
    from minimal_kan.core.minimal_spline_basis import MinimalSplineBasis

    def points(c):
        h = (c.b - c.a) / c.n
        return torch.tensor(
            [c.a + h * (k + f) for k in range(c.n) for f in (0.17, 0.51, 0.83)],
            dtype=c.dtype)

    same_pq = (cfg.family == "H" and cfg.p == cfg.q)

    b = MinimalSplineBasis(cfg.with_(trainable_shape=True))
    W = b.basis(points(cfg))
    F = (W ** 2).sum()
    sp = b.gen.shape_params()
    grads = torch.autograd.grad(F, list(sp.values()), allow_unused=True)
    gmap = {k: (0.0 if g is None else float(g)) for k, g in zip(sp, grads)}
    grad = gmap["p"] + gmap["q"] if same_pq else gmap[param]

    def bump(delta):
        if cfg.family == "T":
            c2 = cfg.with_(gamma=cfg.gamma + delta)
        elif same_pq:
            c2 = cfg.with_(p=cfg.p + delta, q=cfg.q + delta)
        else:
            c2 = cfg.with_(**{param: getattr(cfg, param) + delta})
        return float((MinimalSplineBasis(c2).basis(points(cfg)) ** 2).sum())

    fd = (bump(eps) - bump(-eps)) / (2 * eps)
    rel = abs(fd - grad) / max(1.0, abs(fd))
    return {"grad": grad, "fd": fd, "rel_err": rel,
            "passes": bool(abs(grad) > 1e-6 and rel < 1e-5)}
