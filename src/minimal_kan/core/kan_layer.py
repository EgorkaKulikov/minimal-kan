#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KAN-слой с edge-functions в минимально-сплайновом базисе.

Библиотечный код. Реализует D6-D7 (docs/implementation-notes.md) и
шаг 3 docs/implementation-notes.md.

------------------------------------------------------------------------------
ОДНОФАКТОРНОСТЬ СРАВНЕНИЯ (обязательное требование контракта §2)
------------------------------------------------------------------------------
Полиномиальный B-сплайновый базлайн получается ЭТИМ ЖЕ классом при
family='B' (D10). Отдельной реализации квадратичных B-сплайнов НЕТ —
иначе предположение A7 (идентичность условий) нарушалось бы структурно.
Классические формулы (wjB_*) допускаются только как независимый эталон
в тестах валидационные тесты (tests/) (TP-6).

Следствия:
  * число обучаемых параметров N_out * N_in * (n+2) НЕ зависит от family (Q7/TP-10);
  * инициализация, оптимизатор, порядок операций — буквально те же;
  * единственное различие между вариантами G — порождающая вектор-функция.

------------------------------------------------------------------------------
проектное решение (проектное решение): СИММЕТРИЯ ОСТАТОЧНОГО ЧЛЕНА
------------------------------------------------------------------------------
В оригинальной KAN (Liu et al., §2.2, ур. 2.10) edge-function имеет вид
    phi(x) = w_b * silu(x) + w_s * spline(x),
то есть содержит остаточную базовую компоненту. Решение: базовая
компонента включается СИММЕТРИЧНО для всех вариантов G с одинаковой
инициализацией, а флаг `use_base` позволяет её отключить для абляции
(она способна маскировать различие базисов, поглощая часть цели).

`update_grid` НЕ реализован намеренно (docs/implementation-notes.md, решение):
адаптация сетки — независимый фактор, смешивающийся с эффектом
порождающего пространства.

О множителе w_s (D6, замечание): он опущен, произведение w_s*c_j
переобозначено через c_j. Это НЕ нейтрально для геометрии градиентного
спуска, но одинаково для всех G и потому не нарушает A7.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Union

import torch
import torch.nn as nn
from torch import Tensor

from minimal_kan.core.init_schemes import InitConfig, project_to_basis, reference_functions
from minimal_kan.core.minimal_spline_basis import (BasisConfig, GeneratingFunction,
                                  MinimalSplineBasis, checks_enabled)

__all__ = ["MinimalSplineKANLayer"]

# Тип аргумента cfg: одна конфигурация на все рёбра либо своя на каждое
# входное ребро (проектное решение, см. ниже).
BasisSpec = Union[BasisConfig, Sequence[BasisConfig]]


def _normalize_cfgs(cfg: BasisSpec, n_in: int) -> List[BasisConfig]:
    """Привести cfg к списку из n_in конфигураций и проверить совместимость.

    Однородный режим (cfg -- один BasisConfig) даёт список из одинаковых
    ССЫЛОК на один объект, поэтому вызывающий код может отличить его по
    тождеству элементов и сохранить прежний путь вычисления без изменений.

    Требования к гетерогенному набору (обоснование -- в шапке класса):
      * длина набора равна n_in;
      * общие [a,b] и dtype: рёбра одного слоя принимают значения одной
        природы, а клиппирование pi_[a,b] определено отрезком;
      * одинаковое n_basis: тензор коэффициентов имеет форму
        (n_out, n_in, n_basis), и равенство бюджета параметров между
        конфигурациями -- требование однофакторности (Q7/TP-10).
    """
    if isinstance(cfg, BasisConfig):
        return [cfg] * int(n_in)

    cfgs = list(cfg)
    if len(cfgs) != int(n_in):
        raise ValueError(
            f"expected {n_in} configurations (one per input edge), "
            f"got {len(cfgs)}")
    if not all(isinstance(c, BasisConfig) for c in cfgs):
        raise TypeError("all entries must be BasisConfig")

    ref = cfgs[0]
    for i, c in enumerate(cfgs):
        if (c.a, c.b) != (ref.a, ref.b):
            raise ValueError(
                f"edge {i}: interval [{c.a:g},{c.b:g}] differs from "
                f"[{ref.a:g},{ref.b:g}]; all edges of a layer must share the interval")
        if c.dtype is not ref.dtype:
            raise ValueError(f"edge {i}: dtype {c.dtype} differs from {ref.dtype}")
        if c.n_basis != ref.n_basis:
            raise ValueError(
                f"edge {i}: n_basis={c.n_basis} vs {ref.n_basis}; "
                "all edges must have the same parameter budget")
    return cfgs


class MinimalSplineKANLayer(nn.Module):
    """Минимально-сплайновый KAN-слой N_in -> N_out (D7).

        (Phi_l(z))_q = sum_p g_{l,q,p}(z_p),
        g_{l,q,p}(t)  = sum_j c_{l,q,p,j} omega_j(pi_[a,b](t))
                        + w^b_{l,q,p} * b(pi_[a,b](t)).

    Все edge-functions слоя используют ОБЩИЕ [a,b] и сетку X, но имеют
    СОБСТВЕННЫЕ коэффициенты c. Порождающая phi по умолчанию тоже общая
    (решение D-1 docs/implementation-notes.md), однако может задаваться ПОКООРДИНАТНО --
    своя на каждое входное ребро (решение, см. ниже).

    --------------------------------------------------------------------------
    проектное решение: ПОКООРДИНАТНЫЙ ВЫБОР ПОРОЖДАЮЩЕЙ
    --------------------------------------------------------------------------
    Формулы (D6) локальны по ребру: omega_j строятся из аппроксимационных
    соотношений для СВОЕЙ порождающей, и ни одно из них не связывает рёбра
    между собой. Поэтому конструкция допускает свою phi на каждом ребре, а
    слой d -> 1 есть аддитивная оболочка пространств S_{phi_i}(X_i).

    Ограничение D-1 (общая phi) остаётся ПО УМОЛЧАНИЮ: оно обеспечивает
    однофакторность основной серии сравнений. Покоординатный режим включается
    ЯВНО передачей набора конфигураций и служит предметом отдельного
    утверждения (аддитивная цель с компонентами из разных порождающих
    пространств представима покоординатным выбором и не представима ни при
    каком едином).

    Обязательные требования к набору: общий [a,b], общий dtype и общее
    n_basis. Последнее -- не техническое удобство, а условие сопоставимости:
    число обучаемых параметров обязано не зависеть от выбора порождающих
    (Q7/TP-10), иначе гетерогенный режим получал бы преимущество по бюджету.

    Аргументы:
      n_in, n_out : ширины слоя;
      cfg         : конфигурация базиса: один `BasisConfig` на все рёбра
                    (прежнее поведение) либо последовательность из n_in
                    конфигураций -- своя на каждое входное ребро;
      use_base    : включить остаточный член w_b*silu. По умолчанию
                    False: основная серия ведётся при w^b == 0 (N-4);
      base_fun    : базовая функция b(.), по умолчанию SiLU (Liu et al.);
      sigma_c     : СКО инициализации (docs/implementation-notes.md). Сохранено для обратной
                    совместимости; при заданном `init` используется init.sigma;
      init        : схема инициализации (`InitConfig`, решение).
                    По умолчанию 'coef' -- ИСХОДНАЯ схема контракта §5, чтобы
                    поведение по умолчанию не менялось молча; схема 'function'
                    включается явно (эксперимент E4b прогоняет обе);
      basis       : готовый экземпляр базиса (для разделения кэша между
                    слоями с одинаковой cfg — экономия памяти и времени).

    Постусловие Q7/TP-10: число обучаемых параметров при use_base=False равно
    n_out * n_in * (n+2) и не зависит от cfg.family.
    """

    def __init__(self,
                 n_in: int,
                 n_out: int,
                 cfg: BasisSpec,
                 use_base: bool = False,
                 base_fun: Optional[nn.Module] = None,
                 sigma_c: float = 0.1,
                 basis: Optional[MinimalSplineBasis] = None,
                 generating: Optional[GeneratingFunction] = None,
                 init: Optional[InitConfig] = None):
        super().__init__()
        self.n_in, self.n_out = int(n_in), int(n_out)
        self.cfgs = _normalize_cfgs(cfg, self.n_in)
        # Однородность определяется ТОЖДЕСТВОМ объектов, а не равенством полей:
        # прежний путь вычисления должен выбираться ровно в прежних случаях.
        self.homogeneous = all(c is self.cfgs[0] for c in self.cfgs)
        # `cfg` сохранён как конфигурация ПЕРВОГО ребра: на него опирается
        # внешний код (training.py: model.cfg.family / describe).
        self.cfg = self.cfgs[0]
        self.use_base = bool(use_base)
        self.sigma_c = float(sigma_c)
        # По умолчанию — ИСХОДНАЯ схема контракта §5 с прежним sigma_c,
        # чтобы поведение по умолчанию не менялось молча (проектное решение включается явно).
        self.init = init if init is not None else InitConfig(scheme="coef",
                                                             sigma=self.sigma_c)
        # Диагностика проекции (только схема 'function'); None до инициализации.
        self.init_projection_resid: Optional[float] = None

        if self.homogeneous:
            shared = basis if basis is not None else MinimalSplineBasis(self.cfg, generating)
            bases = [shared] * self.n_in
        else:
            if basis is not None or generating is not None:
                raise ValueError(
                    "a ready basis/generating cannot be combined with per-edge "
                    "configurations: every edge has its own basis")
            # Кэш базиса переиспользуется между рёбрами с ОДНОЙ конфигурацией:
            # в наборе часто повторяются одинаковые записи.
            uniq: Dict[BasisConfig, MinimalSplineBasis] = {}
            bases = []
            for c in self.cfgs:
                if c not in uniq:
                    uniq[c] = MinimalSplineBasis(c)
                bases.append(uniq[c])

        # Регистрация подмодулей устроена так, чтобы в однородном режиме
        # state_dict совпадал с прежним ПОБИТОВО: единственный базис
        # регистрируется под именем `basis`, и никаких дополнительных
        # ключей не появляется. В гетерогенном режиме остальные различные
        # экземпляры добавляются отдельным ModuleList.
        self.basis = bases[0]
        self.bases: List[MinimalSplineBasis] = bases
        if self.homogeneous:
            self._extra_bases = None
        else:
            extra = {id(bs): bs for bs in bases[1:] if bs is not bases[0]}
            self._extra_bases = nn.ModuleList(list(extra.values()))

        # Сплайновые коэффициенты c_{q,p,j}.
        self.coef = nn.Parameter(
            torch.empty(self.n_out, self.n_in, self.cfg.n_basis,
                        dtype=self.cfg.dtype))

        # Остаточная базовая компонента.
        if self.use_base:
            self.base_fun = base_fun if base_fun is not None else nn.SiLU()
            self.w_base = nn.Parameter(
                torch.empty(self.n_out, self.n_in, dtype=cfg.dtype))
        else:
            self.base_fun = None
            self.register_parameter("w_base", None)

        self.reset_parameters()

    # ------------------------------------------------------------------
    def reset_parameters(self, generator: Optional[torch.Generator] = None) -> None:
        """Инициализация по выбранной схеме (docs/implementation-notes.md / решение).

        Схема 'coef' (исходная, docs/implementation-notes.md):
            c ~ N(0, sigma^2), sigma = 0.1 (Liu et al., §2.2, сноска 1).
            Формально однофакторна (коэффициенты побитово совпадают между
            вариантами G), но НЕ НЕЙТРАЛЬНА: масштаб ОПТИМАЛЬНЫХ
            коэффициентов различается между семействами
            (|c*|max ~ 1.09 / 1.05 / 12.95 для B / T / H), поэтому расстояние
            до оптимума у H существенно больше — дефект D-12-5.

        Схема 'function':
            все варианты G стартуют с ОДНОЙ И ТОЙ ЖЕ начальной функции g_0,
            коэффициенты получаются её проекцией на базис (МНК).
            Уравнивается наблюдаемое начальное состояние, а не служебное
            представление.

        ОТКЛОНЕНИЕ от pykan/efficient-kan (docs/implementation-notes.md): там коэффициенты
        получаются из ШУМА через `curve2coeff`, то есть цель проекции зависит
        от базиса. Здесь цель проекции g_0 от базиса НЕ зависит — это
        принципиальное отличие, сохраняющее A7.
        """
        with torch.no_grad():
            if self.init.scheme == "coef":
                self.coef.normal_(0.0, self.init.sigma, generator=generator)
                self.init_projection_resid = None
            else:
                t_fit = torch.linspace(self.cfg.a, self.cfg.b, self.init.n_fit,
                                       dtype=self.cfg.dtype)
                g0 = reference_functions(t_fit, self.n_out, self.n_in,
                                         self.cfg.a, self.cfg.b, self.init,
                                         n_grid=self.cfg.n, generator=generator)
                if self.homogeneous:
                    coef, resid = project_to_basis(self.basis, g0, t_fit)
                    self.coef.copy_(coef)
                else:
                    # Начальная функция g_0 общая (она не зависит от базиса),
                    # но проекция ведётся на СВОЙ базис каждого ребра; иначе
                    # рёбра стартовали бы с разных наблюдаемых состояний.
                    resid = 0.0
                    for p in range(self.n_in):
                        c_p, r_p = project_to_basis(
                            self.bases[p], g0[:, :, p:p + 1], t_fit)
                        self.coef[:, p:p + 1, :].copy_(c_p)
                        resid = max(resid, r_p)
                self.init_projection_resid = resid

            if self.use_base:
                # Xavier для базового веса (Liu et al., §2.2, п. 2):
                # gain=1, fan_in=n_in, fan_out=n_out.
                bound = (6.0 / (self.n_in + self.n_out)) ** 0.5
                self.w_base.uniform_(-bound, bound, generator=generator)

    # ------------------------------------------------------------------
    def forward(self, z: Tensor, mode: Optional[str] = None) -> Tensor:
        """Прямой проход слоя.

        Вход : z -- тензор формы (..., n_in).
        Выход: тензор формы (..., n_out).

        Режим свёртки с коэффициентами ('dense'|'sparse') НЕ влияет на
        результат (инвариант I7/TP-8): базис в обоих случаях считается одним
        ядром, различается только способ свёртки.
        """
        if checks_enabled():
            assert z.shape[-1] == self.n_in, \
                f"expected input (..., {self.n_in}), got {tuple(z.shape)}"

        m = self.basis.resolve_mode(mode)

        if not self.homogeneous:
            # Покоординатный режим: базис каждого ребра считается отдельно и
            # собирается в общий тензор (..., n_in, n+2). Свёртка дальше такая
            # же, как в плотном пути: разрежённый путь опирается на общую для всех
            # рёбер нумерацию интервалов и здесь не даёт выигрыша.
            W = torch.stack(
                [self.bases[p].basis(z[..., p]) for p in range(self.n_in)],
                dim=-2)                                      # (..., n_in, n+2)
            out = torch.einsum("...pj,qpj->...q", W, self.coef)
        elif m == "sparse":
            vals, idx = self.basis.basis_sparse(z)          # (...,n_in,3)
            # c[q, p, idx] -> (..., n_in, 3) для каждого q; сумма по (p, 3).
            idx_e = idx.unsqueeze(-3).expand(*idx.shape[:-2], self.n_out,
                                             self.n_in, 3)
            c_sel = self.coef.expand(*idx.shape[:-2], self.n_out, self.n_in,
                                     self.cfg.n_basis).gather(-1, idx_e)
            out = (c_sel * vals.unsqueeze(-3)).sum(dim=(-1, -2))
        else:
            W = self.basis.basis(z)                          # (..., n_in, n+2)
            out = torch.einsum("...pj,qpj->...q", W, self.coef)

        if self.use_base:
            zc = z.clamp(min=self.cfg.a, max=self.cfg.b)
            out = out + torch.einsum("...p,qp->...q", self.base_fun(zc), self.w_base)

        if checks_enabled():
            assert out.shape == (*z.shape[:-1], self.n_out)
        return out

    # ------------------------------------------------------------------
    def edge_functions(self, t: Tensor) -> Tensor:
        """Значения всех edge-functions g_{q,p} на сетке точек t.

        Нужно для эксперимента E6 (анализ обученных одномерных функций, RQ10).

        Вход : t -- тензор формы (T,) точек рабочего отрезка.
        Выход: тензор формы (T, n_out, n_in): [i, q, p] = g_{q,p}(t_i).
        """
        if self.homogeneous:
            W = self.basis.basis(t)                          # (T, n+2)
            out = torch.einsum("tj,qpj->tqp", W, self.coef)
        else:
            Wp = torch.stack([self.bases[p].basis(t) for p in range(self.n_in)],
                             dim=-2)                          # (T, n_in, n+2)
            out = torch.einsum("tpj,qpj->tqp", Wp, self.coef)
        if self.use_base:
            tc = t.clamp(min=self.cfg.a, max=self.cfg.b)
            out = out + self.base_fun(tc)[:, None, None] * self.w_base[None, :, :]
        return out

    def n_trainable(self) -> int:
        """Число обучаемых параметров слоя (Q7/TP-10)."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def clip_fraction(self) -> float:
        """Доля клиппированных входов (A6/TP-12).

        В покоординатном режиме счётчики разнесены по базисам, поэтому
        возвращается доля по слою в целом (сумма клиппированных к сумме
        прошедших), а не доля одного из базисов.
        """
        if self.homogeneous:
            return self.basis.clip_fraction()
        seen, clipped, total = set(), 0.0, 0.0
        for bs in self.bases:
            if id(bs) in seen:
                continue
            seen.add(id(bs))
            clipped += float(bs._clip_count)
            total += float(bs._total_count)
        return clipped / total if total > 0 else 0.0

    def edge_config(self, p: int) -> BasisConfig:
        """Конфигурация базиса входного ребра p (диагностика и отчёты)."""
        return self.cfgs[int(p)]

    def describe_edges(self) -> str:
        """Однострочное описание порождающих по рёбрам (логи запусков)."""
        if self.homogeneous:
            return self.cfg.describe()
        return " | ".join(f"p{p}:{c.describe()}" for p, c in enumerate(self.cfgs))

    def extra_repr(self) -> str:
        return (f"{self.n_in} -> {self.n_out}, {self.describe_edges()}, "
                f"use_base={self.use_base}, params={self.n_trainable()}")
