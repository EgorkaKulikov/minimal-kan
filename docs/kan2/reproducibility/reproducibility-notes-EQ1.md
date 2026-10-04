---
experiment: EQ1
paper: new-kan2
stochastic: true
depth: 1
seeds: [1, 2, 3, 4, 5]
replicates: 5
replicate_kind: seeds
metric: относительная L2-ошибка E=|f_c-f|/|f| на 2000 равноотстоящих точках [-1,1]
normalization: sup1
precision: float64
noise_floor: 1e-13
---

# Заметки о воспроизводимости EQ1

План: `experiments/plans/experiment-plan-EQ1.md`. Статус: полный прогон выполнен
(части a, a `--rankdef`, b, c; сводка `raw/EQ1-summary.txt`). После
валидации раунда 1 (v2) пересчитаны часть b и сводка; части a и c не
перезапускались.

## Реплики

`replicate_kind: seeds` относится к режиму B частей a и c (init_seed 1..5,
c0 ~ N(0, 1e-4 I)). Для EQ1-b — seeds данных: реплики — noise_seed 1..5 при
фиксированных точках выборки (data_seed). Режим A детерминирован (одна
реплика, noise_seed = 1). Нормировка `sup1`: цели делятся на |f|_inf по сетке
из 200001 точки (в плане обозначена linf).

## Команды запуска (от корня репозитория)

```bash
.venv-kan/bin/python papers/new-kan2/experiments/scripts/run_eq1.py --part smoke
.venv-kan/bin/python papers/new-kan2/experiments/scripts/run_eq1.py --part a --n 5
.venv-kan/bin/python papers/new-kan2/experiments/scripts/run_eq1.py --part a --n 10
.venv-kan/bin/python papers/new-kan2/experiments/scripts/run_eq1.py --part a --n 20
.venv-kan/bin/python papers/new-kan2/experiments/scripts/run_eq1.py --part a --rankdef
.venv-kan/bin/python papers/new-kan2/experiments/scripts/run_eq1.py --part b
.venv-kan/bin/python papers/new-kan2/experiments/scripts/run_eq1.py --part c --n 5
.venv-kan/bin/python papers/new-kan2/experiments/scripts/run_eq1.py --part c --n 10
.venv-kan/bin/python papers/new-kan2/experiments/scripts/run_eq1.py --part c --n 20
.venv-kan/bin/python papers/new-kan2/experiments/scripts/eq1_c_diag.py
.venv-kan/bin/python papers/new-kan2/experiments/scripts/summarize_eq1.py
```

Выход: `experiments/raw/EQ1-<part>[-n<n>].json` (поле `stamp`: sha256
модулей `kan2` и скриптов, версии torch, numpy, python, число потоков);
smoke — `experiments/raw/EQ1-smoke.txt`. Флаг `--limit k` — пробный прогон
первых k заданий, файл с суффиксом `-probe`.

## Окружение и конфигурация

- Отрезок [-1,1], равномерная сетка `kan2.grids.uniform(n,-1,1)`, N=n+2;
  порождающие B=`Poly()`, T(2)=`Trig(2.0)`.
- Λ и точки τ — `kan2.qi.make_qi(kind, basis)`: `matrix()`, `points()`
  (решение супервизора: τ для interp и schoenberg — как в библиотеке).
  coef — Λ=I. A = ω(τ) (M×N) используется для d и δ.
- Данные: data_seed = 1000 n + K, точки ~ U[-1,1] (numpy default_rng),
  валидация ceil(0.25K) ≥ 2 точек из того же генератора; шум — noise_seed.
- Обучение ребра 1→1 выполняется по матрицам: L=|B Λ v - y|^2/(2K),
  градиент H v - g, H = Λ^T G Λ, g = Λ^T B^T y / K. Это та же функция потерь
  и тот же градиент, что у `KANLayer2` с одним ребром, без накладных расходов
  autograd; шаг GD — v ← v - η(Hv - g), Adam — `torch.optim.Adam` с
  присвоенным градиентом.
- Останов (A-18): dist ≤ 1e-10, |∇| < 1e-14, |∇| ≥ 1e100 («diverged»), 20000 шагов. Удвоение
  бюджета (40000): 10 % заданий с η-множителем 0.9, выбор
  `default_rng(2026)`.
- GD-own: η = 0.9·2/λmax(H); GD-common: η = 0.9·2/max по пяти вариантам
  клетки; проверка критического шага: множители 1.05 и 0.95 (цель f2,
  режим A); допуск не задаётся, исход бинарный (diverged или нет).
- Режим B: v0 = Λ^+ c0, c0 = 1e-2·randn (torch.Generator, seed 1..5).
- k_tol (A-18) — первый шаг с dist ≤ 1e-6 (допуск эквивалентности H-Q1); dist измеряется в
  L2 на тестовой сетке относительно МНК-решения `lstsq(gelsd)`.
- EQ1-b (`eq1_reg.py`): минимизаторы — прямые решения
  (G+2μI)c=b; c = Q(GQ+2μI)^{-1}b, Q = Λ(D^TD)^{-1}Λ^T (R_Λ);
  (H+2μD^TD)v=g; «нет» — lstsq. Выбор μ — по относительной ошибке на
  валидации внутри группы (вариант, регуляризатор, D). 108 контролей GD —
  при n=10, K=0.5N, σ=0.01, noise_seed=1.

## Поправки A-18, A-19 и v2

- A-18 (до полного прогона; план §10): останов и k_tol — выше; категория
  not_reached (GD-common, вариант ранга N, max_steps) с удвоением бюджета
  до 40000 у 10 % таких прогонов; контроли GD части b — 200000 шагов.
- A-19 (после полного прогона; план §11): флаг `--rankdef` вычисляет rank G
  всех клеток части a (SVD, допуск 1e-10·σmax) и пересчитывает клетки с
  rank G<N относительно c_R = Λ(BΛ)^+y → `raw/EQ1-a-rankdef.json`; эталон
  части c — c_R (режим A) и c_R + Λ·P_ker(BΛ)·v0 (режим B); часть b
  дополнена штрафами coef+μ‖D₁c‖², coef+μ‖D₂c‖², nodal+μ‖D₂v‖².
- v2 (валидация раунда 1): в `eq1_reg.py` добавлен штраф nodal+μ‖D₁v‖² с
  чистой первой разностью (M−1)×M, как D₁ на c (reg `D1v`, D_kind `D1`);
  прежний штраф `Dv` содержит граничную строку (1,0,…,0) и сохранён. Часть
  b пересчитана: 16320 записей, прежние 13440 воспроизведены. В
  `summarize_eq1.py`: E/E_lsq только при E_lsq ≥ noise_floor (ml-правило 7),
  счёт записей части a, цензурированный k_tol в H-Q2(b), пара
  `D1v`↔`D1c`. Прежние данные: `raw/EQ1-b.r1.json`,
  `raw/EQ1-summary.r1.txt`, скрипты — `raw/r1-scripts/`.

## Отклонения от плана

- EQ1-b: поле dist_pair — dist между минимизаторами nodal+μ|Dv|^2
  (μ|v|^2 при D=I) и coef+μR_Λ с тем же Λ, D, μ (проверка Q4-a).
- Отклонения правил 10, 11, 13 — по разделу 2 плана.
