---
experiment: ES4
paper: new-kan2
stochastic: true
depth: 1
seeds: [1, 2, 3, 4, 5]
replicates: 5
replicate_kind: seeds
metric: относительная L2-ошибка решения E и E_layer на тестовой сетке; e_theta=|theta/theta*-1|
normalization: sup1
precision: float64
noise_floor: 1e-13
---

# Заметки о воспроизводимости ES4

План: `experiments/plans/experiment-plan-ES4.md`. Статус: проба выполнена
(`raw/ES24-smoke.txt`), полный прогон не выполнен.

## Реплики
`replicate_kind: seeds` — зёрна данных 1..5 режимов 2 и 3 (точки, шум,
разбиение). Режим 1 и отрицательный контроль детерминированы (одна реплика).
Шум задаётся в долях ‖u‖_∞ (нормировка `sup1`); ошибки — относительные.

## Команды запуска (от корня репозитория)
```bash
.venv-kan/bin/python papers/new-kan2/experiments/scripts/run_es4.py --smoke
.venv-kan/bin/python papers/new-kan2/experiments/scripts/run_es4.py --prob f2
.venv-kan/bin/python papers/new-kan2/experiments/scripts/run_es4.py --prob f1
.venv-kan/bin/python papers/new-kan2/experiments/scripts/run_es4.py --prob ET
```

## Штамп
Каждый JSON `raw/ES4-*.json` содержит sha256 скрипта, `es_common.py`,
`es24_common.py`, `es4_lib.py` и модулей kan2, версии, платформу, параметры
(N, K, σ, μ, расстройки, схема quarter, вес краевых строк), зёрна.

## Ограничения
Режим 3 — перебор с уточнением (шаг 1 %), не градиентная оптимизация.
Наклон S4-a для f2 не является проверкой S4-a (u∉V_TE, E0(0)≠0).
