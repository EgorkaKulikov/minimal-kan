---
experiment: ES2
paper: new-kan2
stochastic: true
depth: 1
seeds: [1, 2, 3, 4, 5]
replicates: 5
replicate_kind: seeds
metric: относительная L2-ошибка формулы E_test на тестовых 20 % точек; e_theta и max|alpha_i/alpha_i*-1|
normalization: sup1
precision: float64
noise_floor: 1e-13
---

# Заметки о воспроизводимости ES2

План: `experiments/plans/experiment-plan-ES2.md`. Статус: проба выполнена
(`raw/ES24-smoke.txt`), полный прогон не выполнен.

## Реплики
`replicate_kind: seeds` — зёрна данных 1..5: одно зерно задаёт точки
t~U[a,b], шум N(0,σ²) и разбиение 60/20/20. Обучения со случайной
инициализацией нет (МНК и перебор детерминированы). `depth: 1` — одно ребро
(одномерная подгонка). Нормировка `sup1`: цель делится на ‖f‖_∞ по 200001
точке, шум задаётся в долях ‖f‖_∞=1.

## Конкурент
Собственная numpy-реализация STLSQ (`scripts/es2_stlsq.py`), не пакет
pysindy (A-9). Параметры: гребень 0.05, 10 проходов, пороги
{1e-3,1e-2,1e-1}, нормировка столбцов по RMS.

## Команды запуска (от корня репозитория)
```bash
.venv-kan/bin/python papers/new-kan2/experiments/scripts/run_es2.py --smoke
.venv-kan/bin/python papers/new-kan2/experiments/scripts/run_es2.py --fam ET --th 0 --part t0
.venv-kan/bin/python papers/new-kan2/experiments/scripts/run_es2.py --fam ET --th 1 --part t1
.venv-kan/bin/python papers/new-kan2/experiments/scripts/run_es2.py --fam ET --th 2 --part t2
.venv-kan/bin/python papers/new-kan2/experiments/scripts/run_es2.py --fam EP --th 0 --part t0
.venv-kan/bin/python papers/new-kan2/experiments/scripts/run_es2.py --fam EP --th 1 --part t1
.venv-kan/bin/python papers/new-kan2/experiments/scripts/run_es2.py --fam TE --th 0 --part t0
.venv-kan/bin/python papers/new-kan2/experiments/scripts/run_es2.py --fam TE --th 1 --part t1
```

## Штамп
Каждый JSON `raw/ES2-*.json` содержит sha256 скрипта, `es_common.py`,
`es24_common.py`, `es2_stlsq.py` и модулей kan2, версии python/numpy/torch,
платформу, параметры (сетка кандидатов, уточнения, параметры STLSQ), зёрна.

## Ограничения
Точность θ ограничена шагом последнего уточнения (1 %). Для ET при n=4
ω_h=βh≥π у всех трёх целей — клетки вне условия существования ES3, флаг
`exist_ok` в записи.
