---
experiment: ES5
paper: new-kan2
stochastic: true
depth: 2
seeds: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
replicates: 10
replicate_kind: seeds
metric: относительная L2-ошибка E на тестовой сетке 101x101 (также E_inf, E_dx, E_dy)
normalization: sup1
precision: float64
noise_floor: 1e-13
---

# Заметки о воспроизводимости ES5

План: `experiments/plans/experiment-plan-ES5{,-p2,-p3,-p4}.md` (v2). Статус: режим (a) прогнан полностью (50 частей) и удвоение бюджета (8 частей), все rc=0 (`raw/logs/es5-all.log`); сводка `raw/ES5-summary.txt`, отчёт `reports/results-ES5{,-p2,-p3}.md`. Режим (b) и ES5-timing не прогонялись.

## Реплики и нормировка

`replicate_kind: seeds` — зёрна инициализации 0–9, парные по вариантам A3-spec, A3-B, KAN-cub, MLP; seed данных общий (12345). A1, A3-spec(i), A3-B(i) детерминированы (`replicate_kind: none` в записях). Нормировка `sup1`: во всех задачах ‖u‖∞=1 (A-15), цели не масштабируются.

## Команды запуска (от корня репозитория)

```bash
.venv-kan/bin/python papers/new-kan2/experiments/scripts/es5_sympy_check.py
.venv-kan/bin/python papers/new-kan2/experiments/scripts/es5_deterministic.py
P=4 NT=2 bash papers/new-kan2/experiments/scripts/rerun_es5.sh
perl -e 'alarm shift; exec @ARGV' 480 .venv-kan/bin/python papers/new-kan2/experiments/scripts/run_es5.py --prob P1 --cfg 1 --variant spec --seeds 0-9 --budget-mult 1
.venv-kan/bin/python papers/new-kan2/experiments/scripts/summarize_es5.py
```

Части `run_es5.py`: `--prob` P1, P2, P3, P4; `--cfg` 1, 2, 3 | 1, 2, 4 | 0.1, 0.05, 0.02 | 8; `--variant` spec, B, cub, mlp, det (det — A1, A3-spec(i)+обучение, A3-B(i)+обучение); удвоение — `--budget-mult 2` для P1 1 и P2 1 (варианты spec, B, cub, mlp). `rerun_es5.sh` перечисляет части и выставляет потоки BLAS и torch (NT).

Выход: `raw/ES5-<задача>-<параметр>-<вариант>[-x2].json` (`stamp`, `records`) и `.stamp.json` (sha256 JSON); детерминированные — `raw/ES5-deterministic.{json,txt}`; логи — `raw/logs/es5-*.log`; проба — `raw/probe/ES5-smoke.txt`.

## Окружение и протокол

- Python 3.12.4, macOS-15.5 arm64, 8 CPU; `torch_num_threads` 2, потоки BLAS 2, 4 части параллельно (A-25). Версии torch, numpy, sympy, sha256 скриптов ES5 и модулей `src/kan2` — в поле `stamp` каждого JSON (`tools/repro_stamp.py`).
- git HEAD `dd34f5b`, дерево грязное (`dirty: true`, 10 изменённых путей): воспроизведение по sha256 файлов из штампа, не только по коммиту.
- Обучение (план §5): MSE на 2000 случайных точках; Adam 3000 шагов, lr 1e-3; LBFGS(lr=1, max_iter=20, max_eval=25, history_size=100, допуски 0, strong_wolfe) — 25 вызовов `step`; ×2 — 6000 и 50. Инициализация KAN — N(0, 0.1²); n_1=n_2=8; float64.
- Метрики (план §4): тестовая сетка 101×101; производные — autograd против точных формул; `oor_frac` — максимум по узлам второго слоя доли точек вне отрезка.
- `t_sec` — wall-clock при параллельных частях, не тайминг (ml-правило 6).
