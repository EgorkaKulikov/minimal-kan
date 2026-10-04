---
experiment: EC3
paper: new-kan2
stochastic: true
depth: 2
seeds: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
replicates: 10
replicate_kind: seeds
metric: D (расстояние функций рёбер первого слоя до допустимых структур), q=D/D_floor(B), D_2; успешность зерна по относительной L2-ошибке E на сетке 101x101
normalization: sup1
precision: float64
noise_floor: 1e-13
---

# Заметки о воспроизводимости EC3

План: `experiments/plans/experiment-plan-EC-p3.md`, `-EC-p5.md` (v4); допущения A-27, A-29 (в), A-31. Статус: 37 частей, все rc=0 (`raw/logs/ec-all.log`, wall 2565 с); сводка `raw/EC3-summary.txt`, отчёт `reports/results-EC3{,-p2}.md`. Новых прогонов при составлении сводки не было.

## Реплики и нормировка

`replicate_kind: seeds` — зёрна инициализации 1–10, парные по вариантам (θ*, δ=±0.05, B, CB3, CHEB, RBF, оракул h); seed данных общий (12345, N_TR=2000). [2,1] МНК и инициализация на точных структурах (калибровка (i)) детерминированы (`replicate_kind: none` в записях). Нормировка `sup1`: цели масштабируются к sup|u|=1 (`ec3_common.u_scale`, A-15).

## Команды запуска (от корня репозитория)

```bash
P=4 NT=2 bash papers/new-kan2/experiments/scripts/rerun_ec.sh ec3
perl -e 'alarm shift; exec @ARGV' 420 .venv-kan/bin/python papers/new-kan2/experiments/scripts/run_ec3.py --part sep_221_B --targets sep --archs 221 --vars B --seeds 1-10
.venv-kan/bin/python papers/new-kan2/experiments/scripts/run_ec3.py --part lsq21 --targets add sep sepE comp --archs 21 --vars spec spec+0.05 spec-0.05 B
.venv-kan/bin/python papers/new-kan2/experiments/scripts/run_ec3.py --part init --targets sep sepE comp --archs 221 241 --vars spec-i
.venv-kan/bin/python papers/new-kan2/experiments/scripts/summarize_ec3.py
```

Части `run_ec3.py`: `--targets` sep, sepE, comp; `--archs` 221, 241; `--vars` spec, spec+0.05, spec-0.05, B; для 221 также CB3, CHEB, RBF, oracle (sepE, comp). `rerun_ec.sh ec3` перечисляет 37 частей, возобновляет по наличию `raw/EC3-<part>.json`, выставляет потоки BLAS и torch.

Выход: `raw/EC3-<цель>_<арх>_<вариант>.json`, `raw/EC3-lsq21.json`, `raw/EC3-init.json` (поля `protocol`, `stamp`, `records`); проба — `raw/probe/EC3-probe.txt`.

## Окружение и протокол

- Python 3.12.4, macOS-15.5 arm64; `torch_num_threads` 2, 4 части параллельно, лимит части 420 с. Версии torch, numpy, sha256 скриптов EC3 и модулей `src/kan2` — в поле `stamp` каждого JSON (`tools/repro_stamp.py`).
- git HEAD `dd34f5b`, дерево грязное (`dirty: true`, 10 изменённых путей): воспроизведение по sha256 из штампа.
- Обучение (протокол EC2/ES5): MSE на 2000 точках; Adam 3000 шагов, lr 1e-3; LBFGS(lr=1, max_iter=20, max_eval=25, history_size=100, допуски 0, strong_wolfe) — 25 вызовов `step`. Инициализация N(0, 0.1²); n=8 интервалов на ребро (10 коэффициентов; кубические — 7 интервалов), запас второго слоя 0.2; CHEB степени 9, RBF m=10; float64.
- Метрики (p3): D, S*, D_2 — на 2001 точке отрезка входа; ребро мёртвое при ‖φ−φ̄‖₂<1e-8; D_floor(B) — детерминированно; успешное зерно — E_test≤1e-3 (основной), E_test≤1e-2 (вторичный, A-31).
- `t_sec` — wall-clock при параллельных частях, не тайминг (ml-правило 6).
