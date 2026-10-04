---
experiment: EC2
paper: new-kan2
stochastic: true
depth: 2
seeds: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
replicates: 10
replicate_kind: seeds
metric: относительная L2-ошибка E_test; S_tol — первая контрольная точка с E_test<=τ; t_tol = S_tol^Adam·t_Adam + k_L·t_L по медианам EC2-t
normalization: sup1
precision: float64
noise_floor: 1e-13
---

# Заметки о воспроизводимости EC2

План: `experiments/plans/experiment-plan-EC-p2.md` §2 (заморожен); допущения A-26, A-29, A-31. Статус: обучение — 45 частей, тайминг EC2-t — 5 частей, все rc=0 (`raw/logs/ec-EC2_*.log`, `ec-EC2t_*.log`); строки `RERUN DONE` для обучения нет (хвост `rerun_ec.sh` правился во время прогона), целостность — `raw/EC2-summary.txt:L2–L5`. Отчёт `reports/results-EC2{,-p2,-p3}.md`. Тайминг — `reproducibility-notes-EC2t.md`.

## Реплики и нормировка

`replicate_kind: seeds` — зёрна инициализации 1–3 при [1,1] (L=1) и 1–10 при [2,R,1] (A-11), парные по вариантам; seed данных 12345 (ES5). Нормировка `sup1` для целей ES5 P1 k=2, P2 m=2 (A-15); цели [1,1] (f2 ε=1e-2, ET(1,5), EP(2,7)) — как в EC1, не масштабируются. E_min ниже 1e-13 не разрешается (`spread_resolution`).

## Команды запуска (от корня репозитория)

```bash
.venv-kan/bin/python papers/new-kan2/experiments/scripts/run_ec2.py --cfg P1k2 --var spec
.venv-kan/bin/python papers/new-kan2/experiments/scripts/run_ec2.py --timing --cfg P1k2
P=4 NT=2 bash papers/new-kan2/experiments/scripts/rerun_ec.sh
.venv-kan/bin/python papers/new-kan2/experiments/scripts/summarize_ec2.py
```

`--cfg`: f2e2, ET15, EP27, P1k2, P2m2; `--var`: B, theta, interp, spec, CB3, CHEB, RBF, FOURIER, а также spec_hat при [1,1] и mlp при [2,R,1].

Выход: `raw/EC2-<cfg>_<var>.json` (`stamp`, `protocol`, `summary`, `records` с контрольными точками) и `raw/EC2t-<cfg>.json`; сводка `raw/EC2-summary.txt`.

## Окружение и протокол

- Python 3.12.4, torch 2.13.0, numpy 2.5.2, macOS-15.5 arm64, 8 CPU; sha256 скриптов и модулей — в `stamp` каждого JSON (`tools/repro_stamp.py`). git HEAD `dd34f5b`, дерево грязное: воспроизведение по sha256.
- Обучение: MSE на N_tr=2000 случайных точках; Adam 3000 шагов, lr 1e-3; LBFGS(lr=1, max_iter=20, max_eval=25, history_size=100, допуски 0, strong_wolfe) — 25 вызовов `step`; без раннего останова; инициализация ml-13, std 0.1; float64; 2 потока torch, части параллельно — `t_train` не тайминг (ml-6).
- Контрольные точки E_test: каждые 50 шагов Adam и после каждого `step` LBFGS (85 на запись).
- τ: [2,R,1] — A-26 (5.58e-4, 8.88e-3); [1,1] — 2·min E_lsq по неоракульным вариантам EC1, не ниже 1e-12 (A-29 (г)).
- Отказ — A-17 (E≥0.5 или нечисловое E).
