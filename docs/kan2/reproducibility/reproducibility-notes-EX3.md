---
experiment: EX3
paper: new-kan2
stochastic: true
depth: 2
seeds: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
replicates: 10
replicate_kind: seeds
metric: D^ext (расстояние функций рёбер первого слоя до расширенных семейств A, Q, Q_K^t, Q_K^x, P₂=P₄, P_K), D плана, ближайшее семейство S*, отношение «чужие»/D^ext; успешность зерна по относительной L2-ошибке E_test на сетке 101x101
normalization: sup1
precision: float64
noise_floor: 1e-13
---

# Заметки о воспроизводимости EX3 (= EC3y)

План: `experiments/plans/experiment-plan-EX{,-p5,-p6,-p10}.md` (заморожен 2026-10-04); допущения A-41…A-47. Отчёт: `reports/results-EX3{,-p2,-p3}.md`. Новых прогонов при составлении отчёта не было.

## Реплики и нормировка

`replicate_kind: seeds` — зёрна инициализации 1–10, парные по вариантам (θ*, δ=±0.05, B); seed данных общий (12345, N_TR=2000; поле `protocol` JSON). Перепрогон побитово воспроизводит E_test EC3 (`raw/EX3-extended.txt` L185: равны 160, различаются 0). Калибровки (`raw/probe/EX3-filter-calib.txt`, 5 зёрен шума; `raw/probe/EX3-identities.txt`, sympy) — вне клеток гипотез. Нормировка `sup1`: цели масштабируются к sup|u|=1 (`ec3_common.u_scale`, A-15).

## Команды запуска (от корня репозитория)

```bash
P=4 NT=2 bash papers/new-kan2/experiments/scripts/rerun_ex.sh ex3
.venv-kan/bin/python papers/new-kan2/experiments/scripts/ex3_extended.py
.venv-kan/bin/python papers/new-kan2/experiments/scripts/ex3_seed_count.py
.venv-kan/bin/python papers/new-kan2/experiments/scripts/ex3_filter_calib.py
.venv-kan/bin/python papers/new-kan2/experiments/scripts/ex3_families.py
```

`rerun_ex.sh ex3` перечисляет 16 частей `EX3_<sepE|comp>_<221|241>_<spec|spec+0.05|spec-0.05|B>` и вызывает неизменённый `run_ec3.py --save-edges`; выход — `raw/EC3x-EX3_<цель>_<арх>_<вариант>.{json,npz}` (32 файла), `raw/EC3-*.json` не меняются; логи `raw/logs/ex-EX3_*.log`. Мера: `ex3_extended.py` (библиотека `ex3_ext_lib.py`, правило `ex3_rule.combine`) → `raw/EX3-extended.{txt,json}`, лог `raw/logs/ex3-extended-run.log`; сводка — `raw/EX-summary.txt` L50–L69. Точные аргументы `ex3_extended.py` и прочих скриптов — по их заголовкам; здесь не воспроизводятся.

## Окружение и протокол

- Python 3.12.4, macOS-15.5 arm64; torch 2.13.0, numpy 2.5.2, sympy 1.14.0; `torch_num_threads` 2, до 4 частей параллельно, лимит части 420 с (`rerun_ex.sh` L2). Версии, sha256 скриптов и состояние git — в поле `stamp` каждого JSON `raw/EC3x-EX3_*.json` (`tools/repro_stamp.py`); воспроизведение — по sha256 из штампа.
- Обучение — протокол EC3 без изменений (`reproducibility-notes-EC3.md`): MSE на 2000 точках; Adam 3000 шагов, lr 1e-3; LBFGS (lr=1, max_iter=20, max_eval=25, history_size=100); float64.
- Мера EX3: D^ext — на 201 точке отрезка входа (`raw/EX3-extended.txt` L1), D плана — из JSON (2001 точка); расхождение D на двух сетках до 4.5 % (L185). θ_D=1e-2; основной фильтр E_test≤1e-3 (A-46), E_test≤1e-2 — описательно; клетка проверяема при ≥5 успешных зёрнах; D₂^ext не считается (A-43 (d)).
- `t_sec` в логах — wall-clock при параллельных частях, не тайминг (ml-правило 6).
