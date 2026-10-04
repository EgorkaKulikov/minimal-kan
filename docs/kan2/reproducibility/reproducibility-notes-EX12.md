---
experiment: EX12
paper: new-kan2
stochastic: true
depth: 1
seeds: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
replicates: 10
replicate_kind: seeds
metric: EX1 — N_tol по МНК-скану (строгое ml-16 и A-28); EX2 — относительная L2-ошибка E, N_tol, t_tol при попарном τ_t (A-45 B1), e_θ^fit описательно
normalization: none
precision: float64
noise_floor: 1e-13
---

# Заметки о воспроизводимости EX1 и EX2 (=EC5)

План: `experiments/plans/experiment-plan-EX.md`, `-EX-p2.md`…`-EX-p10.md` (заморожен 2026-10-04); допущения A-41…A-47. Отчёт `reports/results-EX12{,-p2,-p3,-p4}.md`. Сводка `raw/EX-summary.txt`, целостность — L67–L69 (INTEGRITY PASS).

## Реплики и нормировка

EX1 детерминирован (`raw/EX1-all.json` `stamp.seeds`: none (deterministic)); в клетках θ̂ₙ реплики — 5 зёрен данных (M3, σ=0.01, валидация seed 100+q; `-EX-p2.md:L5`). EX2: `replicate_kind: seeds` — 10 зёрен обучения на вариант (части s1-4, s5-7, s8-10), 11 вариантов, 110 записей, все `status: ok`. Нормировка `none`: цель ET(1,5) на [0,4] при [1,1] не масштабируется, как в EC1/EC2 (`reproducibility-notes-EC2.md`). E ниже 1e-13 не разрешается; e_θ^fit на точной цели 3.5e-16 (`raw/EX2-lsq.json` `e_fit_exact`).

## Запуск

Команды (от корня репозитория; строки взяты из `stamp.command` соответствующих JSON):

```bash
.venv-kan/bin/python papers/new-kan2/experiments/scripts/run_ex1.py --part EX1_all --out papers/new-kan2/experiments/raw/EX1-all.json
.venv-kan/bin/python papers/new-kan2/experiments/scripts/run_ex2.py --part EX2_lsq --lsq --out papers/new-kan2/experiments/raw/EX2-lsq.json
.venv-kan/bin/python papers/new-kan2/experiments/scripts/run_ex2.py --part EX2_train_s1-4 --train --seeds 1-4 --out papers/new-kan2/experiments/raw/EX2-EX2_train_s1-4.json
.venv-kan/bin/python papers/new-kan2/experiments/scripts/run_ex2.py --part EX2_train_s5-7 --train --seeds 5-7 --out papers/new-kan2/experiments/raw/EX2-EX2_train_s5-7.json
.venv-kan/bin/python papers/new-kan2/experiments/scripts/run_ex2.py --part EX2_train_s8-10 --train --seeds 8-10 --out papers/new-kan2/experiments/raw/EX2-EX2_train_s8-10.json
.venv-kan/bin/python papers/new-kan2/experiments/scripts/summarize_ex.py
```

Команда тайминга в `raw/EX2-timing.json` не записана (ключа `stamp` нет) — пробел воспроизводимости, передаётся роли 12. Части и коды возврата — `raw/logs/ex-all.log` (P=4, NT=2, TMAX=420; EX1_all rc=0 L5; EX2_lsq и 3 части обучения rc=0 L8–L12; пакет — `scripts/rerun_ex.sh`). Первая попытка EX1 — rc=1 (L2), отладочная печать `run_ex1.py:66`, `round-log.md:L1191`. Функции исходов — `scripts/ex_sum_lib.py`.

Выход: `raw/EX1-all.json`, `raw/EX2-lsq.json`, `raw/EX2-EX2_train_s{1-4,5-7,8-10}.json`, `raw/EX2-timing.json`, `raw/EX-summary.txt`.

## Окружение и протокол

- Python 3.12.4, torch 2.13.0, numpy 2.5.2, scipy 1.18.1, macOS-15.5 arm64, 8 CPU; sha256 скриптов — `stamp.files` (`tools/repro_stamp.py`); git HEAD `dd34f5b`, дерево грязное (13 путей) — воспроизведение по sha256.
- EX1: 10 целей × 16 уровней × сетка c {0.5…16} (11 значений), c* — argmin E_val на валидационной сетке, допуск 1e-3, rcond 1e-13 (`raw/EX1-all.json` `params`); флаг `c_edge` при c*=16.
- EX2: обучение как EC2 (Adam + LBFGS, float64); части параллельно — `t_train` не тайминг (ml-6). Тайминг — отдельный прогон: 1 процесс, 1 поток (все `*_NUM_THREADS`=1), прогрев 3, 20 повторов, варианты по кругу, `valid: true` (`raw/EX2-timing.json`, `replicate_kind: timing`).
- Отказ — A-17 (E≥0.5 или нечисловое E); отказов нет (`raw/EX-summary.txt:L68`).

## Штамп тайминга (валидация M-2)

`ex2_timing.py` штамп не пишет. Штамп окружения для `raw/EX2-timing.json` снят **после прогона** инструментом `tools/repro_stamp.py` — `raw/EX2-timing.stamp.json` (поле `note`: post-hoc; sha256 файла тайминга и логов `logs/ex-EX2t-ps-{before,after}.txt`). Окружение не менялось между прогоном (2026-10-04 02:38) и снятием штампа.
