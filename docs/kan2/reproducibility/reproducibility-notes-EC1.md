---
experiment: EC1
paper: new-kan2
stochastic: true
depth: 1
seeds: [1, 2, 3, 4, 5]
replicates: 5
replicate_kind: seeds
metric: N_tol(τ) — наименьшее число параметров скана с E≤τ (A-28, рядом строгое ml-16); E, E_d1, E_d2 — ошибки прямого МНК на тестовой сетке ES1 (`ec1_util.cell`)
normalization: none
precision: float64
noise_floor: 1e-8
---

# Заметки о воспроизводимости EC1

План: `experiments/plans/experiment-plan-EC{,-p4}.md` (заморожен 2026-10-03), допущения A-26…A-31 (`assumptions.md`). Статус: 20 частей прогнаны, все rc=0 (`raw/logs/ec-EC1_*.log`); слияние `raw/EC1-all.json` (90 пар, `partial: false`); сводка `raw/EC1-summary.txt`, отчёт `reports/results-EC1{,-p2}.md`.

## Реплики и нормировка

Стохастична только ветка θ̂ₙ (A-29 (а), A-30): `replicate_kind: seeds` — зёрна ДАННЫХ 1–5 (шум σ·‖f‖∞·N(0,1), σ=0.01, `ec1_dense.noisy`), поиск θ̂ один раз на зерно при n=4; N_tol — медиана по зёрнам («недостижимо» = +∞). Остальные параметризации детерминированы (`seeds: none` в штампе). Обучения нет (прямой МНК), поэтому нормировка целей не применяется (`normalization: none`): цели ES1/ES2/ES3 берутся как есть, шум масштабируется ‖f‖∞. Поле `noise_floor` взято из списка τ плана для E (младший уровень); машинный пол ошибки не замерялся.

## Команды запуска (от корня репозитория)

```bash
# части (точные аргументы — в raw/logs/ec-EC1_*.log), alarm 420 с на часть
perl -e 'alarm shift; exec @ARGV' 420 .venv-kan/bin/python papers/new-kan2/experiments/scripts/run_ec1.py --part <часть> ...
# слияние по кэшу частей (команда из stamp.command)
.venv-kan/bin/python papers/new-kan2/experiments/scripts/run_ec1.py --part all --targets f2:0.01 f2:0.001 ET:0.5,3 ET:1,5 EP:2,7 TE:20 es3b es3a:0.01 es3c es3d --hatn ET:1,5 EP:2,7 TE:20
# сводка (без новых подгонок: плотное n только из кэша)
.venv-kan/bin/python papers/new-kan2/experiments/scripts/summarize_ec1.py
```

Выход: `raw/EC1-<цель>[-hat|-hatn].json` по частям, `raw/EC1-all.json` (`stamp`, `params`, `pairs`, `censor`), `raw/EC1-summary.txt`. Сводка проверяет, что `ec1_dense.classify` по кэшу воспроизводит записанный `censor` (`EC1-summary.txt:L2`: True).

## Окружение и протокол

- Python 3.12.4, macOS-15.5 arm64, 8 CPU; потоки BLAS 2; torch 2.13.0, numpy 2.5.2, scipy 1.18.1; штамп 2026-10-03T03:42:40Z; sha256 15 файлов скриптов и модулей — в `stamp.files`.
- git HEAD `dd34f5b`, дерево грязное (`dirty: true`, 10 путей): воспроизведение по sha256 из штампа.
- Скан N_par: 16 уровней 4…256 (`params.levels`), aux 64, 128 (`forced_unreached`); τ: E — 1e-2…1e-8, E_d1, E_d2 — 1e-1…1e-6. Сумма `wall` пар 293 с.
