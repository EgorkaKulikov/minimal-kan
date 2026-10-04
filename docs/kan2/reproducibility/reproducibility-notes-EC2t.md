---
experiment: EC2-t
paper: new-kan2
stochastic: false
depth: 2
seeds: [1]
replicates: 20
replicate_kind: timing
metric: время шага Adam (блок 50 шагов) и вычисления функции в LBFGS, с; медиана и квартили по 20 повторам
normalization: none
precision: float64
noise_floor: 1e-13
---

# Заметки о воспроизводимости EC2-t (тайминг)

План: `experiments/plans/experiment-plan-EC-p2.md` §2, абзац EC2-t. 5 частей (f2e2, ET15, EP27, P1k2, P2m2), все rc=0 (`raw/logs/ec-EC2t_*.log`); выход `raw/EC2t-<cfg>.json`; сводка `raw/EC2-summary.txt:L6–L65`.

## Реплики

`replicate_kind: timing` — 20 повторов замера при одном зерне инициализации (1), прогрев 3 (отбрасывается), варианты по кругу. Нормировка не применяется: метрика — время.

## Команда (от корня репозитория)

```bash
.venv-kan/bin/python papers/new-kan2/experiments/scripts/run_ec2.py --timing --cfg P1k2
```

## Окружение

- `torch.set_num_threads(1)`, OMP/MKL/OPENBLAS/VECLIB=1 (отклонение от A-5 заявлено в плане); части последовательно; `other_processes_after=[]` во всех 5 JSON.
- Ограничение: во время тайминга работал исполнитель поиска литературы (сетевые запросы), список процессов его не охватывает.
- Python 3.12.4, torch 2.13.0, macOS-15.5 arm64; sha256 скриптов — в `stamp`.
- t_tol = S_tol^Adam·t_Adam + k_L·t_L по медианам — вычисляется из EC2-t и `raw/EC2-<cfg>_<var>.json` (`ec2_timing.py`).
