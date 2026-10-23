# План EX, часть 7: объём, файлы, решения

| блок | прогонов | части ≤7 мин (`raw/probe/EX-rerun-list-A46.txt`) |
|---|---|---|
| EX1: 10 целей × 16 уровней × 11 c + плотный n + RBF c=1; цели θ̂ₙ (3) — RBF-w с c по зашумлённой валидации × 5 зёрен (M3) | 13 записей (10+3), ≈2e3 МНК | 1 (EX1_all; проба на 3 целях — 4.9 с) |
| EX2 МНК: 9 вариантов (B, CB3, CHEB, RBF, RBF-w, δ±, FOURIER, θ*) + θ̂ₙ × 5 зёрен данных | 14 записей | 1 (EX2_lsq) |
| EX2 обучение [1,1], 11 вариантов (9 + θ̂ₙ + MLP) × 10 зёрен | 110 | 3 (EX2_train_s1-4, _s5-7, _s8-10; A-45 m2) |
| EX2-t тайминг | — | 1 (EX2t_ET15: P=1, NT=1, отказ при других процессах, `ps` до/после) |
| EX3: 2 цели × 2 арх. × 4 (θ*, δ±, B) × 10, `run_ec3.py --save-edges` | 160 | 16 (EX3_<цель>_<арх>_<вар>) |

Итого 22 части (EX1 1, EX2 4, EX2-t 1, EX3 16). EX3 — 10 зёрен × медиана 7–15 с (EC3) ≈1.2–2.5 мин на часть; P=4 ⇒ 6 волн ≤7 мин ≈ ≤40 мин (ожидаемо ≈15) + тайминг ≤7 мин отдельно. Риск: в EC3 у sepE есть записи 725–915 с (t_sec max); если зерно превысит TMAX, часть дозапускается по зёрнам; повторное превышение — в отчёт, без смены протокола.
`scripts/rerun_ex.sh`: группы ex1, ex2, ex2t, ex3; `--list`; логи `raw/logs/ex-<часть>.log`, итог `RERUN DONE rc=` в `raw/logs/ex-all.log`; EX3 пишет только `raw/EC3x-EX3_*.{json,npz}` (EC3-*.json не трогаются; `run_ec3.py` не меняется — `--out` есть).
Скрипты (все написаны): `run_ex1.py` (+`ex1_rbfw.py`, `ex1_cells.py`), `run_ex2.py` (+`ex2_common.py`, `ex2_interp.py`, `ex2_io.py`), `ex2_timing.py`, `ex3_extended.py` (+`ex3_ext_lib.py`, `ex3_rule.py`), `summarize_ex.py` (+`ex_sum_lib.py`, `ex_sum_ex1.py`; INTEGRITY: EX1 13, EX2_lsq 14, обучение 110, EX3 160 — `summarize_ex.py` L17), `rerun_ex.sh`; пробы — `ex_probe.py`, `ex3_probe.py`, `ex3_filter_calib.py`, `ex12_smoke.py`, `ex_sum_sign_synth.py`.
Вывод: `raw/EX1-all.json`, `raw/EX2-lsq.json`, `raw/EX2-EX2_train_s*.json`, `raw/EX2-timing.json`, `raw/EC3x-EX3_*.{json,npz}`, `raw/EX3-extended.{txt,json}`, `raw/EX-summary.txt`; `reports/results-EX{1,2,3}.md`; строка EC4 — после роли 12.
Решения супервизора — A-41…A-46.
