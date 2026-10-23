# Результаты ES1 и ES3 (роль 13)

Статус: численные наблюдения, прогон 2026-10-02; независимая валидация чисел не проведена. Новизна не утверждается. Все числа — из `raw/*.json` через `scripts/summarize_es.py` (→ `raw/ES-summary.txt`) и `tables/*.md`.

## 1. Воспроизведение (корень репозитория, `W="perl -e 'alarm shift; exec @ARGV' 300"`, `S=papers/new-kan2/experiments/scripts`)

```
$W .venv-kan/bin/python $S/run_es1.py --eps 0.1,0.01 --part a      # raw/ES1-bl-a.json, 7.4 s
$W .venv-kan/bin/python $S/run_es1.py --eps 0.001,0.0001 --part b  # raw/ES1-bl-b.json, 7.4 s
$W .venv-kan/bin/python $S/run_es3.py                              # raw/ES3-odes.json, 2.2 s
$W .venv-kan/bin/python $S/make_tables_es.py                       # tables/ES1-*.md, ES3-odes.md
$W .venv-kan/bin/python $S/summarize_es.py > raw/ES-summary.txt
```

Sympy (`es_exact.sympy_checks`, `raw/ES-sympy.txt`): 23 проверки, все `0` — ES1 f2; ES3 (a) уравнение, ГУ, u', u'', совпадение с формой 1−ch((t−½)/ε)/ch(1/(2ε)); (b); (c), (d) уравнение, ГУ, u', u''. Первая попытка: `ES3a_cosh_form` не упростилась без `rewrite(exp)`, исправлено. Подстановка `problem()` численно: невязка ≤2.3e-16.

## 2. Клетки

| эксперимент | клеток | ok | error |
|---|---|---|---|
| ES1-a (ε=1e-1, 1e-2) | 624 | 624 | 0 |
| ES1-b (ε=1e-3, 1e-4) | 624 | 596 | 28 |
| ES3 | 184 | 184 | 0 |

ES1, 28 error: все EP, ε=1e-4, `FloatingPointError: non-finite basis values at collocation points`. q·h_max (q=2/ε): у ошибочных 2002…4997, у конечных ≤1250. Конфигурации (сетка, N): uniform 8; shishkin_right 8, 16; geometric 8, 16, 32, 64 — 7 × 2 f × 2 схемы = 28.

Скрытые ошибки: 6 клеток со `status="ok"`, но E=E_layer=inf — EP, ε=1e-3, f1 и f2 × {shishkin_right N=8 quarter; geometric N=8 quarter; shishkin_right N=16 node04}; cond 16…80, ранг полный. Базис конечен в точках коллокации, но не на тестовой сетке (q·h_max=248…496 по `ES-smoke.txt`). Проверка конечности в `es_common.run_cell` охватывает только точки коллокации. В таблицах — «—».

ES3: ошибок нет; клеток с `exist_ok=False` нет.

## 3. H-ES1 — опровергнута (`tables/ES1-hypothesis.md`)

78 сравнений E_layer(B)→E_layer(TE) на f2: 75 WIN, 1 PARITY, 2 LOSS. Все не-WIN — node04 × geometric:

| клетка | TE E_layer | TE E0_layer | B E_layer | B/TE |
|---|---|---|---|---|
| `ES1-bl-a.json:f2,0.01,32,geometric,node04` | 3.36e-2 | 1.65e-6 | 1.74e-2 | 0.52 PARITY |
| `ES1-bl-a.json:f2,0.01,64,geometric,node04` | 3.15e-2 | 8.51e-7 | 3.46e-3 | 0.11 LOSS |
| `ES1-bl-b.json:f2,0.001,64,geometric,node04` | 3.12e-2 | 4.42e-9 | 4.84e-3 | 0.16 LOSS |

Пространство TE приближает слой (E0_layer ≤1.7e-6), проигрыш даёт коллокация node04 на геометрической сетке (cond 2.2e2…1.4e3). quarter: 39/39 WIN, отношения 4.8…1.8e6 (минимум — geometric, (1e-2, 64)); node04: uniform 8.7…107, shishkin_right 2.5…8.7.

Верификация тождества f1/TE: 96 клеток, max E=8.06e-14 (`ES1-bl-a.json:f1,0.1,64,uniform,node04,TE`), клеток с E≥1e-13 — 0.

## 4. Двухфакторное разложение log10 E_layer (f2; {B, TE, EP} × 3 сетки)

Рассчитано для 22 из 32 троек (схема ∈ {quarter, node04}, ε, N). Исключены 10: все 8 троек ε=1e-4 (EP error); quarter (1e-3, 8) и node04 (1e-3, 16) — скрытые inf из §2. Ведущий фактор — порождающая в 21 из 22: quarter SS_gen 9.0…1.35e4 против SS_grid 0.02…1.65e3. Исключение — node04 (0.1, 16): SS_gen 0.53, SS_grid 0.62, SS_res 0.58 (разложение неинформативно). При ε=1e-3 SS_res (quarter 1807…3304) сопоставим с SS_grid и больше его: взаимодействие «порождающая × сетка» существенно, аддитивная модель описывает данные плохо.

## 5. H-ES3.1 — не опровергнута

(a) H: 32 клетки, max E=5.34e-14 (`ES3-odes.json:a,0.001,64,shishkin_both,H`); (b) ET: 4 клетки, max 1.55e-14 (`b,64`); (c) T3: 4 клетки, max 1.87e-14 (`c,64`). Клеток с E≥1e-13 — 0. Вне гипотезы E_d2 выше порога: (a) 2.18e-13, (c) T3 1.10e-12.

## 6. H-ES3.2 — не опровергнута

(d), `ES3-odes.json:d,None,N,uniform,*`.E:

| N | B | T1 | T3 | B→T1 | T1→T3 |
|---|---|---|---|---|---|
| 8 | 1.10e-2 | 8.97e-3 | 1.07e-4 | 1.22 PARITY | 83.5 WIN |
| 16 | 2.76e-3 | 2.25e-3 | 2.62e-5 | 1.23 PARITY | 85.7 WIN |
| 32 | 6.90e-4 | 5.63e-4 | 6.52e-6 | 1.23 PARITY | 86.3 WIN |
| 64 | 1.73e-4 | 1.41e-4 | 1.63e-6 | 1.23 PARITY | 86.4 WIN |

(c), контроль: B→T1 = 1.23 при всех N (PARITY) — T1, согласованная с замороженным оператором, выигрыша у B не даёт.

## 7. Коллокация против наилучшего приближения: E/E0>10 (обе ≥1e-13)

ES1, клетки ok (по E; по E_layer в скобках): B 275/288 (222); TE 56/192 (67); EP 164/164 (164); CB3 266/288 (150); CHEB 202/288 (110). Максимум E/E0 у B: quarter 566, node04 2136, mid 1.4e5 (`ES1-bl-b.json:f2,0.0001,8,geometric,mid,B`: E=1.0e4, E0=7.2e-2).

ES3: B — (b) N=16, 32, 64: 23, 84, 208; (c), (d) все N: 42…338; (a) ε=0.1, N=64: 15. T1 в (c), (d): 38…308; T3 в (d) N=32, 64: 17, 33; CB3 до 8937 (`c,64`); CHEB в (a) на shishkin_both до 9140 (`a,0.0001,64`: E=3.97e2).

Наблюдение: разрыв у B растёт с N. В (c) E(B) убывает в 64 раза при N 8→64, E0 — в 483 раза (порядки около 2 и 3). Предел даёт схема коллокации quarter, а не пространство.

## 8. Отклонения от плана

1. План ES1 §5: «8 из 48 конфигураций», но перечень плана и прогон дают 7.
2. 6 скрытых inf-клеток со `status="ok"` (§2) в плане не предусмотрены; их надо перевести в error, расширив проверку конечности на тестовую сетку. Это решение передаётся автору скриптов, скрипты прогона не менялись.
3. `make_tables_es.py` исключённые тройки разложения не отмечает (план требует); перечень — в §4.
4. Добавлены: проверки (a), (c), (d) в `es_exact.sympy_checks`; скрипт `summarize_es.py` (только чтение JSON).

## 9. Отрицательные результаты

- H-ES1 опровергнута на node04 × geometric (3 из 78).
- T1, выбранная по оператору, не выигрывает у B ни в (c), ни в (d).
- EP неприменима при ε=1e-4 в 7 из 12 конфигураций; при ε=1e-3 в 3 конфигурациях даёт inf на тестовой сетке.
- B с mid при ε=1e-4 на geometric N=8 даёт E=1.0e4.


## Исправление r2

N3. Причина: производная правого ядра EP K_R'(v)=e^{pv−qh}·expm1((q−p)v)/(q−p) в кэше Q'_k (v=h) при (q−p)h>709 давала 0·inf=NaN. Новая форма −e^{q(v−h)}·expm1(−(q−p)v)/(q−p) без e^{+z} (`families.py`). Против `reference_mp.basis_values` (p/q=0,5, q·h∈{10,50,200,1e3,5e3}, равномерная и Шишкина, N=8): max|Δω|/max|ω| ≤ 4,5e−16 (`tests/raw/ep-large-qh-r2.txt`).
N4. `run_cell` проверяет конечность u_h и всех метрик E* на тестовой сетке; иначе status="error" с причиной.
Клетки error в ES1-bl-b: было 28 (EP, ε=1e−4, «non-finite basis values at collocation points», q·h_max 2002…4997) + 6 клеток EP ε=1e−3 со status="ok" и E=inf; стало 17 (все EP, «non-finite error on the test grid», max|u_h| ~1e157…1e161 при cond ≤ 80, q·h_max 245…3512; uniform — без ошибок). Клеток ok с неконечной E_layer: 0. Причина роста u_h на тестовой сетке при умеренном cond не установлена — открытый пункт для следующего шага (сетки geometric, shishkin_right).
H-ES1 (B→TE, f2, E_layer): 75 WIN / 1 PARITY / 2 LOSS — без изменений (EP в H-ES1 не входит).
Двухфакторное разложение: строка EP n=164 (E/E0>10: 164; E_layer/E0_layer>10: 164) → n=175 (173; 175); строки B, TE, CB3, CHEB без изменений. Старый JSON: `raw/ES1-bl-b.before-fix-r2.json`.
