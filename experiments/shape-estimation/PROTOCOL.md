# Protocol: shape-estimation (former E8)

There is no separate protocol file for E8 among the author's working protocols (not published); the protocol is the
docstring of the former scripts, quoted verbatim below.  No hypotheses are added here.

## `experiments/paper-ml/E8/scripts/run_e8_shape.py` (lines 3-16)

> E8 -- оценка параметра формы из данных.
>
> Отвечает на замечание рецензента: «откуда пользователь знает gamma или
> kappa? ... является ли это реально применимым inductive bias или просто
> oracle experiment».
>
> Части:
>   1. (Q1) двухэтапная оценка: скан по gamma*h, коэффициенты прямым НК,
>      выбор -- по ВАЛИДАЦИОННОЙ выборке (тест не используется);
>   2. (Q2) совместная градиентная оптимизация (обучаемый параметр формы);
>   3. критерий практичности: попадает ли оценка в окно допуска раунда 1;
>   4. цена оценки против выигрыша;
>   5. режимы отказа: цели без истинного параметра.

Printed rules of the former script (kept): all targets are normalised to ||f||_inf = 1; the shape parameter is
chosen on the VALIDATION sample, test data take no part in the choice; a ratio is not computed when its
denominator is below the machine floor 1e-13 (A10), the table shows a dash; "край диапазона" = низ / верх means
that the optimum lies outside the working range and the result is limited by the reparametrisation, not by the
data (a mandatory diagnostic).  Q2 converged = relative deviation of the final parameter < 5 %.

## `experiments/paper-ml/E8/scripts/run_e810_fixups.py` (lines 4-11)

> Доработки блока E8-E10 по замечаниям валидатора.
>
> Части:
>   A. Корректные агрегаты E8 (истинная медиана вместо верхнего центрального).
>   B. H1 из E10 с НЕСКОЛЬКИМИ seed: медиана и разброс (было -- одиночный прогон).
>   C. Сетка оценивания для E9(D): зависимость абсолютных величин от n_eval.
>   D. Скан крутизны погранслоя e^{-k(u+1)}, k = 2..64 (уточняет вывод E9(C)).
>   E. Цена репараметризации: затухание градиента у границы диапазона.

Part B needs `run_e10_anomaly.py`, which is not in the repository: its stored rows are analysed (criterion 1)
but not recomputed.  Part D is empty in the stored run (`GRANT_Y1_ONLY=1`, year-2 targets skipped).

## Design (former code, unchanged)
- Shape range `ShapeRange()` = (1e-2, 3.0) in gamma h / kappa h; split seeds 20240201 + seed, seeds 11, 12, 13;
  n in {10, 20}.
- Q1 cases: sin(gamma u), gamma = 2..6; trig_full(4); sh(kappa u), kappa = 1.5, 2, 3; hyp_full(3).
  Scan: 40 points logspace over the range, two refinements of 9 points around the best (span max(0.25 v, 1e-3)).
- Q2 cases: sin(4), sin(2), sin(6), trig_full(4), sinh(3), sinh(1.5); starts gamma h in {0.3, 0.8, 1.5, 2.5};
  Adam lr 1e-2, 3000 epochs, KAN [1, 1] without base, coefficients N(0, 0.1^2); data x ~ U[0, 1] (seed
  20240101, 1000 train, 2000 test), u = 2x - 1.  LEGACY: reported rmse = minimum of the TEST error over the
  log points (every 25 epochs and the last).
- Practicality: median of the three Q1 estimates; least-squares ceilings (4001 fit, 20011 eval points) of B, of
  the family at the estimate and at the true parameter.
- Failure modes: two_freq(4) / mixed / runge with T, mixed / runge with H, poly with T; one split (seed 20240201).

## Reported in the manuscript (`papers/grant-kan/paper-ml`, sec6-r1-bspline.tex:63-88, sec3b-shape.tex:15)
Q1 median deviation 1.91 % (true median, part A; not the 2.35 % printed in E8-shape.txt), max 2.84 %;
practicality gain 17.3-742, median 27.6; Q2 converged 59/144 (T 55/96, H 4/48).  Machine-readable in
`results/analysis.json` -> `statements`.
