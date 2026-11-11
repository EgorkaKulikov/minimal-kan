# shape-form-recovery (former ES2 + ES4 + A-37 xcheck, experiments/kan2)

Protocol: former frozen plans `archive/docs/kan2/plans/experiment-plan-ES2.md` (+ `-p2.md`, amendments
A-20..A-23) and `experiment-plan-ES4.md` (amendment A-21); reports `archive/docs/kan2/reports/results-ES2-ES4.md`
(+ `-p2`..`-p5`; the pre-A21 report `results-ES2-ES4.pre-A21.md` is withdrawn and is not a reference).
Cross-check A-37: docstrings of `experiments/kan2/scripts/xcheck_vika.py`, `xcheck_vika_p2.py`.

Hypotheses (verbatim from the plans):
- H-ES2 (p2): «При n=4, K≥200, σ≤0.02 схема даёт «восстановлено» не менее чем в 4 из 5 зёрен для каждой из
  7 целей, s2b и dir — PARITY; STLSQ того же разрешения уступает (LOSS для STLSQ) по E_test и по доле верного
  класса. Опровержение: доля <4/5 хотя бы для двух целей при этих K,σ, или STLSQ — PARITY/WIN. Вторичное
  предсказание: с ростом n (8; диагностика 16) e_θ растёт».
- H-ES4: «(i) Для f1 и ET наклон S4-a по E0 ∈[0.8,1.2] при δ∈[1 %,5 %]; (ii) режим 3 при μ∈{1,100}, σ≤0.01
  даёт e_θ<1 % и PARITY с режимом 1 по E; (iii) режим 2 (оценка по грубой сетке, u∉V для f2) даёт e_θ>1 % и
  LOSS по E для f2 при σ=0.01; (iv) отрицательный контроль смещён: e_θ>10 % хотя бы в одной конфигурации f2.
  Опровержение — нарушение любого из (i)–(iv) по медианам».

Verdicts (stored, reference = A-22 summary `raw/ES24-summary-A22.txt`): H-ES2 s2b REF, dir REF (7/7 targets <4/5);
STLSQ grid-coarse vs dir {'LOSS': 3, 'WIN': 13, 'n/a': 11, 'PARITY': 15} -> REF; oracle upper bound, no verdict;
H-ES4 (i) holds (12 E0 slopes in [0.984, 1.016]), (ii) 8/20, (iii) 3/4, (iv) false.
xcheck: verdict counts per scan in analysis.json (`xcheck_verdicts`).
No new hypotheses are introduced by the migration.
