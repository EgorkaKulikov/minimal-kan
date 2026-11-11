# kan2-step-time (former EC2-t and EX2-t, experiments/kan2)

Protocols (frozen plans, quoted, not restated):
- **EC2-t**: `archive/docs/kan2/plans/experiment-plan-EC-p2.md` (§2 «EC2 — время и устойчивость обучения»):
  «EC2-t (после ES5): последовательно, 1 поток (`torch.set_num_threads(1)`; отклонение от A-5 заявлено), прогрев 3
  (отбрасывается), повторы 20, без фоновых процессов, варианты чередуются по кругу.»
  Metric: «t_tol = S_tol^Adam·t_Adam + k_L·t_L по медианам EC2-t — время до точности (З4, Р5)».
- **EX2-t**: `archive/docs/kan2/plans/experiment-plan-EX-p3.md` item 3: «**Время:** t_step — как EC2-t (один процесс,
  `torch.set_num_threads(1)`, прогрев 3, 20 повторов, варианты по кругу); `ps` до/после — все процессы с CPU>5 %
  (в EC2 агент поиска не был виден, m2); чужой процесс >5 % ⇒ повтор. t_tol = S_tol^Adam·t_Adam + k_L·t_L; τ_t —
  попарно для каждой пары (X, Y): τ_t=2·max(med E_tr X, med E_tr Y) (A-45 B1; заменяет A-29 (г) и A-44 (б), те —
  описательно); по зерну — первая контрольная точка с E≤τ_t, затем нижняя медиана; исход — p4.»
  `experiment-plan-EX-p4.md`: «t_tol: τ_t попарно (A-45 B1, `-EX-p3.md` п. 3); одна сторона τ_t не достигла —
  «не сравнимо (достижимость)», обе — «не сравнимо (не достиг никто)»; это не WIN и не LOSS (`ex_sum_lib.t_col`).»

Measurement (former `experiments/kan2/scripts/ec2_timing.py`, `ex2_timing.py`): repeat = 50 Adam steps (time per
step) + 1 LBFGS step call on persistent optimizers, init seed 1, full batch of the EC2 / EX2 training data;
LBFGS evaluations per call recorded (EC2-t). Reproducibility notes: `docs/kan2/reproducibility/reproducibility-notes-EC2t.md`.

Hypothesis (verbatim, `experiment-plan-EC-p2.md`):
- **H-EC2a.** В каждой клетке [2,R,1] отношение медиан времени шага спец./B ≤1.10. Опровергается одной клеткой >1.10.

EX2-t has no own hypothesis: its t_tol column enters the EX2 = EC5 row (A-4 outcomes, EC4 recommendation, H-EC5),
which is analysed with the training part (suite kan2_compare_e).

Stored verdicts / numbers: `experiments/kan2/raw/EC2-summary.txt` «H-EC2a: REFUTED» (ratio_adam P1k2 1.228, P2m2
1.183; [1,1] 1.93 / 2.58 / 2.99); `raw/EX-summary.txt` t_tol column {'LOSS': 9, 'PARITY': 3}. No new hypotheses.

Manuscript (new-kan2): sec1, sec8 «Время шага», sec9 (ratios 1.18–1.23 and 1.93–2.99); sec8 tab:C-damped row
«время до точности» (0 / 3 / 9) and the paragraph before it (0.712 vs 0.245 ms, ×2.9; 1600 vs 1500 Adam steps, ×1.07).
