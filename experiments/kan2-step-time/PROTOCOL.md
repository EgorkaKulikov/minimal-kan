# kan2-step-time (former EC2-t and EX2-t, experiments/kan2)

> Translation note: English translation of the original protocol passages and quotations. Cyrillic rule sublabels are transliterated (a, b, v, g, d); experiment IDs, numeric values, and formulas are retained.

Protocols (English translations of the frozen plans, not new formulations):
- **EC2-t**: `archive/docs/kan2/plans/experiment-plan-EC-p2.md` (§2 "EC2 — training time and stability"):
  "EC2-t (after ES5): sequential, 1 thread (`torch.set_num_threads(1)`; deviation from A-5 declared), warm-up 3
  (discarded), 20 repeats, no background processes, variants cycle in round-robin order."
  Metric: "t_tol = S_tol^Adam·t_Adam + k_L·t_L using EC2-t medians -- time to tolerance (Z4, R5)".
- **EX2-t**: `archive/docs/kan2/plans/experiment-plan-EX-p3.md` item 3: "**Time:** t_step as in EC2-t (one process,
  `torch.set_num_threads(1)`, warm-up 3, 20 repeats, variants in round-robin order); `ps` before/after lists all processes with CPU>5 %
  (the search agent was not visible in EC2, m2); another process >5 % ⇒ repeat. t_tol = S_tol^Adam·t_Adam + k_L·t_L; τ_t is
  paired for every pair (X, Y): τ_t=2·max(med E_tr X, med E_tr Y) (A-45 B1; replaces A-29 (g) and A-44 (b), which are
  descriptive); per seed, use the first checkpoint with E≤τ_t, then the lower median; outcome follows p4."
  `experiment-plan-EX-p4.md`: "t_tol: paired τ_t (A-45 B1, `-EX-p3.md` item 3); one side does not reach τ_t gives
  'not comparable (reachability)', both sides gives 'not comparable (neither reached)'; this is neither WIN nor LOSS (`ex_sum_lib.t_col`)."

Measurement (former `experiments/kan2/scripts/ec2_timing.py`, `ex2_timing.py`): repeat = 50 Adam steps (time per
step) + 1 LBFGS step call on persistent optimizers, init seed 1, full batch of the EC2 / EX2 training data;
LBFGS evaluations per call recorded (EC2-t). Reproducibility notes: `docs/kan2/reproducibility/reproducibility-notes-EC2t.md`.

Hypothesis (English translation, `experiment-plan-EC-p2.md`):
- **H-EC2a.** In every [2,R,1] cell the ratio of median step times special/B is ≤1.10. Refuted by one cell >1.10.

EX2-t has no own hypothesis: its t_tol column enters the EX2 = EC5 row (A-4 outcomes, EC4 recommendation, H-EC5),
which is analysed with the training part (suite kan2_compare_e).

Stored verdicts / numbers: `experiments/kan2/raw/EC2-summary.txt` «H-EC2a: REFUTED» (ratio_adam P1k2 1.228, P2m2
1.183; [1,1] 1.93 / 2.58 / 2.99); `raw/EX-summary.txt` t_tol column {'LOSS': 9, 'PARITY': 3}. No new hypotheses.

Manuscript (new-kan2): sec1, sec8 "Step time", sec9 (ratios 1.18–1.23 and 1.93–2.99); sec8 tab:C-damped row
"time to tolerance" (0 / 3 / 9) and the paragraph before it (0.712 vs 0.245 ms, ×2.9; 1600 vs 1500 Adam steps, ×1.07).
