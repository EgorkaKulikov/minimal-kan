# edge-evaluation-cost (former T-ML-12c): evaluation cost at equal accuracy

This experiment was declared and frozen before its timing run under the ID **T-ML-12c** ("c" = compute; not
the metric files `T-ML-12c-p8/p9` of T-ML-12). The binding protocol is the chain of files kept verbatim in
`../paper-ml/protocols/source/` (Russian, written before any timing run); this page only points to them.
Nothing here amends the protocol.

## Binding files (later amends earlier)
- `T-ML-12c-p1.md` -- question, methods, plan (draft-before-run, 2026-10-22);
- `T-ML-12c-p2.md` -- hypotheses HC-train / HC-inf, rival rule, exclusions, Holm, outcome wording (§5, M1-M6);
- `T-ML-12c-p3.md` -- load-robust measurement: per-layer minimum (L2), cell blocks (L1), noise rule (L3), warm-up (L4);
- `T-ML-12c-p4.md` -- equal sample duration t0 = 0.1 s (M1), CPU/wall rule (M2), noise share > 20 % (M3), K* bounds (m6).

## Question
Per-edge evaluation cost (forward = inference, forward + backward = training step) of one layer, batch
4096, single-thread CPU, float64, PyTorch eager, at the parameter count P_eps that each edge needs for the
test RMSE eps (taken from param-efficiency / T-ML-12): minimal-spline edge with data-selected space against
the cheapest global edge {Chebyshev, Fourier, periodic Fourier, RBF} that reaches eps.

## Hypotheses (p2 §5, quoted in English from the docstring of the former `analyse12c.py`)
- **HC-train** (forward + backward) and **HC-inf** (forward), class-C targets (c_*) at eps_H:
  r = cost(rival) / cost(phi_hat); sign test, Holm over the two (alpha 0.025, then 0.05); testable only if
  n >= 7; equivalence: median r and its 95 % sign-method CI inside [0.8, 1.25].
- eps switch: eps_H = 1e-5; if >= 6 of the 12 class-C targets have no global base reaching 1e-5,
  eps_H = 1e-3 and 1e-5 is descriptive.
- cost(cheb) = min(cheb_loop, cheb_vec); cost(fourier_per) uses the Fourier timing; no global base reached
  while phi did -> cell excluded (conservative).
- **HC-B** (secondary, outside Holm): rival = sparse cubic B-spline at its own node.
- Descriptive: every base separately, t(K) curves, crossover K* (smallest K where phi_hat is cheaper,
  1 thread, float64, d_in = 1), P_eps / K* per cell; sensitivity statistics cpu_min and wall median (p4 M1).
- Outcome wording: `T-ML-12c-p2.md` M5 (frozen; not rewritten here).
