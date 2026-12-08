# Adaptive multilayer MS-KAN: Section 8.3 experiments

This research addendum keeps the package API and the original experiments unchanged. It adds a structured two-layer experiment and an opt-in hidden-range constraint for training with nonnegative partition-of-unity bases. It is based on the supplied `main` ZIP snapshot (SHA-256 `40612c15aaff0e4b4382d17819765f9e33cf36035367ad34f75fa1f8b1647991`).

## Reproduce

Linux CPU, Python 3.13.5, PyTorch 2.10.0+cpu, NumPy 2.3.5, SciPy 1.17.0, one Torch thread. The paper's reference environment uses different versions (Torch 2.13.0 and NumPy 2.5.2). Run from this directory, with `REPO` pointing to the repository root and fresh output paths:

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PYTHONPATH="$REPO/src" python test_range_projection.py
python verify_portable.py --repo "$REPO" --out ./replay_new
python verify_portable.py --repo "$REPO" --out ./fresh_new --fresh
python rotation_pilot.py --repo "$REPO" --out ./rotation_new
```

## Structured adaptive two-layer model

The hidden layer is a normalized learnable rotation of the two inputs. Each of the two output edges has 12 coefficients and its own generating space from `B, T2, T4, H1, H3`. Each candidate pair has its own training-only scalar angle search and joint SVD least-squares fit. Validation alone selects the spaces. The three modes are `B2`, best common output space, and independent output spaces. Selections are recorded before evaluating the test data. The equivalent `[2, 2, 1]` KAN stores 72 spline coefficients, but its first-layer coefficients are constrained to a rotation: there are 24 fitted output coefficients (one redundant constant direction) and one learned angle.

The target is `sin(gamma*u + 0.2) + 0.6*(cosh(kappa*v) - 1)` in normalized rotated coordinates. The two purpose-built targets use matched (angle .37, gamma 4, kappa 3) and detuned (angle .57, gamma 3.4, kappa 2.7) parameters. Each has 10 independent sample splits of 1200/300/3000 training/validation/test points. The first three splits were an exploratory pilot retained unchanged. There is no post-test selection of individual successful seeds.

| Median test RMSE | Matched | Detuned |
| --- | ---: | ---: |
| B2 | 2.968e-3 | 1.705e-3 |
| Common | 2.977e-3 | 1.714e-3 |
| Independent | 2.341e-9 | 5.929e-4 |

Independent selection beats the common-space control in all 20 paired comparisons and chooses T4/H3 on every split. `rotation_10/` contains all candidates, selection records and all 60 test results, not just the winners. `KAN.forward` agrees with the design-based model to within 1.96e-14. The experiment is exploratory, not prospectively preregistered. The numbers of candidate pairs differ (1/5/25), so this establishes approximation accuracy, not equal search cost. This is a structured nonadditive two-layer KAN, not an unrestricted nonlinear-hidden-layer KAN.

## Hidden-range fix

For the tested uniform quadratic bases (B, T2, T4, H1, H3 on ten intervals of [-1, 1]), the basis functions are nonnegative and sum to one. The local kernel is increasing over a grid step (for the trigonometric cases gamma*h < pi), so each of the two outer active weights is in [0, 1/2]; the middle weight is their complement. Every edge value is therefore bounded by the minimum and maximum of its coefficient vector. The sum of the incoming minima and the sum of the incoming maxima bound each hidden coordinate throughout the input box.

`range_projection.py` computes this bound and radially rescales all incoming coefficient vectors jointly, in place, so the hidden coordinate stays in [-0.99, 0.99]. This is an opt-in training constraint, not a change to the library's clipping semantics, nor an orthogonal projection. The guarantee is conditional on the basis properties and symmetric working interval, not claimed for arbitrary generating spaces. `range_pilot.py` calls this same helper at initialization and after each optimizer update for every competing model. The deterministic tests check feasible coefficients, in-place behavior, idempotence, invalid arguments, mixed bases over a dense Cartesian grid (including boundaries), and the actual `KANLayer` forward pass.

The corrected general-network example can be run with:

```sh
python range_pilot.py --repo "$REPO" --out ./range_new
```

This example uses all six trainable spline edges, partial variable projection and validation-selected greedy space replacement. It is included to reproduce the range fix. The earlier exploratory general-network runs are not included as experimental artifacts in this change. The constraint eliminated clipping on all three previously tested splits, but robust accuracy superiority over a budget-matched homogeneous control has not been established. The positive comparison above is specifically the structured two-layer model.

## Verification

- `checks/portable_verification.json`: replay of all 80 stored models with hashes, validation argmins and recomputed metrics; maximum absolute metric discrepancy 4.44e-16. All 81 original additive least-squares candidates independently refitted; selected configurations agree.
- `fresh/`: fresh training of eight original cells (first initialization across the two targets and four bases, including the original cubic control solely for reproduction). All selected epochs agree; maximum test RMSE discrepancy 6.03e-12. This is not fresh training of all 80 cells.
- `checks/golden_deltas.json`: original library NN and fit tests had 75 passes, 5 failures at strict golden floating-point equality, and 1 skip in the differing environment (maximum measured golden discrepancy 8.55e-15). No original tests were weakened or changed.
- `checks/clean_pr_verification.json`: all three range regression tests passed; fresh execution of the complete structured experiment reproduced all 60 test RMSEs exactly in the current environment and all 20 paired wins. Re-execution of the corrected general-network example for the first seed reproduced the inline constraint's four selected models and RMSEs exactly, with zero clipping. The original numerical replay was run again as well.

No claim of general multilayer accuracy superiority, scalability, or equality of end-to-end search budgets is made.
