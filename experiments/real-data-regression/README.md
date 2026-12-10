# Mini-KAN real-data regression: exploratory research and compact follow-up

Base revision `faa4ad215e890489391234aed8e359f06dac49c6`; manuscript v12 (Mini-KAN, Sections 4.2, 4.3, 5 and 6). No library changes or manuscript extension. This is a technical and scientific pilot, not a claim of superiority.

## Data and provenance

UCI Combined Cycle Power Plant (Tufekci & Kaya, DOI 10.24432/C5002N; 9568 rows, 4 features, MW) and Concrete Compressive Strength (Yeh, DOI 10.24432/C5PK67; 1030 rows, 8 features, MPa), CC BY 4.0. CCPP's five sheets are permutations of the same measurements, not independent samples. Hourly dependence cannot be reconstructed without timestamps. Original UCI archives could not be downloaded in the execution environment (DNS); the two pinned GitHub CSV mirrors in `reference/mirror_*.json` were used. Identity to original UCI bytes/values remains unverified. Do not treat these results as a publication benchmark.

CCPP: 41 exact repeated rows, 9527 distinct feature vectors; group by exact feature vector. Concrete: 25 extra exact rows, 992 distinct feature vectors, 427 exact seven-component recipes. Near duplicates are not handled by exact grouping: connected components with coordinatewise absolute differences <=0.5 or <=1 kg/m3 give 329 or 315 groups. At tolerance 1, three components crossed the original train/validation/test splits and 43 reserve observations were connected to the pilot. `reference/concrete_groups_tol1.json` records the conservative repair, giving 150/77/56 train/validation/test, 43 quarantined, 704 reserve rows. Exact groups are not proof of independent physical batches; tolerance-based connected components are a conservative proxy for rounded recipes. Do not reuse the exact-group Concrete pilot as confirmatory evidence. At this initial pilot stage reserve labels were not fitted or evaluated. The later [compact reserved-group study](compact/README.md) has now evaluated both reserves under a separately frozen protocol; they are no longer untouched.

## Completed results

The Node diagnostic `mirror_pilot.mjs` performs regularized additive LS using the uniform-grid closed form. Both datasets, n=5 and n=10, one exploratory grouped split, all 348 candidate fits (126 CCPP + 222 Concrete). Test RMSE in original units:

| Dataset / P | B2 | Common | Independent |
|---|---:|---:|---:|
| CCPP / 28 | 4.012730 | 4.004140 | 4.002910 |
| CCPP / 48 | 3.949535 | 3.950743 | 3.950585 |
| Concrete / 56 | 9.113031 | 9.350153 | 8.889595 |
| Concrete / 96 | 10.605030 | 10.644914 | 10.544436 |

Concrete values above are from the original exact-group split. Independent choice receives more search trials; do not infer a pure architecture effect. CCPP gains are negligible. `audit_additive.py` independently refits the Concrete original pilot by native basis + SVD; all 8 selected RMSEs agree to 1.05e-12, maximum basis discrepancy 1.34e-15. CCPP is not yet independently refitted locally.

`varpro.py` generalizes the range map, gauge and exact reduced Jacobian from `adaptive-multilayer/nonlinear/run.py`. `audit.py` replays all 80 primary reference states of Table 6, identical test RMSEs, native delta <=2.67e-15; eight directional finite-difference checks in 4 shapes, max relative error 6.64e-7; QR/SVD max prediction discrepancy 2.86e-14; four synthetic fits reproduced exactly on replay. No claim of global convergence.

Corrected Concrete nonlinear pilot: [8,2,1], n=5, 126 stored coefficients, 111 after known constant-transfer gauges. Each KAN arm gets 89 fits, 20 max_nfev per fit. All 534 completed fits stopped at the cap; 24 MLP/CatBoost candidate fits; 11 MLP convergence warnings. Test RMSE/MAE/R2 (MPa):

| Arm | Validation RMSE | Test RMSE | Test MAE | R2 |
|---|---:|---:|---:|---:|
| B2 | 6.77686 | 8.50679 | 6.60972 | 0.65146 |
| Global | 6.94312 | 10.26324 | 8.03875 | 0.49267 |
| Layer | 6.81218 | 9.37556 | 7.42839 | 0.57664 |
| Independent | 5.95454 | 8.97305 | 6.92871 | 0.61221 |
| Frozen pair / B hidden restarts | 6.27530 | 7.24929 | 5.32518 | 0.74689 |
| Discrete trigonometric grid | 6.14690 | 13.88717 | 8.21982 | 0.07114 |
| MLP | 7.15856 | 10.80316 | 8.10683 | 0.43789 |
| CatBoost | 9.77555 | 7.71672 | 6.56329 | 0.71320 |

Independent wins over global/layer but loses B2, restarts and CatBoost. No systematic superiority established. Global happens to select B, but receives fewer B-only starts than B2; this is a search-allocation comparison, not an oracle comparison. The trig grid is not continuous-frequency Tri-KAN. Equal fit/evaluation caps are not equal time. All 16 out-of-training-range test rows retained; no hidden clipping. Independent test RMSE inside/outside input train range 8.910/9.129 MPa. Full selected models pass native and independent QR refit prediction audits. All 89 independent candidate records and all 16 fixed-hidden penalty records reproduce exactly (runtime excepted). Interruption after three completed arms: partial independent-arm attempts were not checkpointed, unknown number/time; rerun exactly the same protocol, no test had been evaluated. See interruption and provenance records.

## Reproduce

CPU float64, Python/torch/numpy/scipy/sklearn/catboost versions in `reference/provenance.json`. From repo root:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/src"
D=experiments/real-data-regression
python "$D/audit.py" > /tmp/varpro-audit.json
# Download the exact pinned CSVs in the two reference JSON source fields, without changing row order.
node "$D/mirror_pilot.mjs" ccpp /path/to/ccpp.csv /tmp/ccpp-additive.json
node "$D/mirror_pilot.mjs" concrete /path/to/concrete.csv /tmp/concrete-additive.json
python "$D/pilot.py" --data /path/to/concrete.csv --indices "$D/reference/concrete_groups_tol1.json" --out /tmp/concrete-pilot --n 5
```

The Python runner can also use a directory with train.csv, validation.csv, test.csv (numeric rows, target last), then omit --indices. `--stop-after-arm` and `--resume` allow one complete KAN arm per process (use the exact same files/arguments; no completed test output should be overwritten). The archived run used canonical lexicographic row sorting; raw input files, full candidates, penalty paths, selected baseline model bytes, test seal, logs and replay records are in `concrete_raw.zip` distributed with the research archive. Check `reference/concrete_raw.sha256` before extracting. Raw model pickles are for provenance only; do not unpickle untrusted files. Git retains compact results, all attempt metrics and the complete selected states. Raw archive need not be duplicated in Git. `audit_additive.py --data <original pilot split directory> --out <new path>` checks the original Concrete diagnostic (construct the original split from the pinned mirror and reference indices; do not use the corrected split).

## Research notes and next steps

- Do not tune from the pilot's test results or filter either dataset. More stable initialization and budgets are open; the 20-evaluation pilot is clearly under-converged. Assess convergence, validation gap, common nested-start control and actual time, not only larger dictionaries.
- No evidence supports replacing B2 or the frozen-pair restarts. Do not present the lower validation error as a generalization gain.
- Article Section 3.3's decomposition of optimal error is for the normalized product measure; it cannot be transferred to empirical correlated inputs without assumptions. Keep the real-data interpretation distinct from its theorem.
- `PROTOCOL_CONFIRM_DRAFT.md` is a proposed design, not a frozen protocol or a completed confirmation. This historical draft was not executed as written. The separate [compact additive protocol](compact/PROTOCOL_RESERVE.md) and [results](compact/README.md) complete a locked two-dataset mirror-reserve evaluation, including a validation-based frequency-refined trig control, but do not complete the proposed nonlinear confirmation. Original UCI provenance, original Tri-KAN optimizer comparison, CCPP nonlinear pilot and full budget/parameter sweep remain open. See the [archived two-dataset reproduction guide](https://github.com/EgorkaKulikov/minimal-kan/blob/e79b9cf8ad426a3e2f3998140222f499082144c8/docs/reproduce-mskan.md#4-real-data-regression-compact-additive-follow-up).
