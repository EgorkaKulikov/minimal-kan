# Independent checks (2026-12-09)

This is an executed **reference-state audit**, not retraining of PR #9 and not the pilot or confirmation defined in PROTOCOL.md. The new training driver is not yet executed. The local environment had Python 3.13.5, torch 2.10.0+cpu, NumPy 2.3.5, SciPy 1.17.0. GitHub connector supplied four saved states and their reference metrics for seed 440001; coefficient bytes checked with FNV-1a fingerprints from the source. The independently derived uniform-grid NumPy basis does not import the production KAN implementation.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python check_reference.py --out /tmp/mskan-reference-audit.json
```

Run from this directory. The script defaults to committed PR #9 reference inputs. The exact same target source (blob 5c910472a8de673e9241f0c0d0dd2bde9cd6eb5c) was used for new target and seed checks.

- All four saved primary models: largest absolute difference from stored random-test RMSE, grid RMSE, or grid maximum error: 8.881784197001252e-16.
- Independent regularized SVD re-solve: largest random-test prediction difference 5.329468798207136e-15.
- All five spaces: jump rank 9, nullity 3; max scaled generator jump residual 6.825898489422852e-14.
- First derivative finite differences: max absolute difference 3.1727953597737724e-10.
- 24 directional finite differences of the complete SVD-solved reduced residual versus the analytic QR-based Jacobian; 0 and 2 active range-retracted hidden nodes; max relative error 5.0553561975234906e-09.
- All four new targets finite on the inclusive 201x201 grid and nonzero rectangular differences (max absolute: 1.66958, 0.33333, 0.76509, 2.64136 in protocol order). 192 distinct old/pilot/confirmation RNG seed identifiers. These are definition checks, not model-error evaluation.
- No native KAN.forward check was possible locally; native forward checks on the four new pilot jobs are mandatory before confirmation.

Network access to GitHub from the numerical container failed, although repository browsing via the GitHub connector succeeded. The manuscript and exact repository ZIP snapshot subsequently became available; the v1.1 amendment permits verified ZIP execution. No new training results are claimed and no article changes are made. The experiment branch is not a result PR.
