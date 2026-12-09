# Transfer of nonlinear six-edge MS-KAN

The prospective v1.1 protocol (1fef4626) is complete: four pilot splits and all forty confirmatory splits are retained and audited. The result is mixed/negative for general transfer, with no systematic advantage of the original fully adaptive search over the strong common-output or polynomial-hidden controls. See reference/confirm/README.md, results.csv (2200 records), primary_selected.jsonl (160 states), primary_summary.json, diagnostics.json and audits. The pilot is separate in reference/pilot.

The driver uses verified frozen PR #9 sources, with only target dispatch, seed and audit adaptations. No mandatory old-split retraining; no change to the library or optimizer. Run from this directory on a checkout or ZIP of the frozen library, with Python 3.13.5, torch 2.10.0+cpu, NumPy 2.3.5 and SciPy 1.17.0:

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python transfer.py --series pilot --workers 4 --out /tmp/mskan-pilot
python export_transfer.py --runs /tmp/mskan-pilot --out /tmp/mskan-pilot-reference
python transfer.py --series confirm --workers 4 --pilot-dir /tmp/mskan-pilot --out /tmp/mskan-confirm
python export_transfer.py --runs /tmp/mskan-confirm --out /tmp/mskan-confirm-reference
python diagnose_transfer.py --runs /tmp/mskan-confirm --out /tmp/mskan-diagnostics.json
```

Full raw candidate logs and the original independent audits can be regenerated; raw hashes are stored with the reference. `resume_transfer.py` can resume an interrupted original confirmatory series after verifying the exact sources and archiving incomplete logs, not after changing the protocol. CHECKS.md describes the earlier independent reference-state audit.

An additional 66-fit pooled-start search was prespecified in 65d751a to test a search-budget hypothesis motivated by the transfer failures. See pooled_search/PROTOCOL.md, README.md and reference/pilot. This is a distinct method experiment; no claims of confirmed improvement from its four pilot splits. Neither the original nor the pooled comparison is an equal-runtime comparison.

The separate pooled-start confirmation is now complete (40 fresh splits, 200 primary fits; all audits passed). See `pooled_search/reference/confirm/README.md` and `primary_test_rmse.csv`. The large descriptive robustness effects on rational and localized targets do not establish statistical significance after Holm correction or a universal advantage over common output. Full compact reference is included in `pooled_search/reference/confirm/complete_reference.zip`; its SHA-256 is recorded in the confirmation README. The implementation and engineering findings are retained in the repository without extending the v4 manuscript.
