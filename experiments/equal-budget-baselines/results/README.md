# Results of equal-budget-baselines (former T-ML-10 pilot)

- `analysis.json` -- written by `mkbench analyse equal-budget-baselines` (alias T-ML-10): `pilot_summary`
  (= the stored `../historical external manuscript source (not included)/T-ML-10/raw/pilot_summary.json`, rtol 0) and `n5_summary`
  (= `../historical external manuscript source (not included)/T-ML-10/raw/n5_rbf_summary.json`, rtol 0).
- `tables/pilot-ranking.md` -- the Markdown summary printed by the former `analyse_pilot.py`;
  `tables/n5-rbf.md` -- the two arms of check N5.  The former directory has no stored tables.
- The stored rows are read in place from `../historical external manuscript source (not included)/T-ML-10/raw/` (`task_params.legacy_raw`: `pilot.jsonl`,
  `pilot_timings.json`, `n5_rbf.jsonl`); they move here in phase 5.  `epoch_timings*.json` (former
  `time_epochs.py`, budget only) are not part of the analysis.
- `PROVENANCE-migration.json` -- what was compared during the migration (see ../MIGRATION.md).
