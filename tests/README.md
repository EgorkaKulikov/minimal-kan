# Tests

Run from the repository root after `pip install -e .` (no `PYTHONPATH` needed):

```bash
python -m pytest -q          # whole suite, ~2 min on CPU
python -m pytest -q tests/core
```

## Layout

| Folder | What is tested |
|---|---|
| `core/` | `minimal_kan.core`: basis invariants, cross-check against the independent reference `reference/core_basis.py`, layer and model, shape derivatives, families, mutation checks. `conftest.py` and `tp_common.py` (independent reference formulas) serve this folder only; `VALIDATION.md` is the original validation plan of these tests. |
| `bench/` | `minimal_kan.bench`: grids and parameter counts, fused sparse layers, selection scheme, edges/targets/sweep infrastructure, equivalence with library layers, calendar KAN. |
| `experiments/` | Scripts under `experiments/paper-ml/`: analysis, outcome rules and table/figure generators of the ML paper, on synthetic inputs. |
| `kan2/` | `minimal_kan.kan2` (year-2 code). |
| `raw/` | Raw outputs of local runs; not tracked (`.gitignore`). |

## Renamed files (2026-10-23 restructuring)

Files named after development rounds were renamed by what they check.

| Old name (`tests/`) | New name |
|---|---|
| `test_round2_new_code.py` | `core/test_shape_estimation_competing_bases.py` |
| `test_v1_trig_degeneracy.py` | `core/test_trig_degeneracy.py` |
| `test_v2_baseline_gap.py` | `core/test_baseline_gap.py` |
| `test_v3_differentiability.py` | `core/test_shape_differentiability.py` |
| `test_v4_deviations.py` | `core/test_implementation_deviations.py` |
| `test_grant_dbasis_dshape.py` | `core/test_dbasis_dshape.py` |
| `test_grant_exp_families.py` | `core/test_exp_families.py` |
| `test_grant_bench.py` | `bench/test_bench_grids_counts_stats.py` |
| `test_grant_compute12c.py` | `bench/test_bench_fused_sparse_layers.py` |
| `test_grant_modeL12.py` | `bench/test_bench_selection_mode_l.py` |
| `test_grant_p12.py` | `bench/test_bench_edges_targets_sweep.py` |
| `test_grant_r9.py` | `bench/test_bench_lattice_and_library_equivalence.py` |
| `test_grant_r10.py` | `bench/test_bench_endpoints_and_grids.py` |
| `test_grant_r11.py` | `bench/test_bench_censoring_and_lattice_check.py` |
| `test_grant_region12.py` | `bench/test_bench_error_away_from_feature.py` |
| `test_tml11_calendar.py` | `bench/test_bench_calendar_kan.py` |
| `test_grant_compute12c_p2.py` | `experiments/test_cost_methods_and_analysis.py` |
| `test_grant_compute12c_p3.py` | `experiments/test_cost_timing_noise_rule.py` |
| `test_grant_compute12c_p4.py` | `experiments/test_cost_equal_duration_noise_share.py` |
| `test_grant_r12.py` | `experiments/test_param_count_sweep_driver.py` |
| `test_grant_r13.py` | `experiments/test_param_count_stable_frames.py` |
| `test_grant_r13_gates.py` | `experiments/test_param_count_gates.py` |
| `test_grant_r14.py` | `experiments/test_param_count_outcomes.py` |
| `test_tml12_ties.py` | `experiments/test_param_count_tie_rule.py` |
| `test_grant_t13.py` | `experiments/test_continual_core.py` |
| `test_grant_t13_analysis.py` | `experiments/test_continual_analysis.py` |
| `test_grant_synth_harness.py` | `experiments/test_synth_harness_reported_point.py` |
| `test_grant_tml3_p6.py` | `experiments/test_structure_setup.py` |
| `test_tml11_analysis.py` | `experiments/test_forecast_analysis.py` |
| `test_kan2_fixes_r1.py` | `kan2/test_kan2_hyp_pq_and_conditioning.py` |
| `test_kan2_fixes_r2.py` | `kan2/test_kan2_ep_large_rate.py` |
| `test_kan2_fixes_r3.py` | `kan2/test_kan2_collocation_row_scaling.py` |
| `README.md` | `core/VALIDATION.md` |

All other files kept their names and moved to the folder of the code they test:
`core/` — `test_amplitude_mechanism`, `test_basis_invariants`, `test_cross_reference`,
`test_generating_local`, `test_heterogeneous_edges`, `test_layer`, `test_mutation`, `test_smoke`,
`conftest`, `tp_common`; `experiments/` — `test_paper_gen`, `test_gen_fig_bases`, `test_gen_thesis_figs`;
`kan2/` — `test_kan2_basis`, `test_kan2_competitors_lsq`, `test_kan2_layers`, `test_kan2_qi`,
`test_kan2_stability`.
